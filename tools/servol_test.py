#!/usr/bin/env python3
"""Measure how fast the real arm follows servol_stream goals. No camera, no apple.

Without --go-start or --move this only reads the robot. With --move the TCP PHYSICALLY makes short moves
from the +Y pose, only towards the base (-X) and up (+Z), at most 50 mm. Each speed level
asks first. Ctrl-C stops. delay_ms belongs into --track-delay-ms of step123.sh.
"""

import argparse
import csv
from datetime import datetime
import os
from pathlib import Path
import signal
import subprocess
import sys
from time import sleep

import numpy as np

from calibrate import tcp_pose
from follow_driver import FollowDriver
from kinematics import Arm
from prepare import rotation_error
from start_y import HOME, ROOT, Controller, close_to, load_setup, turn_from_home


LEVELS = ((50., 250., .010), (100., 1000., .020), (200., 2000., .030), (450., 5000., .050))   # mm/s, mm/s^2, m
RT_LEVELS = LEVELS+((800., 3500., .100), (800., 3500., .150))   # servol_rt only. 5000 mm/s^2 tripped the J2 collision stop at 150 mm
# servol_rt squares with diagonals: mm/s, mm/s^2. SIDES in mm.
SQUARES = {7: (400., 1500.), 8: (800., 2500.), 9: (800., 3500.), 10: (800., 2500.), 11: (800., 3500.)}
SIDES = {7: 200, 8: 200, 9: 200, 10: 250, 11: 250}
STALE_S = .15
MARGIN_M = .008            # Largest overshoot or deviation before a stop.
ARRIVED_M = .001
EMPTY_SPINS = 5            # An empty spin does not mean that no sample is waiting.
FIELDS = "level speed_mm_s accel_mm_s2 kind goal stamp_ns t_s x_mm y_mm z_mm".split()


def drain(spin, queue):
    """Receive every waiting sample. spin() takes at most one, and may take none while others wait."""
    empty = 0
    while empty < EMPTY_SPINS:
        before = len(queue)
        spin()
        empty = 0 if len(queue) > before else empty+1


def ideal(d, s, v, a):
    """Time to cover d of a move of length s from rest to rest, without delay."""
    ramp = min(v*v/(2*a), s/2)
    peak = np.sqrt(2*a*ramp)
    if d <= ramp:
        return np.sqrt(2*d/a)
    if d <= s-ramp:
        return peak/a+(d-ramp)/peak
    return 2*peak/a+(s-2*ramp)/peak-np.sqrt(2*max(s-d, 0.)/a)


def crossing(t, d, value):
    """First time at which d passes value, interpolated between joint samples."""
    i = int(np.argmax(d >= value))
    if d[i] < value:
        return None
    return t[i] if i == 0 else float(np.interp(value, d[i-1:i+1], t[i-1:i+1]))


def turn_time(size, after, v, a):
    """Without delay: time to rise 0.5 mm once the goal changes from -X to +Z, `after` seconds into the move."""
    position, velocity, t, step = np.zeros(2), np.zeros(2), 0., .0005
    while position[1] < .0005 and t < after+1.:
        way = (np.array([-size, 0.]) if t < after else np.array([0., size]))-position
        distance = max(np.linalg.norm(way), 1e-9)
        change = way/distance*min(v, np.sqrt(2*a*distance))-velocity
        velocity += change*min(1., a*step/max(np.linalg.norm(change), 1e-9))
        position += velocity*step
        t += step
    return t-after


def analyse(t, xyz, start, goal, v, a):
    """Compare one straight move with the planner's model: a pure delay, then the commanded limits."""
    way = goal-start
    s = np.linalg.norm(way)
    d = (xyz-start) @ (way/s)
    half, near = crossing(t, d, s/2), crossing(t, d, s-ARRIVED_M)
    speed = [(d[j]-d[i])/(t[j]-t[i]) for i in range(len(t)) for j in [np.searchsorted(t, t[i]+.02)] if j < len(t)]
    ms = lambda x, y: None if x is None else 1000*(x-y)
    return dict(half_ms=ms(half, ideal(s/2, s, v, a)), arrive_ms=ms(near, ideal(s-ARRIVED_M, s, v, a)),
                peak_mm_s=1000*max(speed, default=0.), overshoot_mm=1000*max(0., d.max()-s),
                error_mm=1000*np.linalg.norm(xyz[-1]-goal))


def choose(highest):
    """Yield the level the operator types, again and again. The number itself confirms the motion."""
    while True:
        answer = input("\nPHYSICAL moves towards the base and up. Area clear and hand on the emergency stop?\n"
                       f"Type a level 1-{highest} to move, or Enter to end: ").strip()
        if not answer:
            return
        if answer.isdecimal() and 1 <= int(answer) <= highest:
            n = int(answer)
            yield (n, *SQUARES[n], None) if n in SQUARES else (n, *RT_LEVELS[n-1])
        else:
            print(f"Not a level: {answer}")


def go_start(node, arm, table, target, out, say):
    """The existing HOME to +Y turn of step123.sh, at 10 deg/s, without a camera."""
    robot = Controller(node, allow_move=True)
    q = robot.stationary()
    if close_to(q, target):
        say("Already at the +Y pose")
        return 0
    if not close_to(q, HOME):
        raise RuntimeError(f"At {q.round(1)} deg, not at HOME. First ./step123.sh --check-home, then --return-home")
    if input("PHYSICAL turn from HOME to the +Y pose. Area clear and hand on the emergency stop? Type y to move: "
             ).strip().lower() != "y":
        say("Ended by the operator")
        return 0
    turn_from_home(robot, arm, table, target, out / "turn.csv")
    say("At the +Y pose")
    return 0


class Bench:
    """Owns every motion: checks each measured sample and stops the arm on any failure."""

    joint_range = np.deg2rad(20.)
    margin = MARGIN_M

    def fault(self, text):
        raise RuntimeError(text)

    def __init__(self, driver, arm, table, joints, now_ns, log, *, pause=sleep, levels=LEVELS):
        """joints(): all new samples as (stamp_ns, radians), oldest first."""
        self.driver, self.table, self.joints, self.now_ns = driver, table, joints, now_ns
        self.log, self.pause, self.moving, self.arm = log, pause, False, arm
        self.q0, self.reference, self.solution = driver.snapshot()
        self.base = tcp_pose(self.reference)
        self.tool = np.linalg.solve(arm.fk(self.q0), self.base)
        self.home = self.base[:3, 3].copy()
        self.stamp = 0
        for _, _, size in levels:
            for offset in ((-size, 0.), (0., size), (-size, size)):
                self._check_goal(self.home+[offset[0], 0., offset[1]])

    def _model(self, q):
        return self.arm.fk(q) @ self.tool

    def _posx(self, goal):
        target = self.reference.copy()
        target[:3] = goal*1000
        return target

    def _check_goal(self, goal):
        q = self.driver.ik(self._posx(goal), self.solution)
        if (not self.table.contains(goal) or np.max(np.abs(q-self.q0)) > self.joint_range
                or not np.all((self.arm.lower <= q) & (q <= self.arm.upper))
                or np.linalg.norm(self._model(q)[:3, 3]-goal) > .002):
            raise RuntimeError("A test goal is outside the workspace or the joint range")

    def _send(self, goal, v, a):
        self.moving = True   # Own the command first, so any failure stops the arm.
        self.driver.stream(self._posx(goal), v, a)

    def collect(self, tag, begin, rows, v, box):
        for stamp, q in self.joints():
            pose = self._model(q)
            xyz = pose[:3, 3]
            self.stamp = stamp
            rows.append(((stamp-begin)*1e-9, *xyz))
            self.log.writerow((*tag, stamp, round(rows[-1][0], 5), *(1000*xyz).round(3)))
            if (np.any(xyz < box[0]-self.margin) or np.any(xyz > box[1]+self.margin)
                    or rotation_error(pose, self.base) > 1.):
                self.fault("TCP left the test region")
            if len(rows) > 3 and rows[-1][0]-rows[-4][0] > .01:
                speed = np.linalg.norm(np.subtract(rows[-1][1:], rows[-4][1:]))/(rows[-1][0]-rows[-4][0])
                if speed > .0015*v+.05:
                    self.fault(f"TCP faster than commanded: {1000*speed:.0f} mm/s")
        if (self.now_ns()-self.stamp)*1e-9 > STALE_S:
            self.fault("Joint states stopped")

    def run(self, tag, goals, v, a, seconds, *, repeat=False, stop_at=None):
        """goals: [(time, goal)]. Returns samples, the time of each send, and of the stop request."""
        rows, sent, stopped = [], [], None
        points = np.array([self.current(), *[g for _, g in goals]])
        begin, last, active = self.now_ns(), -1., None
        self.stamp = begin
        box = points.min(0), points.max(0)
        pending = list(goals)
        while (t := (self.now_ns()-begin)*1e-9) < seconds:
            if stop_at is not None and stopped is None and t >= stop_at:
                stopped = t
                self.stop()
            elif pending and t >= pending[0][0]:
                active = pending.pop(0)[1]
                sent.append((self.now_ns()-begin)*1e-9)
                self._send(active, v, a)
                last = t
            elif repeat and stopped is None and active is not None and t-last >= 1/60:
                self._send(active, v, a)
                last = t
            self.collect((*tag, " ".join(f"{1000*x:.1f}" for x in (active if active is not None else self.home))),
                         begin, rows, v, box)
            self.pause(.002)
        return np.array(rows), sent, stopped

    def current(self):
        return self._model(self.driver.snapshot()[0])[:3, 3]

    def stop(self):
        if self.moving:
            self.driver.stop()
            self.moving = False

    def settle(self, v, a, tag):
        """Stop servol, then return slowly to the start if the arm is elsewhere."""
        self.stop()
        away = np.linalg.norm(self.current()-self.home)
        if away > .0005:
            self.run((*tag[:3], "return"), [(0., self.home)], *LEVELS[0][:2], away/.05+1., repeat=True)
            self.stop()
            if np.linalg.norm(self.current()-self.home) > .002:
                raise RuntimeError("The arm did not return to the start")

    def level(self, n, v, a, size):
        vm, am = v*.001, a*.001
        tag = n, v, a
        out = self.home+[-size, 0., 0.]
        whole = ideal(size, size, vm, am)
        results = dict(repeat=[])
        # The real arm moves only 0.4 mm after a single goal, so every goal is sent at 60 Hz.
        for i in range(3):
            for goal, start in ((out, self.home), (self.home, out)):
                rows, sent, _ = self.run((*tag, "repeat"), [(.05, goal)], v, a, .05+whole+.6, repeat=True)
                results["repeat"].append(analyse(rows[:, 0]-sent[0], rows[:, 1:], start, goal, vm, am))
                self.stop()
                if results["repeat"][-1]["half_ms"] is None:
                    raise RuntimeError("The arm did not follow the goal")
                if results["repeat"][-1]["error_mm"] > 2.:
                    raise RuntimeError("The arm did not reach the goal")
        delay = .001*np.median([r["half_ms"] for r in results["repeat"]])
        # Replace the goal halfway: from -X to +Z.
        turn = .05+max(0., delay)+whole/2
        rows, sent, _ = self.run((*tag, "redirect"), [(.05, out), (turn, self.home+[0., 0., size])], v, a,
                                 turn+2*whole+.6, repeat=True)
        up = crossing(rows[:, 0], rows[:, 3]-self.home[2], .0005)
        results["redirect_ms"] = None if up is None else 1000*(up-sent[1]-turn_time(size, sent[1]-sent[0]-delay, vm, am))
        self.settle(v, a, tag)
        # Stop halfway.
        rows, sent, at = self.run((*tag, "stop"), [(.05, out)], v, a, turn+1., repeat=True, stop_at=turn)
        moved = np.linalg.norm(rows[:, 1:]-rows[-1, 1:], axis=1)
        late = rows[moved > .0003, 0]
        results["stop_ms"] = 1000*max(0., late[-1]-at) if len(late) else 0.
        results["stop_mm"] = 1000*np.linalg.norm(rows[-1, 1:]-[np.interp(at, rows[:, 0], rows[:, i]) for i in (1, 2, 3)])
        self.settle(v, a, tag)
        return results


def report(v, a, size, r, kind="60 Hz goals"):
    def show(rows, key):
        x = [row[key] for row in rows if row[key] is not None]
        return f"{np.median(x):6.1f} (max {max(x):.1f})" if x else "never"
    print(f"\n{v:.0f} mm/s, {a:.0f} mm/s^2, {1000*size:.0f} mm")
    for rows in (r["repeat"],):
        print(f"  {kind} | delay to halfway {show(rows, 'half_ms')} ms | delay to arrival {show(rows, 'arrive_ms')} ms | "
              f"peak {show(rows, 'peak_mm_s')} mm/s | overshoot {show(rows, 'overshoot_mm')} mm | "
              f"rest error {show(rows, 'error_mm')} mm")
    turn = "never" if r["redirect_ms"] is None else f"{r['redirect_ms']:.1f} ms"
    print(f"  new goal while moving: reacts after {turn} | stop: at rest after {r['stop_ms']:.0f} ms, "
          f"{r['stop_mm']:.1f} mm further")
    late = [x for row in r["repeat"] for x in (row["half_ms"], row["arrive_ms"]) if x is not None]
    if r["redirect_ms"] is not None:
        late.append(r["redirect_ms"])
    worst = 5*np.ceil(max(late)/5)
    print(f"  delay_ms {worst:.0f}" + ("" if worst <= 200 else "  TOO SLOW for contact tracking (limit 200)"), flush=True)
    return worst


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--move", action="store_true", help="PHYSICALLY move the arm. Keep people away")
    parser.add_argument("--go-start", action="store_true",
                        help="PHYSICALLY turn from HOME to the +Y pose, then exit. No camera needed")
    parser.add_argument("--method", choices=("servol", "rt"), default="servol",
                        help="servol_stream goals, or smooth servol_rt_stream paths")
    parser.add_argument("--levels", type=int, choices=range(1, max(SQUARES)+1),
                        help="highest level: " + ", ".join(f"{i+1} = {v:.0f} mm/s {a:.0f} mm/s^2"
                                                         for i, (v, a, _) in enumerate(RT_LEVELS)) + ". Default 2, rt 11. 5 and 6, and the squares 7 to 11, need rt")
    parser.add_argument("--setup", type=Path, default=ROOT / "config/start_y.yml")
    parser.add_argument("--urdf", type=Path, default=os.getenv("M0609_URDF"))
    args = parser.parse_args()
    rt = args.method == "rt"
    if args.levels is None:
        args.levels = max(SQUARES) if rt else 2
    if not rt and args.levels > len(LEVELS):
        parser.error("Levels above 4 need --method rt")
    if args.move and args.go_start:
        parser.error("--go-start and --move are separate steps")
    if (args.move or args.go_start) and not sys.stdin.isatty():
        parser.error("Motion needs a terminal for the confirmations")
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from rclpy.signals import SignalHandlerOptions
    from sensor_msgs.msg import JointState
    if not args.urdf:
        from ament_index_python.packages import get_package_share_directory
        args.urdf = Path(get_package_share_directory("dsr_description2")) / "urdf/m0609.urdf"
    table, target = load_setup(args.setup)
    out = ROOT / "runs" / f"{args.method}-{datetime.now():%Y%m%d-%H%M%S}"
    out.mkdir(parents=True)
    note = (out / "log.txt").open("x", buffering=1, encoding="utf-8")

    def say(text):
        print(text, flush=True)
        note.write(f"{datetime.now().isoformat()} {text}\n")

    say(f"start move={args.move} go_start={args.go_start} levels={args.levels} output {out}")
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    bench = driver = commands = torque = None
    names, queue = [f"joint_{i}" for i in range(1, 7)], []
    try:
        service, node = rclpy.create_node("wrist_servol_service"), rclpy.create_node("wrist_servol_test")
        if args.go_start:
            return go_start(node, Arm(args.urdf), table, target, out, say)

        def receive(msg):
            order = [msg.name.index(n) for n in names]
            stamp = msg.header.stamp.sec*1_000_000_000+msg.header.stamp.nanosec
            queue.append((stamp, np.array([msg.position[i] for i in order]), node.get_clock().now().nanoseconds))

        node.create_subscription(JointState, "/dsr01/joint_states", receive,
                                 QoSProfile(depth=500, reliability=ReliabilityPolicy.BEST_EFFORT))

        def joints():
            drain(lambda: rclpy.spin_once(node, timeout_sec=0.), queue)
            new = [(s, q) for s, q, _ in queue]
            queue.clear()
            return new

        if rt:
            from rt_test import RtBench, RtDriver, command_log, summary
            driver = RtDriver(service)
        else:
            driver = FollowDriver(service, stream=True)
            driver.stop_call_s = .4
        say(f"{'servol_rt' if rt else 'servol'}_stream has a subscriber")
        end = node.get_clock().now().nanoseconds+1_000_000_000
        while node.get_clock().now().nanoseconds < end:
            rclpy.spin_once(node, timeout_sec=.01)
        if len(queue) < 20:
            raise RuntimeError("Fewer than 20 joint states per second")
        stamps = np.array([s for s, _, _ in queue])
        lag = np.array([r-s for s, _, r in queue])*1e-6
        say(f"joint states {1e9/np.median(np.diff(stamps)):.0f} Hz | received {np.median(lag):.1f} ms after their stamp, "
            f"max {lag.max():.1f} ms")
        if not -5 < np.median(lag) < 50:
            raise RuntimeError("Joint state stamps do not match this computer's clock")
        queue.clear()
        with (out / "samples.csv").open("x", newline="", buffering=1) as stream:
            log = csv.writer(stream)
            log.writerow(FIELDS)
            setup = driver, Arm(args.urdf), table, joints, lambda: node.get_clock().now().nanoseconds, log
            if rt:
                commands, writer = command_log(out / "commands.csv")
                bench = RtBench(*setup, commands=writer, levels=RT_LEVELS[:args.levels])
            else:
                bench = Bench(*setup)
            if not close_to(np.rad2deg(bench.q0), target):
                raise RuntimeError("Not at the +Y pose. Go there first with ./servol_test.sh --go-start")
            say(f"+Y pose, TCP {(1000*bench.home).round(1)} mm. All test goals pass the joint and workspace checks")
            if rt:
                joints()
                say("send gap without the robot: median {:.1f}, 99% {:.1f}, max {:.1f} ms".format(*bench.timing()))
            if not args.move:
                say("Check only. No motion. Add --move to measure")
                return 0
            if rt:   # A separate process, so that it cannot delay the commands.
                with (out / "torque.log").open("x") as output:
                    torque = subprocess.Popen([sys.executable, str(ROOT / "tools/tcp_telemetry.py"), str(out),
                                               "--seconds", "3600"], start_new_session=True,
                                              stdout=output, stderr=subprocess.STDOUT)
                for i, (v, a, size) in enumerate(RT_LEVELS[:args.levels], 1):
                    print(f"  {i}: {1000*size:4.0f} mm, {v:.0f} mm/s, {a:.0f} mm/s^2")
                for i, (v, a) in SQUARES.items():
                    if i <= args.levels:
                        print(f"  {i}: {SIDES[i]} x {SIDES[i]} mm square and diagonals, {v:.0f} mm/s, {a:.0f} mm/s^2")
            for n, v, a, size in choose(args.levels) if rt else ((i, *x) for i, x in enumerate(LEVELS[:args.levels], 1)):
                answer = "y" if rt else input(f"\nLEVEL {n}: PHYSICAL moves, {v:.0f} mm/s, {a:.0f} mm/s^2, up to {1000*size:.0f} mm towards the "
                               "base and up.\nArea clear and hand on the emergency stop? Type y to move: ")
                if answer.strip().lower() != "y":
                    say("Ended by the operator")
                    break
                joints()   # Drop samples from before the confirmation.
                if not driver.ready():
                    raise RuntimeError("Controller not in standby")
                if size is None:
                    for line in bench.square(n, v, a):
                        say(line)
                    for text, count in bench.notes.items():
                        say(f"  note, the test went on: {text} ({count}x)")
                    bench.notes.clear()
                    continue
                results = bench.level(n, v, a, size)
                note.write(f"{datetime.now().isoformat()} level {n} {results}\n")
                delay = report(v, a, size, results, "smooth rt path" if rt else "60 Hz goals")
                if rt:
                    say(summary(results))
                    for text, count in bench.notes.items():
                        say(f"  note, the test went on: {text} ({count}x)")
                    bench.notes.clear()
                note.write(f"{datetime.now().isoformat()} level {n} delay_ms {delay}\n")
        say(f"end, records in {out}")
        return 0
    except KeyboardInterrupt:
        say("Interrupted")
        return 130
    except Exception as exc:
        say(f"FAILED: {exc}")
        return 1
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)   # Do not interrupt the stop itself.
        try:
            if bench is not None and bench.moving:
                bench.stop()
                say("Stop confirmed")
        except Exception as exc:
            say(f"{exc} USE THE EMERGENCY STOP")
        finally:
            if driver is not None:
                driver.close()
            if commands is not None:
                commands.close()
            if torque is not None:
                torque.send_signal(signal.SIGINT)
                try:
                    torque.wait(5.)
                except subprocess.TimeoutExpired:
                    torque.kill()
            note.close()
            rclpy.try_shutdown()


if __name__ == "__main__":
    sys.exit(main())
