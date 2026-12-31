"""Stream smooth servol_rt paths for servol_test.py --method rt. No camera, no apple.

Doosan recommends a target time of at least 20 ms for servol_rt. Each message asks for the position,
velocity and acceleration that the path has HORIZON_S later. If the messages stop, the controller
decelerates by itself. speedl_rt would keep its last velocity for 0.1 s instead.
"""

from collections import Counter
import csv
import gc
from time import monotonic, sleep

import numpy as np

from calibrate import numeric, tcp_pose
from follow_driver import PREFIX, FollowDriver
from rt_path import HORIZON_S, PERIOD_S, Path
from servol_test import LEVELS, MARGIN_M, SIDES, Bench, analyse, crossing, ideal, turn_time


UNTWIST_S = .3
# Corners from the +Y pose in X and Z. 200: about X 250..450, Z 400..600 mm. 250: X 230..480, Z 350..600 mm.
CORNERS = {200: dict(A=(.070, .050), B=(-.130, .050), C=(-.130, -.150), D=(.070, -.150)),
           250: dict(A=(.100, .050), B=(-.150, .050), C=(-.150, -.200), D=(.100, -.200))}
ROUTE = "ABCDACDBA"        # Four sides and both diagonals.
DWELL_S = .15
HOLD_S = .3                # Keep commanding the resting pose after each path.
COMMAND_FIELDS = "run kind sent_ns path_s x_mm y_mm z_mm vx_mm_s vy_mm_s vz_mm_s".split()


class RtDriver(FollowDriver):
    stop_call_s = .4

    def __init__(self, node):
        super().__init__(node)
        import dsr_msgs2.srv as srv
        from dsr_msgs2.msg import ServolRtStream
        self.message = ServolRtStream
        for key, name in (("SetVelxRt", "set_velx_rt"), ("SetAccxRt", "set_accx_rt")):
            service = getattr(srv, key)
            client = node.create_client(service, PREFIX+"realtime/"+name)
            if not client.wait_for_service(timeout_sec=2.):
                raise RuntimeError(f"Missing service realtime/{name}")
            self.clients[key] = service, client
        topic = PREFIX+"servol_rt_stream"
        self.rt = node.create_publisher(ServolRtStream, topic, 1)
        self.dummy = node.create_publisher(ServolRtStream, "/wrist_rt_timing", 1)
        deadline = monotonic()+2.
        while self.rt.get_subscription_count() == 0 and monotonic() < deadline:
            sleep(.05)
        sleep(.2)
        if self.rt.get_subscription_count() != 1 or node.count_publishers(topic) != 1:
            raise RuntimeError("Expected one robot driver and no other publisher on servol_rt_stream")

    def limits(self, v, a):
        """Controller limits for servol_rt. They also set how it slows down if messages stop."""
        self._call("SetVelxRt", trans=1.2*v, rotation=10.)
        self._call("SetAccxRt", trans=1.5*a, rotation=100.)

    def send(self, posx, velocity, acceleration, *, dry=False):
        """mm and degrees. dry: a topic the robot does not listen to."""
        pose = numeric(posx, (6,), "target TCP")
        (self.dummy if dry else self.rt).publish(self.message(
            pos=pose.tolist(), vel=[*map(float, velocity), 0., 0., 0.],
            acc=[*map(float, acceleration), 0., 0., 0.], time=HORIZON_S))


class Rows(list):
    writerow = list.append


class RtBench(Bench):
    """Paths are computed here and sent every PERIOD_S.

    By the operator's decision nothing here stops a move: deviations are noted, and the robot controller's
    own collision, speed and joint protection stops the arm. Goals are still checked before any motion.
    """

    joint_range = np.deg2rad(45.)

    def __init__(self, *args, commands=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.commands, self.runs, self.gaps = commands, 0, []
        self.file, self.log = self.log, Rows()   # No disk access between two messages.
        self.angles, self.notes = self.reference[3:].copy(), Counter()
        self.corners = {side: {k: self.home+[x, 0., z] for k, (x, z) in c.items()} for side, c in CORNERS.items()}
        for c in self.corners.values():
            for p in ("AA", "BB", "CC", "DD", "AB", "BC", "CD", "DA", "AC"):
                self._check_goal((c[p[0]]+c[p[1]])/2)

    def fault(self, text):
        self.notes[text.split(":")[0]] += 1

    def _start(self):
        """Begin exactly at the controller's own pose, so the first message asks for no motion."""
        _, posx, _ = self.driver.snapshot()
        self.twist = (posx[3:]-self.angles+180.) % 360.-180.
        return tcp_pose(posx)[:3, 3]

    def run(self, tag, goals, v, a, seconds, *, dry=False):
        """goals: [(time, goal)], None brakes to rest. Lasts until HOLD_S after the final path, at least `seconds`."""
        start = self._start()
        vm, am = v*.001, a*.001
        path = Path((start, np.zeros(3), np.zeros(3)), start, vm, am)
        points = np.array([start, *[g for _, g in goals if g is not None]])
        box = points.min(0), points.max(0)
        rows, sent, sends, pending = [], [], [], list(goals)
        clock, active, collecting = 0., start, True
        begin = last = self.now_ns()
        self.stamp = begin
        gc.collect()
        gc.disable()
        try:
            while True:
                now = self.now_ns()
                t, gap = (now-begin)*1e-9, (now-last)*1e-9
                if not sends or gap >= PERIOD_S:
                    if sends:
                        self.gaps.append(gap)
                        if gap >= HORIZON_S:
                            self.fault("More than 40 ms between two commands")
                        # The arm keeps moving on the last message for HORIZON_S, so the path must keep up
                        # with it. Holding the path back after a late message made the arm brake and jolt.
                        clock += min(gap, HORIZON_S)
                    if pending and t >= pending[0][0]:
                        goal = pending.pop(0)[1]
                        path = Path(path.at(clock), goal, vm, am)
                        check = np.array([path.at(x)[0] for x in np.linspace(0., path.duration, 40)])
                        if np.any(check < box[0]-.75*self.margin) or np.any(check > box[1]+.75*self.margin):
                            self.fault("The planned path leaves the test region")
                        # From rest, start HORIZON_S ahead: the arm then follows the path without lag.
                        clock = HORIZON_S if not sent else 0.
                        active = path.end
                        sent.append(t)
                    p, u, w = path.at(clock)
                    # Undo the small tilt left by earlier moves, so that it cannot add up.
                    x = min(1., t/UNTWIST_S)
                    self.reference[3:] = self.angles+self.twist*(1.-x*x*(3.-2.*x))
                    if not dry:
                        self.moving = True   # Own the command first, so any failure stops the arm.
                    self.driver.send(self._posx(p), 1000*u, 1000*w, dry=dry)
                    last = now
                    sends.append((now, clock, p, u))
                self.collect((*tag, " ".join(f"{1000*x:.1f}" for x in active)), begin, rows, v, box)
                if not pending and t >= seconds and clock >= path.duration+HOLD_S:
                    break
                self.pause(.0005)
        finally:
            gc.enable()
            self.file.writerows(self.log)
            self.log.clear()
            self.runs += 1
            if self.commands is not None:
                for stamp, c, p, u in sends:
                    self.commands.writerow((self.runs, tag[3], stamp, round(c, 5), *(1000*p).round(4), *(1000*u).round(3)))
        return np.array(rows), sent, None

    def timing(self):
        """Plan and send real paths to a topic without a robot. Returns the gaps in ms."""
        self.gaps = []
        v, a, size = LEVELS[0]
        out, up = self.home+[-size, 0., 0.], self.home+[0., 0., size]
        for goals in ([(.1, out)], [(.1, out), (.35, up)], [(.1, out), (.35, None)]):
            self.run((0, v, a, "timing"), goals, v, a, 0., dry=True)
        gaps = 1000*np.array(self.gaps)
        return float(np.median(gaps)), float(np.percentile(gaps, 99)), float(gaps.max())

    def settle(self, v, a, tag):
        self.stop()
        away = np.linalg.norm(self.current()-self.home)
        if away > .0005:
            self.run((*tag[:3], "return"), [(0., self.home)], *LEVELS[0][:2], 0.)
            self.stop()
            if np.linalg.norm(self.current()-self.home) > .002:
                raise RuntimeError("The arm did not return to the start")

    def level(self, n, v, a, size):
        self.driver.limits(v, a)
        self.gaps = []
        vm, am = v*.001, a*.001
        tag = n, v, a
        self.margin = max(MARGIN_M, .08*size)   # A redirected path swings out further on long moves.
        out = self.home+[-size, 0., 0.]
        results = dict(repeat=[], first_ms=[], total_ms=[], path_ms=[])
        for _ in range(3):
            for goal in (out, self.home):
                start = self.current()
                rows, sent, _ = self.run((*tag, "rt"), [(.1, goal)], v, a, 0.)
                self.stop()
                t, xyz = rows[:, 0]-sent[0], rows[:, 1:]
                results["repeat"].append(analyse(t, xyz, start, goal, vm, am))
                if results["repeat"][-1]["half_ms"] is None:
                    raise RuntimeError("The arm did not follow the path")
                if results["repeat"][-1]["error_mm"] > 2.:
                    raise RuntimeError("The arm did not reach the goal")
                way = goal-start
                s = np.linalg.norm(way)
                d = (xyz-start) @ (way/s)
                path = Path((start, np.zeros(3), np.zeros(3)), goal, vm, am)
                x = np.linspace(0., path.duration, 500)
                plan = np.array([(path.at(y)[0]-start) @ (way/s) for y in x])
                results["first_ms"].append(1000*crossing(t, d, .0001))
                results["total_ms"].append(1000*(crossing(t, d, s-.001) or np.nan))
                results["path_ms"].append(1000*(crossing(t, d, s/2)-crossing(x, plan, s/2)))
        delay = .001*np.median([r["half_ms"] for r in results["repeat"]])
        half = .1+max(0., .001*np.median(results["path_ms"]))+Path((self.home, np.zeros(3), np.zeros(3)), out, vm, am).duration/2
        rows, sent, _ = self.run((*tag, "redirect"), [(.1, out), (half, self.home+[0., 0., size])], v, a, 0.)
        up = crossing(rows[:, 0], rows[:, 3]-self.home[2], .0005)
        results["redirect_ms"] = None if up is None else 1000*(up-sent[1]-turn_time(size, max(0., sent[1]-sent[0]-delay), vm, am))
        self.settle(v, a, tag)
        rows, sent, _ = self.run((*tag, "stop"), [(.1, out), (half, None)], v, a, 0.)
        at = sent[1]
        moved = np.linalg.norm(rows[:, 1:]-rows[-1, 1:], axis=1)
        late = rows[moved > .0003, 0]
        results["stop_ms"] = 1000*max(0., late[-1]-at) if len(late) else 0.
        results["stop_mm"] = 1000*np.linalg.norm(rows[-1, 1:]-[np.interp(at, rows[:, 0], rows[:, i]) for i in (1, 2, 3)])
        self.settle(v, a, tag)
        results["gap_max_ms"] = 1000*max(self.gaps)
        return results


    def square(self, n, v, a):
        """Slowly to corner A, the whole ROUTE with a short rest at each corner, slowly back."""
        self.driver.limits(v, a)
        self.gaps = []
        vm, am = v*.001, a*.001
        tag = n, v, a
        points = [self.corners[SIDES[n]][k] for k in ROUTE]
        self.run((*tag, "approach"), [(.1, points[0])], *LEVELS[1][:2], 0.)
        self.stop()
        rest, goals, plans, t = np.zeros(3), [], [], .1
        for p, q in zip(points, points[1:]):
            goals.append((t, q))
            plans.append(Path((p, rest, rest), q, vm, am).duration)
            t += plans[-1]+DWELL_S
        rows, sent, _ = self.run((*tag, "square"), goals, v, a, 0.)
        self.stop()
        lines = [f"square {n}, {SIDES[n]} mm | {v:.0f} mm/s, {a:.0f} mm/s^2 | leg, length, planned time, time to within 1 mm, "
                 "peak speed, off the line, error at the corner"]
        for i, (p, q) in enumerate(zip(points, points[1:])):
            end = sent[i+1] if i+1 < len(sent) else rows[-1, 0]
            part = rows[(rows[:, 0] >= sent[i]) & (rows[:, 0] < end)]
            s = np.linalg.norm(q-p)
            along = (part[:, 1:]-p) @ ((q-p)/s)
            aside = np.linalg.norm(part[:, 1:]-p-np.outer(along, (q-p)/s), axis=1).max()
            speed = np.linalg.norm(part[3:, 1:]-part[:-3, 1:], axis=1)/(part[3:, 0]-part[:-3, 0])
            near = crossing(part[:, 0]-sent[i], along, s-.001)
            lines.append(f"  {ROUTE[i]}-{ROUTE[i+1]} {1000*s:4.0f} mm | {1000*plans[i]:4.0f} ms | "
                         f"{'never' if near is None else f'{1000*near:.0f} ms'} | {1000*speed.max():4.0f} mm/s | "
                         f"{1000*aside:.2f} mm | {1000*np.linalg.norm(part[-1, 1:]-q):.2f} mm")
        lines.append(f"  whole route {rows[-1, 0]-sent[0]-HOLD_S:.2f} s | longest send gap {1000*max(self.gaps):.1f} ms")
        self.settle(v, a, tag)
        return lines


def summary(r):
    return (f"  rt | first 0.1 mm {np.median(r['first_ms']):.0f} ms | within 1 mm of the goal {np.median(r['total_ms']):.0f} ms "
            f"after the command | behind the sent path {np.median(r['path_ms']):.0f} ms | longest send gap {r['gap_max_ms']:.1f} ms")


def command_log(path):
    stream = path.open("x", newline="")
    log = csv.writer(stream)
    log.writerow(COMMAND_FIELDS)
    return stream, log
