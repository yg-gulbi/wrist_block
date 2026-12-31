"""Send servol_rt messages every 5 ms from a process of its own, so that image work cannot delay them.

RtFollow is the driver used by the contact move. It passes targets to this process over a pipe.
The process brakes by itself when the parent ends or stays silent. It never starts a move without a target.
"""

import csv
import json
import os
from pathlib import Path as File
import select
import signal
import subprocess
import sys
from time import monotonic, sleep, time_ns

import numpy as np

from calibrate import numeric
from follow_driver import PREFIX, FollowDriver
from rt_path import HORIZON_S, PERIOD_S, Path


SILENCE_S = .25            # Brake when the parent sends nothing for this long during a move.
HOLD_S = .05               # Keep commanding the resting place after braking.
BRAKE_WAIT_S = 1.
FIELDS = "sent_ns path_s x_mm y_mm z_mm vx_mm_s vy_mm_s vz_mm_s target_x_mm target_z_mm".split()


class Follower:
    """The path the arm is on. target() replaces it, step() gives the state for the next message."""

    def __init__(self, start, v, a):
        self.v, self.a = v, a
        self.path = Path((start, np.zeros(3), np.zeros(3)), start, v, a)
        self.clock, self.moving = self.path.duration, False

    def target(self, goal, left):
        """left: seconds from now until the arm must be at rest."""
        if self.moving:
            self.path = Path.within(self.path.at(self.clock), goal, left-HORIZON_S, self.v, self.a)
            self.clock = 0.
        else:                # From rest start HORIZON_S ahead, then the arm follows without that lag.
            self.path = Path.within(self.path.at(self.clock), goal, left, self.v, self.a)
            self.clock, self.moving = HORIZON_S, True

    def brake(self):
        self.path = Path(self.path.at(self.clock), None, self.v, self.a)
        self.clock = 0.

    def step(self, gap):
        self.clock += min(gap, HORIZON_S)
        return self.path.at(self.clock)

    @property
    def resting(self):
        return self.clock >= self.path.duration


def serve(send, read, reply, log=lambda rows: None, now=monotonic, wait=sleep):
    """Loop of the sending process. read() returns new requests, or None after the parent ended."""
    follower, angles, target, rows = None, None, np.zeros(3), []
    last = heard = 0.
    braking = ended = asked = latched = False
    rested = None
    while True:
        requests = [] if ended else read()
        t = now()
        if requests is None:
            ended, requests = True, []
        elif requests:
            heard = t
        newest = None
        for r in requests:
            if r["do"] == "stop":
                newest, latched = None, False
                if follower is None:
                    reply("rest")
                else:
                    asked = True
                    if not braking:
                        follower.brake()
                        braking, rested = True, None
            elif r["do"] == "go" and not braking and not latched:
                newest = r
        if newest is not None:
            if follower is None:
                start = np.array(newest["start"], float)
                follower, angles = Follower(start[:3]*.001, newest["v"], newest["a"]), start[3:]
                last = t-PERIOD_S
            target = np.array(newest["goal"], float)
            follower.target(target, newest["rest_by"]-t)
        if follower is not None and not braking and (ended or t-heard > SILENCE_S):
            follower.brake()
            braking, rested = True, None
            latched = True   # The parent has to confirm the stop before the next move.
        if follower is None:
            if ended:
                return
        elif t-last >= PERIOD_S:
            p, u, w = follower.step(0. if t == last else t-last)
            send([*(1000*p), *angles], 1000*u, 1000*w)
            last = t
            rows.append((time_ns(), round(follower.clock, 5), *(1000*p).round(4), *(1000*u).round(3),
                         *(1000*target[[0, 2]]).round(3)))
            if braking and follower.resting:
                rested = t if rested is None else rested
                if t-rested >= HOLD_S:
                    follower, braking = None, False
                    if asked:
                        reply("rest")
                        asked = latched = False
                    log(rows)
                    rows = []
        wait(.0005 if follower is not None else .002)


def main(path):
    import gc
    import rclpy
    from dsr_msgs2.msg import ServolRtStream
    from rclpy.signals import SignalHandlerOptions

    signal.signal(signal.SIGINT, signal.SIG_IGN)     # The parent decides, and its end closes the pipe.
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("wrist_rt_stream", enable_rosout=False, start_parameter_services=False)
    topic = PREFIX+"servol_rt_stream"
    publisher = node.create_publisher(ServolRtStream, topic, 1)
    deadline = monotonic()+3.
    while publisher.get_subscription_count() == 0 and monotonic() < deadline:
        sleep(.05)
    sleep(.2)
    if publisher.get_subscription_count() != 1 or node.count_publishers(topic) != 1:
        print("Expected one robot driver and no other publisher on servol_rt_stream", flush=True)
        return 1
    state = [np.zeros(3)]*3
    for _ in range(20):      # Load the numeric code before the first real move.
        Path.within(state, np.array([.05, 0., 0.]), .2, .45, 5.)
    os.set_blocking(0, False)
    rest = b""

    def read():
        nonlocal rest
        found = []
        while True:
            try:
                block = os.read(0, 65536)
            except BlockingIOError:
                return found
            if not block:
                return None
            *lines, rest = (rest+block).split(b"\n")
            found += map(json.loads, lines)

    def send(pose, velocity, acceleration):
        publisher.publish(ServolRtStream(pos=numeric(pose, (6,), "target TCP").tolist(),
                                         vel=[*map(float, velocity), 0., 0., 0.],
                                         acc=[*map(float, acceleration), 0., 0., 0.], time=HORIZON_S))

    def reply(text):
        try:
            print(text, flush=True)
        except BrokenPipeError:
            pass

    with File(path).open("x", newline="", buffering=1) as stream:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        gc.collect()
        gc.disable()
        reply("ready")
        serve(send, read, reply, writer.writerows)
    node.destroy_node()
    rclpy.try_shutdown()
    return 0


class RtFollow(FollowDriver):
    """follow() replaces the target. stop() brakes on a smooth path, then confirms with MoveStop."""

    stop_call_s = .4

    def __init__(self, node, log):
        self.child = None
        super().__init__(node)
        import dsr_msgs2.srv as srv
        try:
            for key, name in (("SetVelxRt", "set_velx_rt"), ("SetAccxRt", "set_accx_rt")):
                service = getattr(srv, key)
                client = node.create_client(service, PREFIX+"realtime/"+name)
                if not client.wait_for_service(timeout_sec=2.):
                    raise RuntimeError(f"Missing service realtime/{name}")
                self.clients[key] = service, client
            self.child = subprocess.Popen([sys.executable, __file__, str(log)], stdin=subprocess.PIPE,
                                          stdout=subprocess.PIPE, text=True, bufsize=1, start_new_session=True)
            answer = self._answer(8.)
            if answer != "ready":
                raise RuntimeError(f"servol_rt sender did not start. {answer or 'No answer'}")
        except BaseException:
            self.close()
            raise

    def limits(self, v, a):
        """Controller limits for servol_rt. They also set how it slows down if messages stop."""
        self._call("SetVelxRt", trans=1.2*v, rotation=10.)
        self._call("SetAccxRt", trans=1.5*a, rotation=100.)

    def _answer(self, seconds):
        if select.select([self.child.stdout], [], [], seconds)[0]:
            return self.child.stdout.readline().strip()
        return None

    def _send(self, **request):
        if self.child is None or self.child.poll() is not None:
            raise RuntimeError("servol_rt sender ended")
        self.child.stdin.write(json.dumps(request)+"\n")

    def follow(self, start, goal=None, rest_by=None, speed_mm_s=None, accel_mm_s2=None):
        """start: posx (mm, deg) of the resting arm. goal: metres. Without a goal only report that the parent is alive."""
        if goal is None:
            return self._send(do="alive")
        self._send(do="go", start=numeric(start, (6,), "start TCP").tolist(),
                   goal=numeric(goal, (3,), "target").tolist(), rest_by=float(rest_by),
                   v=.001*speed_mm_s, a=.001*accel_mm_s2)

    def stop(self):
        try:
            self._send(do="stop")
            if self._answer(BRAKE_WAIT_S) != "rest":
                raise RuntimeError("no answer")
        except Exception:
            self._kill()     # Without messages the controller decelerates by itself.
        super().stop()

    def _kill(self):
        if self.child is not None:
            self.child.kill()
            self.child.wait()

    def close(self):
        child, self.child = self.child, None
        if child is not None:
            try:
                child.stdin.close()
            except OSError:
                pass
            try:
                child.wait(2.)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
            child.stdout.close()
        super().close()


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1]))
