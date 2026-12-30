"""Move the TCP to the estimated contact point while the apple flies, opt-in hardware mode.

Arming is the same as in LiveFollow. After the release every new estimate replaces the
goal of a servol command. Each goal is a place where the arm can still stop before the
contact. X and Z only, one attempt, no strike and no return movement. Metres and seconds.
"""

import csv
from time import monotonic, sleep

import numpy as np

from calibrate import tcp_pose
from live_follow import LiveFollow
from prepare import rotation_error
from rgb_flight import MAX_AGE_MS


RADIUS_M = .100            # Largest distance from the waiting TCP.
SETTLE_S = .060            # At rest this long before the contact, after the command delay.
DELAY_MS = 80.             # Assumed until --rehearse-contact measures it.
START_SIGMA_M = .30        # Rough estimates may start the move. Later ones correct it.
MAX_OFFSET_M = .50         # A throw that misses by more is not followed.
BLIND_S = .25              # Longest time without a new estimate while the arm may still move.
AFTER_S = .10              # Hold the position this long after the contact.
SPEED_MM_S, ACCEL_MM_S2 = 50., 250.          # Defaults, the limits of the existing block.
MAX_SPEED_MM_S, MAX_ACCEL_MM_S2 = 450., 5000.   # Never tested on the robot. Raise step by step.


def check_limits(speed, accel, delay_ms=DELAY_MS):
    if not 0 <= delay_ms <= 200:
        raise ValueError("--track-delay-ms must be within 0..200")
    if not (0 < speed <= MAX_SPEED_MM_S and 0 < accel <= MAX_ACCEL_MM_S2):
        raise ValueError(f"--track-limits must be within {MAX_SPEED_MM_S:.0f} mm/s and {MAX_ACCEL_MM_S2:.0f} mm/s^2")
    return float(speed), float(accel)


def reach(v, t, speed, accel):
    """Distance covered from speed v when the arm must be at rest again after t."""
    v = min(max(v, 0.), speed)
    if t <= v/accel:
        return v*v/(2*accel)   # Already too late, brake.
    peak = min(speed, (accel*t+v)/2)
    return (2*peak*peak-v*v)/(2*accel) + peak*(t-(2*peak-v)/accel)


class ContactTrack(LiveFollow):
    def __init__(self, *args, speed_mm_s=SPEED_MM_S, accel_mm_s2=ACCEL_MM_S2, delay_ms=DELAY_MS, **kwargs):
        self.speed_mm_s, self.accel_mm_s2 = check_limits(speed_mm_s, accel_mm_s2, delay_ms)
        self.delay_s = delay_ms*.001
        self.reserve_s = SETTLE_S+self.delay_s
        self.sent = []
        self.goal = None
        super().__init__(*args, block=True, tcp_only=True, throw_transition=True, **kwargs)
        # Local FK from here on. Controller requests would delay the goals.
        self.tool = np.linalg.solve(self.arm.fk(self.q0), self.base)
        self.ready_checked = False
        self.motion = self.estimated = None
        self._check_region()

    def _check_region(self):
        """Every goal must keep the arm close to the waiting joints. Checked once, at rest."""
        for angle in np.arange(0., 2*np.pi, np.pi/4):
            goal = self._inside(self.tcp+RADIUS_M*np.array([np.cos(angle), 0., np.sin(angle)]))
            target = self._posx(goal)
            q = self.guard.call(self.driver.ik, target, self.solution)
            self._check_joints(q)
            if (np.linalg.norm(self._model(q)[:3, 3]-goal) > .002 or
                    rotation_error(self._model(q), tcp_pose(target)) > .2):
                raise RuntimeError("Local and controller kinematics disagree in the tracking region")

    def _posx(self, goal):
        target = self.reference.copy()
        target[:3] = goal*1000
        return target

    def _inside(self, goal):
        """Nearest point towards the waiting TCP inside the tracking circle and the workspace."""
        offset = goal-self.tcp
        offset[1] = 0.
        offset = offset*min(1., RADIUS_M/max(np.linalg.norm(offset), 1e-9))
        for scale in np.linspace(1., 0., 41):
            point = self.tcp+scale*offset
            point[1] = self.reference[1]*.001
            if self.table.contains(point):
                return point
        raise RuntimeError("Waiting TCP outside the workspace")

    def _model(self, q):
        return self.arm.fk(q) @ self.tool

    def _check_pose(self, q, pose):
        moving = self.goal is not None
        self._check_joints(q)
        offset = pose[:3, 3]-self.tcp
        if (not self.table.contains(pose[:3, 3]) or np.hypot(offset[0], offset[2]) > RADIUS_M+.005
                or abs(offset[1]) > (.005 if moving else .001)
                or rotation_error(pose, self.base) > (.5 if moving else .1)):
            raise RuntimeError("TCP outside the X/Z tracking region or tool orientation changed")

    def camera(self, stamp_ns):
        if self.goal is None:
            return super().camera(stamp_ns)
        q = self.inputs.at(stamp_ns)
        pose = self._model(q)
        self._check_pose(q, pose)
        return pose @ self.mount

    def disarm(self, reason="stopped"):
        self.motion = self.estimated = None
        self.ready_checked = False
        return super().disarm(reason)

    def _held(self, stamp, point):
        state = super()._held(stamp, point)
        if self.anchor is not None and not self.ready_checked:
            # Mode, tool and standby need several requests. Do them before the throw.
            if not self.guard.call(self.driver.ready):
                raise RuntimeError("Controller not ready for a contact move")
            self.ready_checked = True
        return state

    def _estimate(self, result, fit):
        """Contact offset and time from this image, or None."""
        if (result.get("at_hand") is not False or result.get("track_id") != self.tid
                or not fit.get("ballistic", False) and fit.get("status") != "uncertain"
                or fit.get("estimate") is None or fit["uncertainty_m"] > START_SIGMA_M):
            return None
        target, contact = np.asarray(fit["estimate"], float), float(fit["estimate_s"])
        if (not np.isfinite(target).all() or not 0 < contact-self.now_ns()*1e-9 <= 1.
                or np.linalg.norm(target-self.tcp) > MAX_OFFSET_M):
            return None
        return target, contact

    def _flight(self, stamp, result, fit):
        if self.anchor is None:
            return self.disarm("released")
        if self.release is None:
            self.release = stamp
        if (stamp-self.release)*1e-9 > 1. or (result["state"] == "held" and stamp-self.release > 120_000_000):
            return self.disarm("cancelled")
        found = self._estimate(result, fit)
        if found is None:
            return self._state("released")
        if found[1]-self.now_ns()*1e-9 <= self.reserve_s:
            return self.disarm("too_late")
        return self.begin(stamp, *found)

    def _ahead(self, joint_ns, velocity):
        """Position and velocity when a goal sent now takes effect. Earlier goals are still on their way."""
        speed, accel = .001*self.speed_mm_s, .001*self.accel_mm_s2
        position, velocity = self.current.copy(), velocity.copy()
        t, end, step = joint_ns*1e-9-self.delay_s, self.now_ns()*1e-9, .002
        while t < end:
            goal = next((g for at, g in reversed(self.sent) if at <= t), None)
            want = np.zeros(3)
            if goal is not None:
                way = goal-position
                distance = np.linalg.norm(way)
                if distance > 1e-6:
                    want = way/distance*min(speed, np.sqrt(2*accel*distance), distance/step)
            change = want-velocity
            velocity += change*min(1., accel*step/max(np.linalg.norm(change), 1e-9))
            position += velocity*step
            t += step
        return position, velocity

    def begin(self, stamp, target, contact):
        """First goal. The arm was measured at rest on this same image."""
        if not self.guard.call(self.driver.idle):
            raise RuntimeError("Controller moved before the contact move")
        self.motion, self.sent = None, []
        return self.steer(stamp, target, contact)

    def steer(self, stamp, target=None, contact=None):
        """Measure the arm and, with a new estimate, replace the goal."""
        joint_ns, q = self.inputs.latest_joints()
        pose = self._model(q)
        self._check_pose(q, pose)
        self.current, velocity = pose[:3, 3].copy(), np.zeros(3)
        if self.motion is None:
            self.motion = joint_ns, self.current, velocity
        else:
            before, position, velocity = self.motion
            if joint_ns-before >= 5_000_000:   # Joint samples too close together only give noise.
                velocity = (self.current-position)/((joint_ns-before)*1e-9)
                self.motion = joint_ns, self.current, velocity
        if np.linalg.norm(velocity) > .0015*self.speed_mm_s+.05:
            raise RuntimeError("TCP faster than the commanded limit")
        age = self._age(stamp)
        if not 0 <= age <= MAX_AGE_MS*.001:
            return self.disarm("stale")
        first = self.goal is None
        if target is not None:
            self.contact, self.estimated = contact, stamp
        self.left = (self.contact-self.now_ns()*1e-9)*1000
        time = self.left*.001-self.reserve_s
        with self.guard.lock:
            if first:
                self.guard.check()
                if self.guard.deadline is not None:
                    raise RuntimeError("Overlapping motion")
            self.guard.heartbeat(age)
            if target is not None and (time > 0 or first):
                start, speed = self._ahead(joint_ns, velocity)
                way = self._inside(target.copy())-start
                way[1] = 0.
                length = float(np.linalg.norm(way))
                if length > 1e-6:
                    way = way/length
                    length = min(length, reach(float(speed @ way), time, .001*self.speed_mm_s, .001*self.accel_mm_s2))
                goal = self._inside(start+way*length)
                self.goal = goal   # Own the command before it is sent, so any failure stops the arm.
                self.driver.stream(self._posx(goal), self.speed_mm_s, self.accel_mm_s2)
                self.sent.append((self.now_ns()*1e-9, goal))
                if first:
                    self.dispatch_count += 1
                    self.tcp_dispatch_age_ms = age*1000
        return self._state("tracking")

    def update(self, stamp, result, fit, *, enable=False):
        if self.goal is None:
            return super().update(stamp, result, fit, enable=enable)
        self.guard.check()
        interval, self.last_stamp = stamp-self.last_stamp, stamp
        self.tcp_decision_stage, self.tcp_decision_age_ms = "tracking", self._age(stamp)*1000
        self.tcp_dispatch_age_ms = None
        if not 0 < interval <= 100_000_000:
            return self.disarm("stale")
        left = self.contact-self.now_ns()*1e-9
        if left <= -AFTER_S:
            return self.disarm("finished")
        if result.get("at_hand") is True and left > self.reserve_s:
            return self.disarm("cancelled")
        found = self._estimate(result, fit)
        # The apple leaves the picture just before the contact. Keep the last goal until then.
        if found is None and (stamp-self.estimated)*1e-9 > BLIND_S and left > SETTLE_S:
            return self.disarm("lost")
        return self.steer(stamp, *(found or ()))


def rehearse(control, out, *, moves=4):
    """No apple and no camera decision: made-up contacts that jump once on the way. Measures delay, speed and error."""
    limits = f"{control.speed_mm_s:.0f} mm/s, {control.accel_mm_s2:.0f} mm/s^2"
    print(f"REHEARSAL | {moves} short moves at {limits}. Keep people away. Ctrl-C stops.", flush=True)
    sleep(3.)
    period, flight = 1/60, .60
    with (out/"rehearsal.csv").open("x", newline="", buffering=1) as stream:
        log = csv.writer(stream)
        log.writerow("move t_s x_mm y_mm z_mm goal_x_mm goal_z_mm contact_in_s".split())
        for n in range(moves):
            if not control.guard.call(control.driver.ready):
                raise RuntimeError("Controller not ready for the rehearsal")
            _, q = control.inputs.latest_joints()
            origin = control._model(q)[:3, 3]
            begun, start = control.now_ns(), monotonic()
            contact, rows = begun*1e-9+flight, []
            while control.now_ns()*1e-9 < contact+AFTER_S:
                t = monotonic()-start
                offset = np.array([-.080, 0., .020]) if t < .2 else np.array([-.060, 0., .060])
                if n % 2:
                    offset = np.zeros(3)   # Every second move returns to the waiting place.
                (control.begin if control.goal is None else control.steer)(control.now_ns(), control.tcp+offset, contact)
                rows.append((t, *control.current, *control.goal[[0, 2]]))
                log.writerow((n, round(t, 4), *(1000*control.current).round(3), *(1000*control.goal[[0, 2]]).round(3),
                              round(contact-control.now_ns()*1e-9, 4)))
                sleep(max(0., period-(monotonic()-start-t)))
            goal = control.goal.copy()
            control.disarm("finished")
            path = np.array(rows)
            moved = np.linalg.norm(path[:, 1:4]-origin, axis=1)
            late = path[moved > .0005, 0]
            speed = np.linalg.norm(np.diff(path[:, 1:4], axis=0), axis=1)/np.maximum(np.diff(path[:, 0]), 1e-3)
            rest = path[path[:, 0] >= flight][:1]
            miss = 1000*np.linalg.norm(rest[0, 1:4]-goal) if len(rest) else float("nan")
            # The first 0.5 mm take a while at low acceleration. That is not command delay.
            rise = np.sqrt(2*.0005/(.001*control.accel_mm_s2))
            delay = f"command delay about {1000*max(0., late[0]-rise):.0f} ms" if len(late) else "the arm did not move"
            print(f"REHEARSAL | move {n+1} {'back' if n % 2 else 'out'} | {delay} | covers {1000*moved[-1]:.1f} mm | "
                  f"peak {1000*speed.max():.0f} mm/s | {miss:.1f} mm from the goal at contact time", flush=True)
            sleep(.5)
