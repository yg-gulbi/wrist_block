"""Move the TCP to the estimated contact point while the apple flies, opt-in hardware mode.

Arming is the same as in LiveFollow. From HOLDING on, only a separated apple whose path
fits free fall starts the move. Depth jumps during the swing neither start nor end anything.
Every new estimate replaces the target of a servol_rt path. The arm goes as near to it as it can and still stops before the
contact. X and Z only, no strike. The caller may then send it back slowly with go_back().
Metres and seconds.
"""

import csv
from time import monotonic, sleep

import numpy as np

from calibrate import tcp_pose
from contact_fit import depth_sigma
from live_follow import LiveFollow
from prepare import rotation_error
from rgb_flight import MAX_AGE_MS


RADIUS_M = .250            # Largest distance from the waiting TCP. The arm allows less towards +X and +Z.
MIN_REACH_M = .100         # Less than this in any direction means a wrong pose.
REACH_STEP_M, DIRECTIONS = .025, 16
MODEL_ERROR_M, MODEL_ERROR_DEG = .003, .35   # Measured up to 1.8 mm and 0.27 deg at 250 mm. Moves allow 0.5 deg.
MAX_DEG_PER_MM = .32       # A joint turning more per mm would get too fast. Near +X +Z the arm becomes straight.
SETTLE_S = .060            # At rest this long before the contact, after the command delay.
DELAY_MS = 30.             # servol_rt: about 10 ms behind the path, the rest for late messages.
START_SIGMA_M = .30        # Rough estimates may start the move. Later ones correct it.
MAX_OFFSET_M = .50         # A throw that misses by more is not followed.
BLIND_S = .25              # Longest time without a new estimate while the arm may still move.
UNSEEN_S = .35             # HOLDING survives this long without a usable 3D point of the same apple.
AFTER_S = .10              # Hold the position this long after the contact.
BACK_WAIT_S = 1.           # Stay this long after a contact move before going back to the waiting TCP.
BACK_MM_S, BACK_MM_S2 = 50., 250.   # Speed limits of the way back.
BACK_LIMIT_S = 12.         # The longest way back takes about 9.5 s.
HOME_M = .002              # This near to the waiting TCP counts as back.
DEPTH_BEND = .025          # 1/m. Fitted on recorded throws of 2026-12-31. The cause is unknown, see flight.md.
START_WAIT_S = 10.         # Walk to the throwing place first. The single attempt is not used before.
FAR_M, LOW_M = 2.80, -.75   # Observation volume for a throw. RGB_OBSERVATION has 2.40 and -0.50.
SPEED_MM_S, ACCEL_MM_S2 = 50., 250.          # Defaults, the limits of the existing block.
MAX_SPEED_MM_S, MAX_ACCEL_MM_S2 = 800., 5000.   # rt_test.py reached both over 100 mm on 2026-12-31.


def throwing_view(measured):
    """Keep the apple in view while the arm swings back and down. The recorded swings left the usual volume."""
    view = dict(measured["observation"])
    view.update(far_m=max(view["far_m"], FAR_M), min_height_m=min(view["min_height_m"], LOW_M))
    return dict(measured, observation=view)


def joint_limits(speed_mm_s):
    """Input limits (rad, rad/s) for this TCP speed. The held-apple limit of 20 deg/s stops a contact move at once."""
    return dict(max_excursion=np.deg2rad(ContactTrack.joint_range_deg),
                max_rate=np.deg2rad(min(180., 20.+.3*speed_mm_s)))   # J3 needs up to about 0.25 deg/mm.


def check_limits(speed, accel, delay_ms=DELAY_MS):
    if not 0 <= delay_ms <= 200:
        raise ValueError("--track-delay-ms must be within 0..200")
    if not (0 < speed <= MAX_SPEED_MM_S and 0 < accel <= MAX_ACCEL_MM_S2):
        raise ValueError(f"--track-limits must be within {MAX_SPEED_MM_S:.0f} mm/s and {MAX_ACCEL_MM_S2:.0f} mm/s^2")
    return float(speed), float(accel)


class ContactTrack(LiveFollow):
    joint_range_deg = 50.   # J3 turns 45 deg to reach 250 mm away in -X -Z (URDF).
    recover = True           # Image work can pause for 0.15 s when the apple hits. The next throw still counts.
    max_depth_gaps = 4       # 67 ms at 60 Hz, as 2 were at 30 Hz.

    def __init__(self, *args, speed_mm_s=SPEED_MM_S, accel_mm_s2=ACCEL_MM_S2, delay_ms=DELAY_MS, **kwargs):
        self.speed_mm_s, self.accel_mm_s2 = check_limits(speed_mm_s, accel_mm_s2, delay_ms)
        self.delay_s = delay_ms*.001
        self.reserve_s = SETTLE_S+self.delay_s
        self.goal = None
        super().__init__(*args, block=True, tcp_only=True, throw_transition=True, **kwargs)
        # Local FK from here on. Controller requests would delay the goals.
        self.tool = np.linalg.solve(self.arm.fk(self.q0), self.base)
        self.ready_checked = False
        self.motion = self.estimated = self.seen = None
        self.back_until, self.stopped_at = None, float("-inf")
        self._check_region()
        self.guard.call(self.driver.limits, self.speed_mm_s, self.accel_mm_s2)

    def _check_region(self):
        """Find how far the arm may go in each direction. Checked once, at rest, with the controller IK.

        A direction ends where a joint turns too far or too fast per mm (the arm gets straight),
        or at the workspace edge.
        """
        angles = 2*np.pi*np.arange(DIRECTIONS)/DIRECTIONS
        self.reach = np.zeros(DIRECTIONS)
        for n, angle in enumerate(angles):
            before = self.q0
            for r in REACH_STEP_M*np.arange(1, round(RADIUS_M/REACH_STEP_M)+1):
                goal = self.tcp+r*np.array([np.cos(angle), 0., np.sin(angle)])
                goal[1] = self.reference[1]*.001
                if not self.table.contains(goal):
                    break
                target = self._posx(goal)
                q = self.guard.call(self.driver.ik, target, self.solution)
                try:
                    self._check_joints(q)
                    slow = np.max(np.abs(q-before)) <= np.deg2rad(MAX_DEG_PER_MM)*1000*REACH_STEP_M
                except RuntimeError:
                    slow = False
                if not slow:
                    if r <= MIN_REACH_M+1e-9:
                        raise RuntimeError(f"Joint limits allow less than {1000*MIN_REACH_M:.0f} mm at {np.rad2deg(angle):.0f} deg")
                    break
                model = self._model(q)
                if (np.linalg.norm(model[:3, 3]-goal) > MODEL_ERROR_M or
                        rotation_error(model, tcp_pose(target)) > MODEL_ERROR_DEG):
                    raise RuntimeError("Local and controller kinematics disagree in the tracking region")
                self.reach[n], before = r, q

    def _posx(self, goal):
        target = self.reference.copy()
        target[:3] = goal*1000
        return target

    def _inside(self, goal):
        """Nearest point towards the waiting TCP inside the reach of this direction and the workspace."""
        offset = goal-self.tcp
        offset[1] = 0.
        turn = np.arctan2(offset[2], offset[0])/(2*np.pi)*DIRECTIONS
        limit = min(self.reach[int(np.floor(turn+1e-6)) % DIRECTIONS], self.reach[int(np.ceil(turn-1e-6)) % DIRECTIONS])
        offset = offset*min(1., limit/max(np.linalg.norm(offset), 1e-9))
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
        moved = self.goal is not None
        self.motion = self.estimated = self.back_until = None
        self.ready_checked = False
        state = super().disarm(reason)
        if moved:
            self.stopped_at = monotonic()
        return state

    @property
    def away(self):
        """The arm does not rest at the waiting TCP. No throw is prepared there."""
        return self.goal is not None or np.linalg.norm(self.rest-self.tcp) > HOME_M

    def may_go_back(self):
        return (self.goal is None and not self.armed and self.away
                and monotonic() >= self.stopped_at+BACK_WAIT_S)

    def go_back(self, stamp):
        """Start the slow way back to the waiting TCP. update() then supervises it on every image."""
        self.guard.check()
        interval, self.last_stamp = stamp-(self.last_stamp or 0), stamp
        self._feedback()
        if not 0 < interval <= 100_000_000:
            return self._state("disarmed")
        if not self.guard.call(self.driver.ready):
            raise RuntimeError("Controller not ready for the way back")
        age = self._age(stamp)
        if not 0 <= age <= MAX_AGE_MS*.001:
            return self._state("disarmed")
        with self.guard.lock:
            self.guard.heartbeat(age)
            self.motion, self.back_until = None, monotonic()+BACK_LIMIT_S
            self.goal = self._inside(self.tcp.copy())
            self.driver.follow(self._posx(self.rest), self.goal, self.back_until, BACK_MM_S, BACK_MM_S2)
        return self._state("returning")

    def _going_back(self, stamp):
        self.guard.check()
        interval, self.last_stamp = stamp-self.last_stamp, stamp
        self.tcp_decision_stage, self.tcp_decision_age_ms = "returning", self._age(stamp)*1000
        self.tcp_dispatch_age_ms = None
        speed = self._measure(BACK_MM_S)
        age = self._age(stamp)
        if not 0 < interval <= 100_000_000 or not 0 <= age <= MAX_AGE_MS*.001:
            return self.disarm("stale")      # Stops. The caller may start again.
        if np.linalg.norm(self.current-self.goal) < .5*HOME_M and speed < .005:
            return self.disarm("returned")
        if monotonic() > self.back_until:
            raise RuntimeError("The arm did not get back to the waiting TCP")
        with self.guard.lock:
            if self.guard.expired():
                return self.disarm("stale")
            self.guard.heartbeat(age)
            self.driver.follow(None)
        return self._state("returning")

    def _depth_noise(self, point):
        # At 60 Hz the fixed limit is 50 mm, but depth jumped 52 and 61 mm at 2.5 m and ended HOLDING.
        camera = self.current-self.tcp+self.base[:3, 3]+self.base[:3, :3] @ self.mount[:3, 3]
        return 2*depth_sigma(np.linalg.norm(point-camera))

    def _held(self, stamp, point):
        state = super()._held(stamp, point)
        if self.anchor is not None and not self.ready_checked:
            # Mode, tool and standby need several requests. Do them before the throw.
            if not self.guard.call(self.driver.ready):
                raise RuntimeError("Controller not ready for a contact move")
            self.ready_checked = True
            self.seen = stamp
        return state

    def _wait_for_flight(self, stamp, result, fit):
        """HOLDING until the flight fit decides. The arm is at rest, so a bad image is only skipped."""
        self.guard.check()
        self.last_stamp = stamp
        age = self._age(stamp)
        self.tcp_decision_stage, self.tcp_decision_age_ms = "waiting_flight", age*1000
        self.tcp_dispatch_age_ms = None
        if (result.get("track_id") != self.tid or result.get("state") not in ("held", "separated", "flight")
                or result.get("source") not in ("YOLO", "NanoTrack")):
            return self.disarm("lost")
        self._feedback()
        separated = result["state"] != "held" and result.get("at_hand") is False
        xyz = result.get("xyz")
        if (xyz is not None and np.isfinite(xyz).all() and result.get("in_view") and not result.get("hand_pending")
                and (separated or (np.asarray(xyz)-self.face) @ self.normal >= .50)):
            self.seen = stamp
        if (stamp-self.seen)*1e-9 > UNSEEN_S:
            return self.disarm("outside_view")
        if separated:
            if 0 <= self._age(stamp) <= MAX_AGE_MS*.001:
                return self._flight(stamp, result, fit)
            return self._state("released" if self.release is not None else "holding")
        if result.get("at_hand") is True:
            self.release = None   # Still in the hand. A short separation was a wrong wrist.
        return self._state("holding")

    def _estimate(self, result, fit):
        """Contact offset and time from this image, or None. An estimate exists only for a free-fall path."""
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
        if (stamp-self.release)*1e-9 > 1.:
            return self.disarm("cancelled")
        found = self._estimate(result, fit)
        if found is None:
            return self._state("released")
        if found[1]-self.now_ns()*1e-9 <= self.reserve_s:
            return self.disarm("too_late")
        return self.begin(stamp, *found)

    def begin(self, stamp, target, contact):
        """First goal. The arm was measured at rest on this same image."""
        if not self.guard.call(self.driver.idle):
            raise RuntimeError("Controller moved before the contact move")
        self.motion = None
        return self.steer(stamp, target, contact)

    def _measure(self, limit_mm_s):
        """Read the arm into self.current and check it. Returns its speed in m/s."""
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
        speed = float(np.linalg.norm(velocity))
        if speed > .0015*limit_mm_s+.05:
            raise RuntimeError("TCP faster than the commanded limit")
        return speed

    def steer(self, stamp, target=None, contact=None):
        """Measure the arm and, with a new estimate, replace the goal."""
        self._measure(self.speed_mm_s)
        age = self._age(stamp)
        if not 0 <= age <= MAX_AGE_MS*.001:
            return self.disarm("stale")
        first = self.goal is None
        if target is not None:
            self.contact, self.estimated = contact, stamp
        self.left = (self.contact-self.now_ns()*1e-9)*1000
        time = self.left*.001-self.reserve_s
        with self.guard.lock:
            if self.guard.expired():   # The sender has forgotten this move. Never extend it.
                return self.disarm("stale")
            if first:
                self.guard.check()
                if self.guard.deadline is not None:
                    raise RuntimeError("Overlapping motion")
            self.guard.heartbeat(age)
            if target is not None and (time > 0 or first):
                self.goal = self._inside(target.copy())   # Own the command before it is sent, so any failure stops the arm.
                self.driver.follow(self._posx(self.rest), self.goal, monotonic()+time, self.speed_mm_s, self.accel_mm_s2)
                if first:
                    self.dispatch_count += 1
                    self.tcp_dispatch_age_ms = age*1000
            else:
                self.driver.follow(None)   # The sender brakes if it hears nothing.
        return self._state("tracking")

    def update(self, stamp, result, fit, *, enable=False):
        if self.back_until is not None:
            return self._going_back(stamp)
        if self.goal is None:
            if self.anchor is not None:
                return self._wait_for_flight(stamp, result, fit)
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
