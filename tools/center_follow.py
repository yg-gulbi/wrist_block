"""HELD-only image centering around the measured GripperDA_v1 TCP.

The background worker only reads controller state and checks IK/FK. Only the
live loop can dispatch one checked step, after a new observation of the same ID.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from time import monotonic

import numpy as np
from scipy.spatial.transform import Rotation

from calibrate import tcp_pose
from live_follow import LiveFollow, MAX_JOINT_STEP
from prepare import rotation_error
from rgb_flight import MAX_AGE_MS
from rgb_track import center


MAX_ANGLE_DEG = 15.
STEP_DEG = 1.25
PLAN_TTL_S = .25
RETRY_S = .3  # Since the last frame processed in time. Only before the first command.
POSE_TOL_DEG = .10
# Scheduling margins, not substitutes for checking the actual dispatch age.
# Reserve 25 ms for the four ready() reads and another 5 ms for current FK.
READY_BUDGET_MS = 25.
CHECK_BUDGET_MS = READY_BUDGET_MS + 5.


def relative(to, start):
    """Base-frame rotation vector in radians."""
    return Rotation.from_matrix(to[:3, :3] @ start[:3, :3].T).as_rotvec()


def rotated(pose, vector):
    target = pose.copy()
    target[:3, :3] = Rotation.from_rotvec(vector).as_matrix() @ pose[:3, :3]
    return target


def aim(pose, mount, ray, point):
    """Shortest rotation placing a fixed point on the image-centre ray.

    The camera centre travels on a sphere around the TCP. Intersect the
    current ray with the sphere of the fruit's TCP distance, then rotate
    the resulting vector onto the fruit. Both vectors are in base axes.
    """
    camera = pose @ mount
    offset = camera[:3, 3]-pose[:3, 3]
    direction = camera[:3, :3] @ ray
    dest = point-pose[:3, 3]
    radius2 = dest @ dest
    if radius2 <= offset @ offset:
        raise RuntimeError("Apple inside camera pivot radius")
    d = offset @ direction
    length = np.sqrt(d*d + radius2 - offset @ offset) - d
    source = offset + length*direction
    axis = np.cross(source, dest)
    norm = np.linalg.norm(axis)
    if norm < 1e-12:
        return np.zeros(3)
    return axis * (np.arctan2(norm, source @ dest) / norm)


@dataclass(frozen=True)
class Plan:
    joints: np.ndarray
    start: np.ndarray
    target: np.ndarray
    step: np.ndarray


class CenterFollow(LiveFollow):
    def __init__(self, geometry, arm, driver, inputs, clock_ns, *, checker, drain=lambda: None):
        super().__init__(geometry, arm, driver, inputs, clock_ns, block=False, drain=drain)
        self.checker = checker
        self.worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="center-ik")
        self.pending = self.turn = None
        self.submitted = None
        self.pose = self.rest_pose
        self.error = self.band = self.dispatch_age = None
        self.frame_stamp = self.decision_age = self.decision_stage = None
        self.deferred = self.retried = False
        self.commanded = self.confirmed = False
        self.good_stamp = None

    def close(self):
        try:
            super().close()
        finally:
            self.worker.shutdown(wait=True, cancel_futures=True)

    def _check_pose(self, q, pose):
        self._check_joints(q)
        xyz = pose[:3, 3]
        if (not self.table.contains(xyz) or np.linalg.norm(xyz-self.tcp) > .001
                or rotation_error(pose, self.base) > MAX_ANGLE_DEG+POSE_TOL_DEG):
            raise RuntimeError("Outside fixed TCP or angular centering bounds")

    def _feedback(self):
        self.decision_stage = "feedback"
        if self.goal is None and self.pending is not None:
            # While stationary, don't compete with the IK worker for a second
            # controller FK on a frame that cannot launch a move. The exposure
            # pose is already checked by camera(). Still require fresh, unchanged
            # joints. Any frame that can move must run full measured FK below.
            busy = not self.pending.done()
            if busy or 1000*self._age(self.frame_stamp) > MAX_AGE_MS-CHECK_BUDGET_MS:
                self.deferred = True
                self.decision_stage = "wait_plan" if busy else "wait_frame"
                self.drain()
                _, latest = self.inputs.latest_joints()
                self._check_joints(latest)
                if np.max(np.abs(latest-self.feedback_q)) > np.deg2rad(.01):
                    raise RuntimeError("Joints changed while waiting for centering checks")
                return
        self.pose = self._measured_pose()
        if self.goal is None:
            if rotation_error(self.pose, self.rest_pose) > POSE_TOL_DEG:
                raise RuntimeError("Uncommanded tool rotation")
            return
        delta = relative(self.pose, self.turn.start)
        step = self.turn.step
        u = np.clip((delta @ step)/(step @ step), 0., 1.)
        if np.linalg.norm(delta-u*step) > np.deg2rad(.15):
            raise RuntimeError("Tool left commanded rotation")

    def _state(self, status):
        if self.decision_age is None and self.frame_stamp is not None:
            self.decision_age = self._age(self.frame_stamp)*1000
        state = super()._state(status)
        state.update(center_mode=True, error_px=self.error.tolist() if self.error is not None else None,
                     band_px=self.band, angle_deg=float(rotation_error(self.pose, self.base)),
                     goal_zyz=self.turn.target[3:].tolist() if self.goal is not None else None,
                     dispatch_age_ms=self.dispatch_age, decision_age_ms=self.decision_age,
                     decision_stage=self.decision_stage, late_retry=self.retried)
        return state

    def _discard(self):
        if self.pending is not None:
            self.pending.cancel()
            self.pending = None

    def late(self):
        """Hold a confirmed apple through a late frame until the first command.

        Nothing is dispatched here. A finished plan may be kept, since the next
        timely frame repeats every check and PLAN_TTL_S still applies. Once a
        command was sent, or without the same apple at hand, disarm as usual.
        """
        if (self.goal is None and not self.commanded and self.anchor is not None
                and self.confirmed and self.good_stamp is not None
                and self._age(self.frame_stamp) >= 0
                and self._age(self.good_stamp) <= RETRY_S):
            self.retried = True
            self.decision_age = self._age(self.frame_stamp)*1000
            return self._state("preparing")
        return self.disarm("stale")

    def disarm(self, reason="stopped"):
        if self.frame_stamp is not None:
            self.decision_age = self._age(self.frame_stamp)*1000
        self._discard()
        self.error = self.dispatch_age = None
        self.commanded = self.confirmed = self.retried = False
        state = super().disarm(reason)
        self.turn = None
        self.pose = self.rest_pose
        return state

    def update(self, stamp, result, fit, *, enable=False):
        self.dispatch_age = self.error = None
        ordered = self.last_stamp is None or stamp > self.last_stamp
        self.frame_stamp, self.decision_stage, self.decision_age = stamp, "input", None
        self.deferred = self.retried = self.confirmed = False
        size = np.asarray(result.get("image_size"), float)
        if size.shape != (2,) or not np.isfinite(size).all() or min(size) <= 0:
            return self.disarm("lost")
        self.band = max(5., float(min(size))*.015)
        if result["state"] == "held" and result.get("at_hand") is True:
            box = np.asarray(result.get("apple"), float)
            k = np.asarray(result.get("k"), float)
            if (k.shape != (4,) or box.ndim != 1 or len(box) < 4
                    or not np.isfinite([*k, *box[:4]]).all()
                    or min(k[:2]) <= 0 or (box[:2] < 0).any() or (box[2:4] > size).any()
                    or (box[:2] >= box[2:4]).any()):
                return self.disarm("lost")
            self.error = center(box)-size*.5
            self.focal = k[:2]
            self.mid = (size*.5-k[2:])/self.focal
            ray = np.array([*self.mid, 1.])
            self.ray = ray/np.linalg.norm(ray)
            point = np.asarray(result.get("xyz"), float)
            self.confirmed = bool(
                ordered and self.armed and result["track_id"] == self.tid
                and result.get("source") in ("YOLO", "NanoTrack")
                and result.get("pose_checked") and result.get("in_view")
                and point.shape == (3,) and np.isfinite(point).all())
        state = super().update(stamp, result, fit, enable=enable)
        if not self.retried:
            self.good_stamp = stamp
        return state

    def _projection(self, pose, point):
        camera = pose @ self.mount
        local = camera[:3, :3].T @ (point-camera[:3, 3])
        if local[2] <= 0:
            raise RuntimeError("Apple behind camera")
        return (local[:2]/local[2]-self.mid)*self.focal

    def _step(self, point):
        vector = aim(self.pose, self.mount, self.ray, point)
        length = np.linalg.norm(vector)
        if length < 1e-9:
            return None
        step = vector * min(.8, np.deg2rad(STEP_DEG)/length)
        # Approach the angular limit in smaller increments, never command
        # outside the startup cone even when the apple stays off-centre.
        while rotation_error(rotated(self.pose, step), self.base) > MAX_ANGLE_DEG:
            step *= .5
            if np.linalg.norm(step) < np.deg2rad(.15):
                return None
        return step

    def _prepare(self, rest, step):
        """Read-only worker. No access to the live service executor or inputs."""
        q, pos, solution = self.checker.snapshot()
        pose = tcp_pose(pos)
        self._check_pose(q, pose)
        if solution != self.solution or rotation_error(pose, rest) > POSE_TOL_DEG:
            raise RuntimeError("Controller changed before centering")
        model_start = self.arm.fk(q)
        for fraction in (.5, 1.):
            expected = rotated(pose, fraction*step)
            if rotation_error(expected, self.base) > MAX_ANGLE_DEG:
                return None
            target = pos.copy()
            target[:3] += fraction*(self.reference[:3]-pos[:3])
            angles = Rotation.from_matrix(expected[:3, :3]).as_euler("ZYZ", degrees=True)
            change = (angles-pos[3:]+180.) % 360.-180.
            if np.max(np.abs(change)) > 2*STEP_DEG:
                raise RuntimeError("Unexpected ZYZ orientation jump")
            target[3:] += change
            candidate = self.checker.ik(target, solution)
            if np.max(np.abs(candidate-q)) > MAX_JOINT_STEP:
                raise RuntimeError("IK branch or joint step changed")
            if np.max(np.abs(candidate-self.q0)) > np.deg2rad(20.):
                return None
            checked = self.checker.fk(candidate)
            self._check_pose(candidate, checked)
            model = self.arm.fk(candidate)
            translation = (target[:3]-pos[:3])*.001
            if (np.linalg.norm(checked[:3, 3]-target[:3]*.001) > .001
                    or rotation_error(checked, expected) > POSE_TOL_DEG
                    or np.linalg.norm(model[:3, 3]-model_start[:3, 3]-translation) > .001
                    or rotation_error(model, rotated(model_start, fraction*step)) > POSE_TOL_DEG):
                raise RuntimeError("Centering IK, FK or relative rotation mismatch")
        return Plan(q, pose, target, step)

    def _monitor_turn(self, stamp, point):
        self.decision_stage = "motion"
        elapsed = monotonic()-self.started
        if elapsed > 1.25:
            return self.disarm("cancelled")
        idle = self.guard.call(self.driver.idle)
        age = self._age(stamp)
        if not 0 <= age <= MAX_AGE_MS*.001:
            return self.disarm("stale")
        if idle and elapsed >= .05:
            if rotation_error(self.pose, tcp_pose(self.turn.target)) <= POSE_TOL_DEG:
                self.guard.finish(stop=False)
                self.rest_pose, self.rest = self.pose, self.current.copy()
                self.goal = self.turn = None
                # Wait for another exposure after reaching the measured endpoint.
                return self._state("centering")
            if elapsed > .15:
                return self.disarm("cancelled")
        error = self._projection(self.pose, point)
        if (np.linalg.norm(error) > self.band and
                aim(self.pose, self.mount, self.ray, point) @ self.turn.step < 0):
            return self.disarm("cancelled")
        self.guard.heartbeat(age)
        return self._state("centering")

    def _follow_held(self, stamp, point, acquiring):
        if self.goal is not None:
            return self._monitor_turn(stamp, point)
        if np.linalg.norm(self.error) <= self.band:
            self._discard()
            self.decision_stage = "centered"
            return self._state("centered")
        if self.pending is not None:
            if monotonic()-self.submitted > PLAN_TTL_S:
                self.decision_stage = "plan_expired"
                self._discard()
                return self.late()
            if self.deferred:
                return self._state("preparing")
        self.decision_stage = "aim"
        # A depth estimate comes from the ray of the same box. Do not use
        # conflicting image and world estimates to initiate a turn.
        projected = self._projection(self.pose, point)
        if np.linalg.norm(projected-self.error) > self.band:
            return self.disarm("lost")
        step = self._step(point)
        if step is None:
            self._discard()
            return self._state("angle_limit")
        if self.pending is not None:
            plan = self.pending.result()
            if plan is None:
                self.pending = None
                return self._state("angle_limit")
            if (np.linalg.norm(step-plan.step) <= np.deg2rad(.35)
                    and np.linalg.norm(self._projection(tcp_pose(plan.target), point))
                    < np.linalg.norm(projected)):
                age_ms = 1000*self._age(stamp)
                if not 0 <= age_ms <= MAX_AGE_MS:
                    return self.late()
                if age_ms > MAX_AGE_MS-READY_BUDGET_MS:
                    self.decision_stage = "wait_frame"
                    return self._state("preparing")
                self.pending = None
                return self._dispatch(stamp, plan)
        self.decision_stage = "plan"
        self.submitted = monotonic()
        self.pending = self.worker.submit(self._prepare, self.rest_pose.copy(), step)
        return self._state("preparing")

    def _dispatch(self, stamp, plan):
        self.decision_stage = "ready"
        if (rotation_error(self.pose, plan.start) > POSE_TOL_DEG
                or not self.guard.call(self.driver.ready)):
            raise RuntimeError("Controller changed during centering checks")
        self.drain()
        _, latest = self.inputs.latest_joints()
        if np.max(np.abs(latest-plan.joints)) > np.deg2rad(.1):
            raise RuntimeError("Stale joint reference before centering")
        age = self._age(stamp)
        if monotonic()-self.submitted > PLAN_TTL_S:
            self.decision_stage = "plan_expired"
            return self.late()
        if not 0 <= age <= MAX_AGE_MS*.001:
            return self.late()
        self.commanded = True
        self.started = monotonic()
        self.decision_stage = "dispatch"
        self.dispatch_age = self.decision_age = age*1000
        self.turn = plan
        self.goal = plan.target[:3]*.001
        self.guard.start(plan.target, False, age)
        return self._state("centering")
