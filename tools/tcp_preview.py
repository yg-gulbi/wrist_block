"""Point TCP, fixed base Y and fixed wrist. Simulation only, no robot I/O."""

from dataclasses import dataclass
from math import isfinite, ulp

import numpy as np

from block_estimate import early_estimate
from rgb_motion import MotionPreview


TCP_FIELDS = ("tcp_only", "early_x_m", "early_y_m", "early_z_m", "early_left_ms",
              "early_uncertainty_m", "tcp_error_m", "tcp_refined")


def tcp_geometry(geometry):
    """First contact when the nearer ball surface reaches the TCP's Y.

    Keep the actual camera extrinsics and observation volume out of this
    virtual crossing calculation. Neither a pad offset nor a pad radius applies.
    """
    y = np.asarray(geometry["normal"]).reshape(3)[1]
    if not isfinite(y) or y == 0:
        raise ValueError("TCP preview requires a throw from the +Y or -Y side")
    return dict(geometry, face=np.asarray(geometry["T_base_tcp"])[:3, 3].copy(),
                normal=np.array([0., np.sign(y), 0.]))


def _split(points, u):
    """de Casteljau subdivision of a Bézier segment at normalised time u."""
    left, right = [points[0]], [points[-1]]
    while len(points) > 1:
        points = points[:-1] + u * (points[1:] - points[:-1])
        left.append(points[0])
        right.append(points[-1])
    return np.array(left), np.array(right[::-1])


def _bounded(points, duration, limits, depth=3):
    # A Bézier derivative stays in the convex hull of its control vectors.
    # Subdivide when a hull is inconclusive. Never accept on samples alone.
    v = np.diff(points, axis=0) * (5 / duration)
    a = np.diff(v, axis=0) * (4 / duration)
    if (np.max(np.linalg.norm(v, axis=1)) <= limits.max_speed_mps and
            np.max(np.linalg.norm(a, axis=1)) <= limits.max_accel_mps2):
        return True
    return depth > 0 and all(_bounded(part, duration/2, limits, depth-1)
                             for part in _split(points, .5))


@dataclass
class StopPath:
    start: float
    duration: float
    contact: float
    points: np.ndarray

    @property
    def goal(self):
        return self.points[-1]

    def state(self, now):
        """Position, velocity and acceleration, including the stationary tail."""
        elapsed = now - self.start
        if elapsed >= self.duration:
            return self.goal.copy(), np.zeros(3), np.zeros(3)
        d = max(elapsed, 0.)
        # Differentiate the longer half to avoid dividing by a tiny duration.
        left, right = _split(self.points, d/self.duration)
        if d < self.duration * .5:
            p, q, r = right[:3]
            return p, 5*(q-p)/(self.duration-d), 20*((r-q)-(q-p))/(self.duration-d)**2
        p, q, r = left[-1:-4:-1]
        return p, 5*(p-q)/d, 20*((p-q)-(q-r))/d**2

    @classmethod
    def from_state(cls, now, duration, contact, state, goal):
        # First three controls preserve position, velocity and acceleration.
        # The last three coincide so that the TCP arrives at rest.
        p, v, a = state
        step = v * (duration/5)
        points = np.array([p, p+step, p+2*step+a*(duration**2/20), goal, goal, goal])
        return cls(now, duration, contact, points)


class TCPPreview(MotionPreview):
    """Track every exposure, but accept only feasible, confirmed X/Z refinements."""

    def __init__(self, geometry, predictor):
        super().__init__(tcp_geometry(geometry))
        self.predictor = predictor
        self.refined = False

    def _follow(self, point, now, dt):
        # Observe the hand without moving away from the current ready position.
        self.cancelled = False
        return self._result("held", "holding", self.position)

    def _crossing(self, goal, fit, now, left):
        goal[1] = self.tcp[1]
        contact = fit["contact_s"]
        available = left*.001 - self.limits.reserve_s
        path = self.path
        if path is None:
            need = self.limits.move_time(float(np.linalg.norm(goal-self.position)))
            if need > available:
                required = 1000*(need+self.limits.reserve_s)
                return self._result("flight", "too_late", required=required, left=left)
            # Use half of the slack to leave capacity for subsequent corrections.
            duration = (need+available)/2 if need else 0.
            rest = self.position, np.zeros(3), np.zeros(3)
            path = StopPath.from_state(now, duration, contact, rest, goal)
        else:
            if now >= path.contact:
                return self._stop("expired", "flight")
            delta = np.linalg.norm(goal-path.goal)
            if delta >= .012 or abs(contact-path.contact) >= .005:
                return self._stop("cancelled", "flight")
            remaining = path.duration-(now-path.start)
            # ROS epoch stamps lose sub-microsecond precision when the measured
            # age is added before rather than after subtracting two stamps.
            tolerance = max(1e-9, 2*ulp(now))
            # Once stationary, stay stopped, even if another measurement arrives.
            if remaining > 0 and available > 0 and (delta > 1e-9 or remaining > available+tolerance):
                candidate = StopPath.from_state(now, available, contact, path.state(now), goal)
                if (self.table.contains(candidate.points).all() and
                        _bounded(candidate.points, available, self.limits)):
                    path = candidate
                    self.refined = True
            if path.duration-(now-path.start) > available+tolerance:
                return self._stop("cancelled", "flight")
        self.path = path
        self.position = path.state(now)[0]
        remaining = path.duration-(now-path.start)
        return self._result("flight", "intercepting" if remaining > 0 else "arrived",
                            path.goal, max(0., remaining+self.limits.reserve_s)*1000, left)

    def update(self, stamp_s, result, fit, age_ms):
        self.refined = False
        motion = super().update(stamp_s, result, fit, age_ms)
        early = None
        if motion["status"] == "released" and not self.cancelled:
            early = early_estimate(self.predictor, fit, stamp_s, age_ms)
        error = None
        if fit.get("status") == "confirmed" and motion["status"] in ("too_late", "intercepting", "arrived"):
            error = float(np.linalg.norm(self.position - fit["target"]))
        values = (1, *(early["target"] if early else (None,)*3),
                  early["time_left_ms"] if early else None, early["uncertainty_m"] if early else None,
                  error, int(self.refined))
        motion["tcp_preview"] = dict(zip(TCP_FIELDS, values, strict=True))
        return motion
