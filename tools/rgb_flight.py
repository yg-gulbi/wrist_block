"""STEP 5–6. Estimate contact with a virtual plane and check simulated travel time.

Timestamps refer to exposure, coordinates to the robot base in metres. The model
and fit thresholds follow src/tracker.cpp. No plans, ROS clients or robot I/O.
"""

from collections import deque
from math import exp, isfinite, sqrt

import numpy as np

from check_workspace import Limits, Table


GRAVITY = np.array([0., 0., -9.81])
MIN_APPROACH = .20
MAX_AGE_MS = 100.  # For the RGB preview, never a motion timing allowance.
MAX_FRAME_GAP_S = .060
MAX_DEPTH_GAP_S = .110  # Two missing frames plus the returning sample at ~30 Hz.
DEPTH_SIGMA_M = .006   # Initial noise assumption for the return check, not calibrated accuracy.
MIN_SPAN_S = .100
FIT_COUNT = 6
MAX_UNCERTAINTY_M = .023
TIMING_FIELDS = ("reach_status", "move_m", "required_ms", "time_left_ms",
                 "reachable_m", "speed_mps", "gap_frames")


def plausible_step(delta, dt):
    return np.linalg.norm(delta) <= .025 + 12*dt


def factors(t, drag):
    """Displacement = velocity * f + gravity * h, including the k=0 limit."""
    if drag == 0:
        return t, .5*t*t
    f = -np.expm1(-drag*t)/drag
    h = np.where(np.abs(drag*t) < 1e-5, t*t*(.5-drag*t/6), (t-f)/drag)
    return f, h


def intersection(distance, speed, accel, drag):
    """First approaching surface crossing within the next second."""
    if distance <= 0 or speed >= -MIN_APPROACH:
        return None
    if not drag:
        disc = speed*speed - 2*accel*distance
        if disc <= MIN_APPROACH**2:
            return None
        dt = 2*distance / (sqrt(disc) - speed)
        return dt if dt <= 1 else None
    lo, hi = 0., 1.
    if accel > 0:
        hi = min(hi, np.log1p(-drag*speed/accel)/drag)
    f, h = factors(hi, drag)
    if distance + speed*f + accel*h > 0:
        return None
    for _ in range(32):
        mid = (lo+hi)/2
        f, h = factors(mid, drag)
        if distance + speed*f + accel*h > 0:
            lo = mid
        else:
            hi = mid
    return hi


def consistent_return(samples, stamp, point, drag):
    """Kalman innovation check for the first depth after a short RGB-only gap.

    Propagate position and velocity under known gravity and linear drag. All
    three axes share a 2x2 covariance in units of position measurement variance.
    Only raw observations are used for the contact fit, never filter predictions.
    """
    (first, a), (last, b) = samples[0], samples[1]
    f, h = factors(first-last, drag)
    if abs(f) < 1e-6:
        return False
    # The first two independent readings determine the initial state at b.
    state = np.array([b, (a-b-h*GRAVITY)/f])
    cov = np.array([[1., -1/f], [-1/f, 2/f**2]])
    for now, measured in [*list(samples)[2:], (stamp, point)]:
        dt = now-last
        f, h = factors(dt, drag)
        transition = np.array([[1., f], [0., exp(-drag*dt)]])
        state = transition @ state + np.array([h, f])[:, None]*GRAVITY
        cov = transition @ cov @ transition.T
        residual = measured-state[0]
        variance = 1 + cov[0, 0]
        if now == stamp:
            # Limit the 3-sigma gate even when the short history is poorly conditioned.
            gate = min(.025 + .4*dt, 3*DEPTH_SIGMA_M*sqrt(variance))
            return np.linalg.norm(residual) <= gate
        gain = cov[:, 0]/variance
        state += np.outer(gain, residual)
        cov -= np.outer(gain, cov[0])
        last = now


class ContactPlane:
    """Measured reference and simulation limits shared by the fit and TCP preview."""

    def __init__(self, geometry):
        self.face = np.asarray(geometry["face"], float).reshape(3)
        self.normal = np.asarray(geometry["normal"], float).reshape(3)
        self.tcp = np.asarray(geometry["T_base_tcp"], float)[:3, 3]
        self.radius = float(geometry["object"]["radius_m"])
        self.drag = float(geometry["object"].get("drag_per_s", 0.))
        self.table = Table(**geometry["tcp_workspace"])
        # Legacy logs without a workspace use the project's simulation defaults.
        params = geometry.get("workspace", {})
        if "workspace" in geometry and (
                not isinstance(params, dict) or set(params) != {"max_speed_mps", "max_accel_mps2", "reserve_s"}
                or not all(isinstance(value, (int, float)) and not isinstance(value, bool)
                           and isfinite(value) and value > 0 for value in params.values())):
            raise ValueError("Invalid simulation speed, acceleration or reserve")
        self.limits = Limits(max_travel_m=None, **params)
        if (not np.all(np.isfinite(self.face)) or not abs(np.linalg.norm(self.normal)-1) < 1e-5
                or not 0 < self.radius <= .1 or not 0 <= self.drag <= 5
                or not self.table.contains(self.tcp)):
            raise ValueError("Invalid TCP reference, plane or apple model")


class FlightPredictor(ContactPlane):
    """Keep a short history of measured centres belonging to one RGB track."""

    def __init__(self, geometry):
        super().__init__(geometry)
        self.samples = deque()
        self._clear()

    def _clear(self):
        self.samples.clear()
        self.track_id = self.previous = None
        self.last_frame = None
        self.return_stamp = None
        self.stable = self.gap_frames = 0

    def _result(self, status, **details):
        if status not in ("confirming", "confirmed", "outside_tcp"):
            self.previous = None
            self.stable = 0
        r = dict(status=status, samples=len(self.samples), stable=self.stable,
                 ballistic=False, target=None, contact_s=None, remaining_ms=None,
                 rms_m=None, uncertainty_m=None, az_mps2=None, velocity=None, inside_tcp=None,
                 reach_status="expired" if status == "late" else "idle", speed_mps=None,
                 move_m=None, required_ms=None, time_left_ms=None, reachable_m=None,
                 gap_frames=self.gap_frames)
        r.update(details)
        return r

    def finish(self, prediction, stamp_s, age_ms):
        """Account for the fit itself before showing the remaining time on live frames."""
        if prediction["status"] == "idle":
            return prediction
        if not -2 <= age_ms <= MAX_AGE_MS:
            self._clear()
            return self._result("stale")
        if prediction["status"] in ("confirming", "confirmed", "outside_tcp", "late"):
            remaining = (prediction["crossing_s"] - stamp_s)*1000 - age_ms
            if remaining <= 0 or prediction["status"] == "late":
                return self._result("late", ballistic=True, time_left_ms=remaining, crossing_s=prediction["crossing_s"],
                                    inside_tcp=prediction["inside_tcp"], velocity=prediction["velocity"],
                                    speed_mps=prediction["speed_mps"], az_mps2=prediction["az_mps2"],
                                    rms_m=prediction["rms_m"], uncertainty_m=prediction["uncertainty_m"])
            prediction["time_left_ms"] = remaining
            prediction["reachable_m"] = self.limits.reachable(remaining*.001)
            if prediction["status"] == "confirming":
                prediction["reach_status"] = "pending"
            else:
                prediction["remaining_ms"] = remaining
                if not prediction["inside_tcp"]:
                    prediction["reach_status"] = "outside_tcp"
                elif remaining < prediction["required_ms"]:
                    prediction["reach_status"] = "too_late"
                else:
                    prediction["reach_status"] = "within_time"
        return prediction

    def update(self, stamp_s, result, age_ms):
        tid = result["track_id"]
        if (tid is None or result["state"] not in ("separated", "flight")
                or result.get("at_hand") is not False or result["source"] not in ("YOLO", "NanoTrack")):
            self._clear()
            return self._result("idle")
        if self.track_id != tid:
            self._clear()
        if not isfinite(stamp_s) or not -2 <= age_ms <= MAX_AGE_MS:
            self._clear()
            return self._result("stale")
        if self.last_frame is not None and not 0 < stamp_s-self.last_frame <= MAX_FRAME_GAP_S:
            self._clear()
            return self._result("discontinuity")
        xyz = result.get("xyz")
        if (xyz is None and result.get("in_view") is not False and len(self.samples) >= 2
                and self.gap_frames < 2 and stamp_s-self.samples[-1][0] <= MAX_DEPTH_GAP_S):
            self.last_frame = stamp_s
            self.gap_frames += 1
            return self._result("missing_depth")
        if xyz is None or len(xyz) != 3 or not np.all(np.isfinite(xyz)):
            self._clear()
            return self._result("missing_depth")
        if not result.get("in_view"):
            self._clear()
            return self._result("outside_view")
        p = np.asarray(xyz, float)
        if self.samples:
            last_stamp, last = self.samples[-1]
            dt = stamp_s-last_stamp
            if (dt > MAX_DEPTH_GAP_S or not plausible_step(p-last, dt) or
                    (self.gap_frames and not consistent_return(self.samples, stamp_s, p, self.drag))):
                self._clear()
                return self._result("discontinuity")
        self.track_id = tid
        self.last_frame = stamp_s
        if self.gap_frames:
            self.return_stamp = stamp_s
        self.gap_frames = 0
        self.samples.append((stamp_s, p.copy()))
        # When a verified depth gap is still in the fit, retain one more
        # actual centre to stabilize the velocity estimate. Never wait for it
        # before starting the fit, extrapolate missing points or extend 250 ms.
        while stamp_s-self.samples[0][0] > .250:
            self.samples.popleft()
        while len(self.samples) > FIT_COUNT and stamp_s-self.samples[1][0] >= MIN_SPAN_S:
            if (len(self.samples) == FIT_COUNT + 1 and self.return_stamp is not None
                    and self.samples[0][0] < self.return_stamp):
                break
            self.samples.popleft()
        start = self.samples[0][0]
        if len(self.samples) < FIT_COUNT or stamp_s-start < MIN_SPAN_S:
            return self._result("collecting")

        projection, details = self.project_samples()
        if projection is None:
            return self._result(**details)
        target, contact = projection
        uncertainty = details["uncertainty_m"]
        remaining = (contact-stamp_s)*1000-age_ms
        if remaining <= 0:
            return self._result("late", time_left_ms=remaining, crossing_s=contact, **details)
        if not isfinite(uncertainty) or uncertainty > MAX_UNCERTAINTY_M:
            return self._result("uncertain", **details)
        same = (self.previous is not None and np.linalg.norm(self.previous[0]-target) < .012
                and abs(self.previous[1]-contact) < .005)
        self.stable = self.stable+1 if same else 1
        self.previous = target, contact
        # Fixed orientation: TCP translation equals pad-centre translation.
        distance = float(np.linalg.norm(target-self.face))
        details.update(crossing_s=contact, move_m=distance,
                       required_ms=1000*(self.limits.move_time(distance)+self.limits.reserve_s))
        status = "confirming"
        if self.stable >= 3:
            status = "confirmed" if details["inside_tcp"] else "outside_tcp"
            details.update(target=target.tolist(), contact_s=contact)
        return self.finish(self._result(status, **details), stamp_s, age_ms)

    def project_samples(self):
        """Project measured points without modifying the sample window or confirmation state."""
        start, first = self.samples[0]
        stamp_s, p = self.samples[-1]
        if (first-p) @ self.normal <= MIN_APPROACH*(stamp_s-start):
            return None, dict(status="slow")

        # Fit vertical curvature independently of the fixed gravity assumption.
        t = np.array([s-stamp_s for s, _ in self.samples])
        points = np.array([point for _, point in self.samples])
        centered = t-t.mean()
        q = centered**2
        q -= q.mean() + centered*((q @ centered)/(centered @ centered))
        if q @ q < 1e-14:
            return None, dict(status="discontinuity")
        az = float(2 * (q @ (points[:, 2]-p[2])) / (q @ q))
        if abs(az-GRAVITY[2]) > 5.:
            return None, dict(status="non_ballistic", az_mps2=az)

        # Fit the velocity at the latest exposure. All three axes share the same times.
        f, h = factors(t, self.drag)
        corrected = points - h[:, None]*GRAVITY
        u = f-f.mean()
        var = u @ u
        velocity = u @ (corrected-corrected.mean(axis=0))/var
        p0 = corrected.mean(axis=0) - f.mean()*velocity
        error = corrected - p0 - f[:, None]*velocity
        n = len(t)
        rss = float(np.sum(error**2))
        rms = sqrt(rss/n)
        details = dict(az_mps2=az, velocity=velocity.tolist(), rms_m=rms,
                       speed_mps=float(np.linalg.norm(velocity)))
        speed = float(velocity @ self.normal)
        if rms > .012 or details["speed_mps"] > 12 or speed >= -MIN_APPROACH:
            return None, dict(status="uncertain", **details)
        details["ballistic"] = True
        delay = intersection((p0-self.face) @ self.normal-self.radius, speed,
                             GRAVITY @ self.normal, self.drag)
        if delay is None:
            return None, dict(status="no_intercept", **details)
        f1, h1 = factors(delay, self.drag)
        v1 = velocity*exp(-self.drag*delay) + GRAVITY*f1
        approach = -v1 @ self.normal
        if approach <= MIN_APPROACH:
            return None, dict(status="no_intercept", **details)
        target = p0 + velocity*f1 + GRAVITY*h1 - self.radius*self.normal
        # Map pad translation back to TCP coordinates before checking the table.
        details["inside_tcp"] = bool(self.table.contains(self.tcp + (target-self.face)))
        gain = sqrt(1/n + (f1-f.mean())**2/var)
        sigma = max(.0015, sqrt(rss/(n-2)))
        uncertainty = float(sigma*gain*np.linalg.norm(v1)/approach)
        details["uncertainty_m"] = uncertainty
        return (target, float(stamp_s+delay)), details


class PreviewPredictor(FlightPredictor):
    """Fixed-camera simulation only. Recover the first of two separation cues."""

    def __init__(self, geometry):
        super().__init__(geometry)
        self._cue = None

    def finish(self, prediction, stamp_s, age_ms):
        # The observer measures age again after update(), even on idle frames.
        if not -2 <= age_ms <= MAX_AGE_MS:
            self._cue = None
        return super().finish(prediction, stamp_s, age_ms)

    def update(self, stamp_s, result, age_ms):
        cue, self._cue = self._cue, None
        fit = super().update(stamp_s, result, age_ms)
        if (result["state"] == "held" and result.get("at_hand") is False
                and result["track_id"] is not None and result["source"] in ("YOLO", "NanoTrack")
                and result.get("in_view") and isfinite(stamp_s) and -2 <= age_ms <= MAX_AGE_MS):
            point = np.asarray(result.get("xyz"), float)
            if point.shape == (3,) and np.isfinite(point).all():
                self._cue = (result["track_id"], stamp_s, point.copy())
        elif cue is not None and fit["status"] == "collecting" and fit["samples"] == 1:
            # The current frame passed all separation and measurement checks.
            # Never discard it if the preceding observation was inconsistent.
            tid, stamp, point = cue
            dt = stamp_s-stamp
            delta = point-self.samples[0][1]
            if (tid == self.track_id and 0 < dt <= MAX_FRAME_GAP_S
                    and delta @ self.normal > MIN_APPROACH*dt and plausible_step(delta, dt)):
                self.samples.appendleft((stamp, point))
                fit.update(samples=len(self.samples), release_cue_used=True)
        return fit


class ReplayPredictor(FlightPredictor):
    """Recover the exposures measured between the release and its late confirmation.

    Hand evidence confirms a separation some frames after it happened. Keep the recent
    measured centres of the held track and pass them, in order, through the unchanged
    rules once the separation is confirmed. Nothing is estimated while the apple is held.
    """
    HISTORY_S = .350

    def __init__(self, geometry):
        super().__init__(geometry)
        self.recent = deque()

    def update(self, stamp_s, result, age_ms):
        released = result["state"] in ("separated", "flight") and result.get("at_hand") is False
        replayed = 0
        if released and self.recent:
            for stamp, past in self.recent:
                if past["track_id"] == result["track_id"] and 0 < stamp_s-stamp <= self.HISTORY_S:
                    super().update(stamp, past, 0.)
                    replayed += 1
            self.recent.clear()
        elif not released and result["track_id"] is not None and isfinite(stamp_s):
            self.recent.append((stamp_s, dict(state="separated", at_hand=False, track_id=result["track_id"],
                                              source=result["source"], xyz=result.get("xyz"),
                                              in_view=result.get("in_view"))))
            while stamp_s-self.recent[0][0] > self.HISTORY_S:
                self.recent.popleft()
        fit = super().update(stamp_s, result, age_ms)
        if replayed:
            fit["replayed"] = replayed
        return fit
