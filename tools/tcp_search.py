"""Short-horizon search using the camera at the next exposure, never a detection."""

import numpy as np

from rgb_flight import GRAVITY, MAX_FRAME_GAP_S, MAX_UNCERTAINTY_M, factors


class BallSearch:
    def __init__(self):
        self.used = 0
        self.reset()

    def reset(self):
        self.track_id = self.stamp = None

    def update(self, predictor, fit, stamp):
        # stamp is relative to the first camera exposure, as in AppleTracker.
        # The estimator's timestamps are absolute. Only differences within one
        # clock are meaningful. Never feed a projected pixel back into the fit.
        # A late motion decision can still precede the next exposure in camera
        # time. Late fits leave the predictor before its uncertainty check.
        status = fit["status"]
        valid = status in ("confirming", "confirmed", "outside_tcp")
        if status == "late":
            uncertainty = fit.get("uncertainty_m")
            valid = uncertainty is not None and 0 <= uncertainty <= MAX_UNCERTAINTY_M
        if valid and fit["ballistic"]:
            self.track_id = predictor.track_id
            self.stamp = stamp
            self.point = predictor.samples[-1][1].copy()
            self.velocity = np.asarray(fit["velocity"])
            self.drag = predictor.drag
        elif status not in ("idle", "missing_depth"):
            self.reset()

    def project(self, stamp, track_id, camera, k, shape):
        if self.stamp is None or self.track_id != track_id:
            return None
        dt = stamp - self.stamp
        if not 0 < dt <= MAX_FRAME_GAP_S:
            return None
        f, h = factors(dt, self.drag)
        point = self.point + f*self.velocity + h*GRAVITY
        x, y, z = camera[:3, :3].T @ (point - camera[:3, 3])
        if z <= 0:
            return None
        fx, fy, cx, cy = k
        u, v = fx*x/z + cx, fy*y/z + cy
        if not (0 <= u < shape[1] and 0 <= v < shape[0]):
            return None
        self.used += 1
        return np.array([u, v])
