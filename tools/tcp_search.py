"""Short-horizon search using the camera at the next exposure, never a detection."""

import numpy as np

from rgb_flight import (DEPTH_SIGMA_M, GRAVITY, MAX_FRAME_GAP_S, MAX_UNCERTAINTY_M,
                        factors, intersection)


def _filtered_state(samples, drag):
    """Causal position/velocity Kalman filter in base metres, shared covariance per axis.

    Rebuild from the predictor's short window so discarded points never survive
    a reset. Noise and covariance use units of depth measurement variance.
    """
    (first, a), (last, b) = samples[0], samples[1]
    if not 1e-6 < last-first <= MAX_FRAME_GAP_S:
        return None
    f, h = factors(first-last, drag)
    state = np.array([b, (a-b-h*GRAVITY)/f])
    cov = np.array([[1., -1/f], [-1/f, 2/f**2]])
    for now, point in list(samples)[2:]:
        dt = now-last
        if not 0 < dt <= MAX_FRAME_GAP_S:
            return None
        f, h = factors(dt, drag)
        transition = np.array([[1., f], [0., np.exp(-drag*dt)]])
        force = np.array([h, f])
        state = transition @ state + force[:, None]*GRAVITY
        # Allow a small unmodelled acceleration (3 m/s² RMS) per exposure.
        cov = transition @ cov @ transition.T + np.outer(force, force)*(3/DEPTH_SIGMA_M)**2
        residual = point-state[0]
        variance = 1+cov[0, 0]
        if np.linalg.norm(residual) > min(.025, 3*DEPTH_SIGMA_M*np.sqrt(variance)):
            return None
        gain = cov[:, 0]/variance
        state += gain[:, None]*residual
        cov -= np.outer(gain, cov[0])
        last = now
    return state


class BallSearch:
    def __init__(self, *, filtered=False):
        self.filtered = filtered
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
            self.point = predictor.samples[-1][1].copy()
            self.velocity = np.asarray(fit["velocity"])
        elif self.filtered and status == "collecting":
            # Bridge the first few frames only. A validated full flight fit
            # supersedes the short filter, including after depth recovery.
            self.reset()
            if predictor.track_id is None or len(predictor.samples) < 3:
                return
            state = _filtered_state(predictor.samples, predictor.drag)
            if state is None or not np.isfinite(state).all() or np.linalg.norm(state[1]) > 12:
                return
            # Ignore slow apparent releases that never approach within 1 s.
            n = predictor.normal
            if intersection((state[0]-predictor.face) @ n - predictor.radius, state[1] @ n,
                            GRAVITY @ n, predictor.drag) is None:
                return
            self.point, self.velocity = state
        elif self.filtered and (status == "missing_depth" and self.stamp is not None
                                and predictor.track_id == self.track_id and 0 < stamp-self.stamp <= MAX_FRAME_GAP_S):
            return
        elif not self.filtered and status in ("idle", "missing_depth"):
            return
        else:
            self.reset()
            return
        self.track_id = predictor.track_id
        self.stamp = stamp
        self.drag = predictor.drag

    def project(self, stamp, track_id, camera, k, shape):
        if self.stamp is None:
            return None
        dt = stamp - self.stamp
        if self.track_id != track_id or not 0 < dt <= MAX_FRAME_GAP_S:
            if self.filtered:
                self.reset()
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
