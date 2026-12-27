"""Fixed-camera simulation of a circular pad. No robot I/O or swing."""

from math import isfinite

import numpy as np

from block_estimate import early_estimate
from rgb_motion import MotionPreview, limited


BLOCK_FIELDS = ("preview_pad_mm", "standby_x_mm", "standby_z_mm",
                "early_x_m", "early_y_m", "early_z_m", "early_left_ms", "early_uncertainty_m",
                "usable_radius_m", "block_move_m", "block_margin_ms")


def nearest_pad_goal(position, center, normal, radius):
    """Project onto the contact plane, then clamp the in-plane distance."""
    offset = position-center
    lateral = offset - normal*((offset @ normal)/(normal @ normal))
    goal = center + limited(lateral, radius)
    # A round-off residual at the plane must not turn holding into a move.
    return position.copy() if np.linalg.norm(goal-position) < 1e-12 else goal


class BlockPreview(MotionPreview):
    """Use the same measured samples and confirmation gates as the centre preview."""

    def __init__(self, geometry, predictor, preview_pad_mm, standby_xz_mm=None):
        super().__init__(geometry)
        if not isfinite(preview_pad_mm) or preview_pad_mm <= 0:
            raise ValueError("Expected a finite positive pad radius in mm")
        self.predictor = predictor
        self.pad_mm = preview_pad_mm
        self.confirmed = False
        self.standby = None
        if standby_xz_mm is not None:
            x, z = standby_xz_mm
            self.standby = np.array([x*.001, self.tcp[1], z*.001])
            if not self.table.contains(self.standby):
                raise ValueError("Standby TCP outside recorded workspace")
        self.standby_xz_mm = None if standby_xz_mm is None else list(standby_xz_mm)

    def _held_goal(self):
        if self.standby is None:
            return super()._held_goal()
        # Retain the measured hand acquisition checks, slew limits and fixed Y.
        return np.array([self.standby[0], self.position[1], self.standby[2]])

    def _crossing(self, goal, fit, now, left):
        uncertainty = fit.get("uncertainty_m")
        if uncertainty is None or not isfinite(uncertainty) or uncertainty < 0:
            return self._stop("invalid", "flight")
        radius = self.pad_mm*.001 - uncertainty
        if radius <= 0:
            return self._stop("pad_too_small", "flight")
        if self.path is None:
            self.initial_center = goal
            endpoint = nearest_pad_goal(self.position, goal, self.normal, radius)
            if not self.table.contains(endpoint):
                return self._stop("outside_tcp", "flight")
        else:
            # Never chase an updated estimate. The original endpoint must
            # still cover the new point, including its current uncertainty.
            endpoint = self.path.goal
            if (np.linalg.norm(goal-self.initial_center) >= .012
                    or np.linalg.norm(goal-endpoint) > radius+1e-9):
                return self._stop("cancelled", "flight")
        origin = self.position if self.path is None else self.path.origin
        distance = float(np.linalg.norm(endpoint-origin))
        motion = super()._crossing(endpoint, fit, now, left)
        if motion["required_ms"] is not None:
            motion.update(usable_radius_m=radius, block_move_m=distance,
                          block_margin_ms=left-motion["required_ms"])
        return motion

    def update(self, stamp_s, result, fit, age_ms):
        if result.get("track_id") != self.track_id or result["state"] not in ("separated", "flight"):
            self.confirmed = False
        if fit.get("status") in ("confirmed", "outside_tcp"):
            self.confirmed = True
        motion = super().update(stamp_s, result, fit, age_ms)
        # Early points are annotations only. They cannot start or steer a path.
        early = None
        if not self.confirmed and motion["status"] == "released":
            early = early_estimate(self.predictor, fit, stamp_s, age_ms)
        values = (self.pad_mm, *(self.standby_xz_mm or (None, None)),
                  *(early["target"] if early else (None,)*3),
                  early["time_left_ms"] if early else None, early["uncertainty_m"] if early else None,
                  motion.get("usable_radius_m"), motion.get("block_move_m"), motion.get("block_margin_ms"))
        motion["block"] = dict(zip(BLOCK_FIELDS, values, strict=True))
        return motion
