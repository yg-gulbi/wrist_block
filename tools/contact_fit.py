"""Find the free-flight part of one track and its contact point. Observation only.

A pixel direction is far more precise than stereo depth, and depth noise grows with
range. Weight them separately, keep exposures without depth as directions, and detect
flight from gravity instead of waiting for the hand relation. Confirm on the estimated
contact uncertainty. Stamps refer to exposure, coordinates to the robot base in metres.
"""

from collections import deque
from copy import copy
from math import exp, isfinite, sqrt

import numpy as np

from rgb_flight import (GRAVITY, MAX_AGE_MS, MAX_DEPTH_GAP_S, MIN_SPAN_S,
                        FlightPredictor, factors, intersection)
from rgb_track import center, diameter


# Tuned on the 2026-12-26/27 field throws, see docs/parts/flight/flight.md.
PIXEL_SIGMA = 3.
INFLATION = 1.5       # Consecutive depth errors are correlated, not independent.
OUTLIER_SIGMA = 3.5
MAX_CONTACT_SIGMA_M = .025
MAX_GRAVITY_SIGMA = 3.
MAX_CHI = 4.
WINDOW_S = .450
MIN_VIEWS, MIN_DEPTHS = 6, 4
MIN_SPEED = .8
STABLE_COUNT, STABLE_M, STABLE_S = 2, .020, .012
CONTACT_FIELDS = ("contact_views", "contact_depths", "camera_fx", "camera_fy", "camera_cx", "camera_cy",
                  "image_w", "image_h")


def depth_sigma(z):
    return .005 + .003*z**3


class View:
    """One exposure in camera coordinates. Depth z refers to the apple centre."""

    def __init__(self, stamp, ray, focal, z, camera):
        self.stamp, self.ray, self.focal, self.z = stamp, ray, focal, z
        self.turn, self.origin = camera[:3, :3].T, camera[:3, 3]   # The wrist may move between exposures.


class Arc:
    """Weighted linear fit of position and velocity at the newest exposure."""

    def __init__(self, views, drag, *, free_gravity=False):
        rotation = np.array([v.turn for v in views])
        origin = np.array([v.origin for v in views])
        self.stamp, self.drag = views[-1].stamp, drag
        t = np.array([v.stamp-self.stamp for v in views])
        f, h = factors(t, drag)
        z = np.array([np.nan if v.z is None else v.z for v in views])
        known = np.isfinite(z)
        z = np.interp(t, t[known], z[known])   # Only scales the pixel noise where depth is missing.
        n = 7 if free_gravity else 6
        model = np.zeros((len(t), 3, n))
        model[:, :, :3] = rotation
        model[:, :, 3:6] = rotation*np.reshape(f, (-1, 1, 1))
        offset = np.zeros((len(t), 3))
        if free_gravity:
            model[:, :, 6] = rotation[:, :, 2]*np.reshape(h, (-1, 1))
        else:
            offset = np.reshape(h, (-1, 1))*GRAVITY
        offset = np.einsum("nij,nj->ni", rotation, offset-origin)
        ray = np.array([v.ray for v in views])
        focal = np.array([v.focal for v in views])
        rows, values = [], []
        for axis in (0, 1):
            w = focal[:, axis]/(PIXEL_SIGMA*z)
            rows.append(w[:, None]*(model[:, axis]-ray[:, axis, None]*model[:, 2]))
            values.append(-w*(offset[:, axis]-ray[:, axis]*offset[:, 2]))
        w = 1/depth_sigma(z)
        rows.append((w[:, None]*model[:, 2])[known])
        values.append((w*(z-offset[:, 2]))[known])
        a, b = np.concatenate(rows), np.concatenate(values)
        self.cov = np.linalg.pinv(a.T @ a)
        self.state = self.cov @ (a.T @ b)
        residual = b-a @ self.state
        self.depth_rms = float(np.sqrt(np.mean((residual[2*len(t):]/w[known])**2)))
        self.chi = float(residual @ residual)/max(1, len(b)-n)

    def at(self, dt):
        f, h = factors(dt, self.drag)
        j = np.hstack((np.eye(3), f*np.eye(3)))
        return j @ self.state[:6]+h*GRAVITY, j @ self.cov[:6, :6] @ j.T

    def contact(self, face, normal, radius):
        """Ball centre on contact, delay, 1-sigma on the plane, or None."""
        point, velocity = self.state[:3], self.state[3:6]
        dt = intersection((point-face) @ normal-radius, velocity @ normal, GRAVITY @ normal, self.drag)
        if dt is None:
            return None
        crossing, cov = self.at(dt)
        v = velocity*exp(-self.drag*dt)+factors(dt, self.drag)[0]*GRAVITY
        # An error along the normal shifts the crossing time, hence the point on the plane.
        project = np.eye(3)-np.outer(v, normal)/(v @ normal)
        spread = np.linalg.eigvalsh(project @ cov @ project.T)[-1]
        return crossing, dt, sqrt(max(0., spread))


def flight_window(views, drag):
    """Newest exposures that share one free flight, extended backwards while they agree."""
    count = MIN_VIEWS-1
    if len(views) < MIN_VIEWS or sum(v.z is not None for v in views[-count:]) < 2:
        return None
    window, dropped = views[-count:], 0
    arc = Arc(window, drag)
    for view in reversed(views[:-count]):
        if views[-1].stamp-view.stamp > WINDOW_S:
            break
        point, cov = arc.at(view.stamp-arc.stamp)
        rotation = view.turn
        x, y, z = rotation @ (point-view.origin)
        if z <= .05:
            break
        cov = rotation @ cov @ rotation.T
        j = np.array([[1/z, 0, -x/z**2], [0, 1/z, -y/z**2]])*view.focal[:, None]
        error = (np.array([x/z, y/z])-view.ray)*view.focal
        if np.any(np.abs(error) > OUTLIER_SIGMA*np.sqrt(np.diag(j @ cov @ j.T)+PIXEL_SIGMA**2)):
            break
        depth = view.z
        if depth is not None and abs(depth-z) > OUTLIER_SIGMA*sqrt(cov[2, 2]+depth_sigma(depth)**2):
            # One bad depth does not end the flight. Keep its direction.
            dropped += 1
            if dropped > 1:
                break
            view = copy(view)
            view.z = None
        window = [view, *window]
        arc = Arc(window, drag)
    return window, arc


class ContactPredictor(FlightPredictor):
    """Same result format as FlightPredictor. Never use it to authorize a motion."""

    def __init__(self, geometry, *, depth_bend=0.):
        super().__init__(geometry)
        self.depth_bend = depth_bend   # 1/m. A flying apple is measured depth_bend*z*z too far away.
        self.camera = np.asarray(geometry["T_base_color"], float)   # Set per exposure while the wrist moves.

    def _clear(self):
        super()._clear()
        self.views = deque(maxlen=40)

    def _view(self, stamp_s, result):
        """Skip boxes that are clipped at the border or not verified by a detector."""
        box = result.get("apple")
        if box is None or result["source"] not in ("YOLO", "NanoTrack"):
            return None
        (u, v), r = center(box), diameter(box)/2
        w, h = result["image_size"]
        if u-r <= 2 or v-r <= 2 or u+r >= w-3 or v+r >= h-3:
            return None
        fx, fy, cx, cy = result["k"]
        z = None
        if result.get("xyz") is not None:
            z = float((np.asarray(result["xyz"], float)-self.camera[:3, 3]) @ self.camera[:3, 2])
            if not isfinite(z) or z <= 0:
                z = None
            else:
                z -= self.depth_bend*z*z
        return View(stamp_s, np.array([(u-cx)/fx, (v-cy)/fy]), np.array([fx, fy]), z, self.camera)

    def _reject(self, status, **details):
        self.stable, self.previous = 0, None
        return self._result(status, **details)

    def project_samples(self):
        return None, {}   # No preliminary contact from an unverified window.

    def update(self, stamp_s, result, age_ms):
        tid = result["track_id"]
        if tid is None:
            self._clear()
            return self._result("idle")
        if self.track_id != tid:
            self._clear()
            self.track_id = tid
        # Too late for a decision, but still a valid measurement of the trajectory.
        stale = not isfinite(stamp_s) or not -2 <= age_ms <= MAX_AGE_MS
        view = self._view(stamp_s, result) if isfinite(stamp_s) else None
        if view is None:
            return self._result("stale" if stale else "missing_depth" if self.samples else "idle")
        if self.views and not 0 < stamp_s-self.views[-1].stamp <= MAX_DEPTH_GAP_S:
            self._clear()
            self.track_id = tid
        self.views.append(view)
        self.samples.clear()
        if stale:
            return self._reject("stale")
        recent = [v.z for v in list(self.views)[-MIN_VIEWS:] if v.z is not None]
        if len(recent) < 2 or recent[0]-recent[-1] < .05:
            return self._reject("idle")
        found = flight_window(list(self.views), self.drag)
        if found is None:
            return self._reject("collecting")
        window, arc = found
        depths = sum(v.z is not None for v in window)
        # For the display, image search and counters. These are fitted, not raw centres.
        self.samples.extend((v.stamp, arc.at(v.stamp-arc.stamp)[0]) for v in window)
        counts = dict(contact_views=len(window), contact_depths=depths)
        if len(window) < MIN_VIEWS or depths < MIN_DEPTHS or window[-1].stamp-window[0].stamp < MIN_SPAN_S-.005:
            return self._reject("collecting", **counts)
        velocity = arc.state[3:6]
        speed = float(np.linalg.norm(velocity))
        details = dict(counts, velocity=velocity.tolist(), speed_mps=speed, rms_m=arc.depth_rms)
        if -velocity @ self.normal < MIN_SPEED:
            return self._reject("slow", **details)
        if arc.chi > MAX_CHI or speed > 12:
            return self._reject("uncertain", **details)
        scale = INFLATION*max(1., sqrt(arc.chi))
        free = Arc(window, self.drag, free_gravity=True)
        az, sigma = float(free.state[6]), scale*sqrt(free.cov[6, 6])
        details["az_mps2"] = az
        if sigma > MAX_GRAVITY_SIGMA:
            return self._reject("uncertain", **details)
        if abs(az-GRAVITY[2]) > max(1.5, 2.5*sigma):
            return self._reject("non_ballistic", **details)
        crossing = arc.contact(self.face, self.normal, self.radius)
        if crossing is None:
            return self._reject("no_intercept", **details)
        point, dt, spread = crossing
        details["uncertainty_m"] = uncertainty = scale*spread
        target, contact = point-self.radius*self.normal, stamp_s+float(dt)
        details.update(estimate=target.tolist(), estimate_s=contact)   # Usable for steering, not a confirmation.
        if uncertainty > MAX_CONTACT_SIGMA_M:
            return self._reject("uncertain", **details)
        details.update(ballistic=True, inside_tcp=bool(self.table.contains(self.tcp+(target-self.face))))
        same = (self.previous is not None and np.linalg.norm(self.previous[0]-target) < STABLE_M
                and abs(self.previous[1]-contact) < STABLE_S)
        self.stable = self.stable+1 if same else 1
        self.previous = target, contact
        distance = float(np.linalg.norm(target-self.face))
        details.update(crossing_s=contact, move_m=distance,
                       required_ms=1000*(self.limits.move_time(distance)+self.limits.reserve_s))
        status = "confirming"
        if self.stable >= STABLE_COUNT:
            status = "confirmed" if details["inside_tcp"] else "outside_tcp"
            details.update(target=target.tolist(), contact_s=contact)
        return self.finish(self._result(status, **details), stamp_s, age_ms)
