"""Offline camera geometry at exposure time, in seconds and metres."""

from bisect import bisect_left
from math import isfinite, ulp
from numbers import Real

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


MAX_GAP_S = .050


def _time(value):
    if (isinstance(value, bool) or not isinstance(value, Real)
            or not isfinite(value) or value < 0):
        raise ValueError("expected a finite, nonnegative timestamp in seconds")
    return float(value)


def _pose(value):
    matrix = np.asarray(value)
    if matrix.shape != (4, 4) or matrix.dtype.kind not in "fiu":
        raise ValueError("expected a numeric 4x4 pose")
    matrix = matrix.astype(float, copy=True)
    rotation = matrix[:3, :3]
    if (not np.isfinite(matrix).all()
            or not np.allclose(matrix[3], [0., 0., 0., 1.], atol=1e-9, rtol=0)
            or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-6, rtol=0)
            or abs(np.linalg.det(rotation) - 1.) > 1e-6):
        raise ValueError("expected a finite rigid pose with a proper rotation")
    return matrix


class WristCamera:
    """A fixed camera mount and an ordered history of measured base-to-TCP poses.

    The two reference transforms specify the mount only. Supply a timestamped
    sample explicitly even when the initial pose equals the reference.
    """

    def __init__(self, geometry):
        try:
            tcp = _pose(geometry["T_base_tcp"])
            color = _pose(geometry["T_base_color"])
        except (KeyError, TypeError) as exc:
            raise ValueError("expected T_base_tcp and T_base_color") from exc
        self._tcp_color = np.linalg.solve(tcp, color)
        self._times = []
        self._poses = []

    def add(self, stamp_s, T_base_tcp):
        """Record one rigid TCP pose without keeping a reference to caller memory."""
        stamp = _time(stamp_s)
        if self._times and stamp <= self._times[-1]:
            raise ValueError("TCP timestamps must be strictly increasing")
        tcp = _pose(T_base_tcp)
        self._times.append(stamp)
        self._poses.append(tcp)

    def at(self, stamp_s):
        """Return T_base_color at an exact sample or within a short measured bracket."""
        stamp = _time(stamp_s)
        index = bisect_left(self._times, stamp)
        if index < len(self._times) and self._times[index] == stamp:
            return self._poses[index] @ self._tcp_color
        if index == 0 or index == len(self._times):
            raise ValueError("cannot extrapolate beyond recorded TCP timestamps")

        t0, t1 = self._times[index-1:index+1]
        # Subtracting two epoch timestamps can round a 50 ms gap up by one ulp.
        if t1 - t0 > MAX_GAP_S + ulp(t1):
            raise ValueError("TCP sample gap exceeds 50 ms")
        a, b = self._poses[index-1:index+1]
        fraction = (stamp - t0) / (t1 - t0)
        rotations = Rotation.from_matrix([a[:3, :3], b[:3, :3]])
        tcp = np.eye(4)
        tcp[:3, :3] = Slerp([0., 1.], rotations)(fraction).as_matrix()
        tcp[:3, 3] = (1.-fraction)*a[:3, 3] + fraction*b[:3, 3]
        # Apply the lever arm after interpolation so rotation moves the optical centre.
        return tcp @ self._tcp_color
