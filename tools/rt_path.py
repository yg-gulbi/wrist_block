"""Smooth servol_rt paths. Pure calculation in metres and seconds, no ROS.

Each servol_rt message asks for the state that the path has HORIZON_S later. Doosan recommends at
least 20 ms. If the messages stop, the controller decelerates by itself.
"""

import numpy as np


PERIOD_S = .005
HORIZON_S = .040           # servol_rt target time.
DURATIONS = np.geomspace(.02, 10., 310)


def _fit(state, goal, durations, v, a):
    """Coefficients of one path per duration, and which of them stay within the limits. goal None: brake."""
    p, u, w = (np.asarray(x, float) for x in state)
    t = np.asarray(durations, float)[:, None]
    zero = np.zeros((len(t), 3))
    if goal is None:     # Velocity falls to zero, acceleration too.
        tail = -(3*u+2*w*t)/t**2/3, (2*u+w*t)/t**3/4, zero
    else:
        d = np.asarray(goal, float)-p-u*t-w*t*t/2
        du, dw = -u-w*t, -w
        tail = ((10*d-4*du*t+dw*t*t/2)/t**3, (-15*d+7*du*t-dw*t*t)/t**4, (6*d-3*du*t+dw*t*t/2)/t**5)
    c = np.stack([zero+p, zero+u, zero+w/2, *tail], axis=1)     # duration, power, axis
    x = t*np.linspace(0., 1., 41)
    powers = x[:, :, None]**np.arange(5)
    speed = np.linalg.norm(powers @ (c[:, 1:]*np.arange(1, 6)[:, None]), axis=2).max(axis=1)
    accel = np.linalg.norm(powers[:, :, :4] @ (c[:, 2:]*np.array([2, 6, 12, 20])[:, None]), axis=2).max(axis=1)
    return c, (speed <= max(v, np.linalg.norm(u))*1.001) & (accel <= max(a, np.linalg.norm(w))*1.001)


class Path:
    """Fifth-order path from a moving state to rest at goal, or to rest anywhere if goal is None."""

    def __init__(self, state, goal, v, a):
        """Shortest of DURATIONS within the limits. All are checked at once: this runs between two messages."""
        c, good = _fit(state, goal, DURATIONS, v, a)
        if not good.any():
            raise RuntimeError("No smooth path within the limits")
        k = int(np.argmax(good))
        self.c, self.duration = c[k], float(DURATIONS[k])
        self.end = self._at(self.duration)[0] if goal is None else np.array(goal, float)

    @classmethod
    def within(cls, state, goal, left, v, a):
        """Reach goal, or get as near to it as possible and be at rest after `left` seconds."""
        try:
            path = cls(state, goal, v, a)
            if path.duration <= left:
                return path
        except RuntimeError:
            pass
        path = cls(state, None, v, a)
        if left > path.duration:
            low, high, stop = 0., 1., path.end
            for _ in range(2):   # The second pass refines the first, or a far goal would leave steps of 6 mm.
                part = np.linspace(low, high, 41)
                goals = stop+part[:, None]*(np.asarray(goal, float)-stop)
                c, good = _fit(state, goals, np.full(len(goals), left), v, a)
                if not good.any():
                    break
                k = int(np.flatnonzero(good)[-1])
                path.c, path.duration, path.end = c[k], float(left), goals[k]
                low, high = part[k], part[min(k+1, 40)]
        return path

    def _at(self, t):
        n = t**np.arange(6)
        d1 = np.array([0., 1., 2*t, 3*t**2, 4*t**3, 5*t**4])
        d2 = np.array([0., 0., 2., 6*t, 12*t**2, 20*t**3])
        return n @ self.c, d1 @ self.c, d2 @ self.c

    def at(self, t):
        if t >= self.duration:
            return self.end.copy(), np.zeros(3), np.zeros(3)
        return self._at(max(t, 0.))
