"""Plan a rest-to-rest TCP segment in the available flight time, without robot I/O."""

from dataclasses import dataclass
from math import isfinite, sqrt


@dataclass(frozen=True)
class BlockProfile:
    duration_s: float
    speed_mm_s: float
    accel_mm_s2: float


def block_profile(distance_m, remaining_s, limits, *, feedback_s=1/30):
    """Return linear MoveLine parameters or None if the deadline cannot be met.

    For the project's quintic reference path, peak speed and acceleration
    are 1.875 d/T and (10/sqrt(3)) d/T². Split spare time equally between
    gentler motion and extra margin for dispatch and observed settling.
    The controller's actual interpolation and arrival require feedback.
    """
    if not (isfinite(distance_m) and isfinite(remaining_s)
            and 0. < distance_m <= limits.max_travel_m + 1e-9 and 0. < remaining_s <= 1.
            and 0. < feedback_s <= .100):
        return None
    fastest = limits.move_time(distance_m)
    # Reserve an additional measured frame interval for observing rest.
    available = remaining_s - limits.reserve_s - feedback_s
    if available < fastest:
        return None
    duration = .5 * (fastest + available)
    speed = 1.875 * distance_m / duration
    accel = 10 / sqrt(3) * distance_m / duration**2
    # At the exact boundary, rounding can exceed a limit by an ulp.
    return BlockProfile(duration, 1000 * min(speed, limits.max_speed_mps),
                        1000 * min(accel, limits.max_accel_mps2))
