"""Preliminary contact diagnostics for the fixed-camera block simulation."""

from math import isfinite

from rgb_flight import MAX_AGE_MS, MAX_UNCERTAINTY_M


def early_estimate(predictor, fit, stamp_s, age_ms):
    """Read the current fit after update(). Never feed this estimate into motion."""
    samples = predictor.samples
    if (fit["status"] not in ("collecting", "confirming") or len(samples) < 4
            or samples[-1][0] != stamp_s or not -2 <= age_ms <= MAX_AGE_MS):
        return None

    if fit["status"] == "confirming":
        # update() already computed this crossing and retained it for comparison.
        projection, details = predictor.previous, fit
    else:
        projection, details = predictor.project_samples()
    if projection is None or not details["inside_tcp"]:
        return None
    target, contact = projection
    uncertainty = details["uncertainty_m"]
    left = (contact-stamp_s)*1000 - age_ms
    if not isfinite(uncertainty) or uncertainty > MAX_UNCERTAINTY_M or left <= 0:
        return None
    return dict(target=target.tolist(), contact_s=contact, time_left_ms=left,
                uncertainty_m=uncertainty)
