"""OpenCV overlay for RGB observation, simulated motion and live tracking."""

from functools import lru_cache

import cv2
import numpy as np

from rgb_flight import MAX_AGE_MS


_INK = (41, 30, 14)
_TEXT = (248, 245, 240)
_PERSON = (242, 220, 85)
_PEOPLE = (_PERSON, (255, 172, 119), (198, 238, 89), (249, 240, 181))
_SEARCH = (246, 165, 192)
_CANDIDATE = (55, 189, 255)
_TRACK = (137, 245, 94)
_PREDICTION = (241, 105, 255)
_LIVE = (119, 162, 255)
_STATES = {
    "waiting_person": ("1   PERSON", "Step into view and show your hands."),
    "waiting_ball": ("2   APPLE", "Click apple near your wrist to select it."),
    "ambiguous": ("2   AMBIGUOUS", "Multiple candidates. Show one apple."),
    "acquiring": ("2   CANDIDATE", "Hold the apple still for confirmation."),
    "held": ("3   HELD", "Tracking the apple near the hand."),
    "tracking": ("3   TRACKING", "Apple visible. Release unconfirmed."),
    "separated": ("4   SEPARATED", "Wrist separation only. Flight unconfirmed."),
    "flight": ("4   FLIGHT", "Tracking the released apple."),
    "coasting": ("PREDICTED", "Occluded. Diamond shows predicted position only."),
    "track_lost": ("TRACK LOST", "Show the apple at your hand again."),
}
_SELECTION = {
    "no_red": "No red found. Click the red part of the apple.",
    "no_wrist": "No wrist nearby. Show your wrist and retry.",
    "captured": "Apple selected. Hold it still.",
}
_CONTACT = {
    "idle": "Waiting for samples",
    "collecting": "Collecting samples",
    "slow": "Motion too slow",
    "non_ballistic": "Not a ballistic path",
    "missing_depth": "Depth unavailable",
    "outside_view": "Outside observation area",
    "stale": "Expired data",
    "discontinuity": "Tracking gap",
    "no_intercept": "No plane crossing",
    "uncertain": "Estimate uncertain",
    "confirming": "Checking consistency",
    "late": "Estimate too late",
}


def _contact(state, prediction, *, tcp_only=False):
    """Show only a current, future crossing. Never reuse a previous frame's estimate."""
    if not prediction:
        return _CONTACT["idle"], _CANDIDATE
    status = prediction.get("status", "idle")
    if state == "flight" and status in ("confirmed", "outside_tcp"):
        if prediction.get("reach_status") == "expired":
            return "Expired estimate", _CANDIDATE
        remaining = prediction.get("remaining_ms")
        point = np.asarray(prediction.get("target"), dtype=float)
        if (remaining is None or not np.isfinite(remaining) or remaining <= 0 or
                point.shape != (3,) or not np.isfinite(point).all()):
            return "No current estimate", _CANDIDATE
        x, y, z = point * 1000.
        time = f"{remaining:.0f}" if remaining >= 1 else "<1"
        coords = f"X{x:+.0f}  Z{z:+.0f}" if tcp_only else f"X{x:+.0f}  Y{y:+.0f}  Z{z:+.0f}"
        detail = f"{coords} mm    {time} ms left"
        if status == "outside_tcp":
            return f"OUTSIDE TCP    {detail}", _CANDIDATE
        return detail, _TRACK
    reason = _CONTACT.get(status, "No current estimate")
    if status == "uncertain" and prediction.get("inside_tcp") is False:
        reason = "Uncertain / projected outside TCP"
    counts = f"Samples {prediction.get('samples', 0)}   Stable {prediction.get('stable', 0)}"
    return f"{reason}    {counts}", _CANDIDATE


def _reach(prediction):
    """Format one frame's simulated time budget and the measured apple speed."""
    reach = prediction.get("reach_status", "idle")
    status = prediction.get("status")
    if reach == "expired" or status == "stale":
        return "EXPIRED", "", ""
    velocity = np.asarray(prediction.get("velocity"), dtype=float)
    speed = ""
    if velocity.shape == (3,) and np.isfinite(velocity).all():
        speed = f"Apple {np.linalg.norm(velocity):.2f} m/s"
    if reach == "idle":
        return "IDLE", "", speed

    label = {"outside_tcp": "OUTSIDE TCP", "too_late": "TOO LATE",
             "within_time": "TIME OK"}.get(reach, "PENDING")
    values = [prediction.get(key) for key in ("move_m", "required_ms", "reachable_m", "time_left_ms")]
    if (any(value is None or not np.isfinite(value) for value in values)
            or min(values[:3]) < 0):
        return "PENDING", "", speed
    if status == "confirming":
        label = "PRELIM"
    elif label == "PENDING":
        return label, "", speed
    distance, required, maximum, left = values
    detail = (f"Need {distance*1000:.0f} mm, {required:.0f} ms    "
              f"Available {maximum*1000:.0f} mm, {left:.0f} ms")
    return label, detail, speed


def _xz_mm(point):
    xyz = np.asarray(point, dtype=float)
    if xyz.shape != (3,) or not np.isfinite(xyz).all():
        return ""
    return f"X{xyz[0]*1000:.0f} Z{xyz[2]*1000:.0f}"


def _centering(frame, result, live, pad):
    """Draw a fixed image-centre reticle and only a fresh hand-held error vector."""
    h, w = frame.shape[:2]
    # OpenCV shift=1 preserves the exact half-pixel centre on odd-sized frames.
    origin = (w, h)
    band = live.get("band_px")
    valid_band = band is not None and np.isfinite(band) and 0 < band <= min(w, h)/2
    error = np.asarray(live.get("error_px"), float)
    point = np.asarray(result.get("xyz"), float)
    valid = (valid_band and result["state"] == "held" and result.get("at_hand") is True
             and result.get("apple") is not None and result.get("pose_checked", True)
             and result.get("in_view") is True and point.shape == (3,) and np.isfinite(point).all()
             and live.get("status") in ("acquiring", "preparing", "centering", "centered", "angle_limit")
             and error.shape == (2,) and np.isfinite(error).all()
             and abs(error[0]) < w/2 and abs(error[1]) < h/2)
    fg = _TRACK if valid and np.linalg.norm(error) <= band else _PERSON
    for color, thickness in ((_INK, 3), (fg, 1)):
        if valid:
            end = (w + round(2*error[0]), h + round(2*error[1]))
            cv2.line(frame, origin, end, color, thickness, cv2.LINE_AA, 1)
        if valid_band:
            cv2.circle(frame, origin, round(2*band), color, thickness, cv2.LINE_AA, 1)
        for dx, dy in ((pad, 0), (0, pad)):
            cv2.line(frame, (w-dx, h-dy), (w+dx, h+dy), color, thickness, cv2.LINE_AA, 1)
    if valid:
        return f"dU {error[0]:+.0f}  dV {error[1]:+.0f} px"
    return ""


def _motion(motion, *, live=False):
    """Keep measured and simulated values separate. Suppress rejected goals."""
    phase = motion.get("phase")
    status = motion.get("status", "waiting")
    tcp_only = not live and "tcp_preview" in motion
    if live:
        active = motion.get("armed", False) and status in (
            "following", "holding", "moving", "blocking", "tracking", "finished", "aligned", "returning")
        need, left = motion.get("need_ms"), motion.get("left_ms")
    else:
        active = ((not tcp_only and phase == "held" and status in ("following", "holding")) or
                  (phase == "flight" and status in ("intercepting", "arrived")))
        need, left = motion.get("required_ms"), motion.get("time_left_ms")
    current = "" if live and status == "stale" else _xz_mm(motion.get("tcp"))
    goal = _xz_mm(motion.get("goal")) if active and current else ""
    position = f"TCP {current}" if current else "TCP unavailable"
    if goal:
        position += f"    Goal {goal}"
    if current:
        position += " mm"

    timing = ""
    if goal or status == "too_late":
        if need is not None and np.isfinite(need) and need >= 0:
            timing = f"Need {need:.0f}"
        if left is not None and np.isfinite(left):
            timing += f" of {left:.0f}" if timing else f"Left {left:.0f}"
        if timing:
            timing += " ms"
    label = f"7   {status.replace('_', ' ').upper()}" + ("" if live else " (SIM)")
    if tcp_only:
        label = f"7   TCP ONLY {status.replace('_', ' ').upper()} (SIM)"
        error = motion["tcp_preview"].get("tcp_error_m")
        if (active or status == "too_late") and error is not None and np.isfinite(error):
            position += f"    Error {1000*error:.1f} mm"
    elif not live and "block" in motion:
        mode = "STANDBY" if phase == "held" and motion["block"]["standby_x_mm"] is not None else "PAD"
        label = f"7   {mode} {status.replace('_', ' ').upper()} (SIM)"
    return label, position, timing, _PERSON if active else _CANDIDATE


@lru_cache(maxsize=4)
def _tint(shape):
    return np.full(shape, _INK, dtype=np.uint8)


def draw(bgr, result, age_ms, processing_ms):
    """Return a same-size annotated BGR copy. Only observations extend the trail."""
    frame = bgr.copy()
    h, w = frame.shape[:2]
    scale = min(w / 640, h / 400, 1.6)
    pad, row = round(10 * scale), round(22 * scale)
    aa, font = cv2.LINE_AA, cv2.FONT_HERSHEY_SIMPLEX
    state = result["state"]
    label, hint = _STATES.get(state, (state.upper(), ""))
    live = result.get("live")
    armed = live is not None and live.get("armed", False)
    center_mode = live is not None and live.get("center_mode", False)
    confirmed = state in ("held", "tracking", "flight")
    color = _TRACK if confirmed else _CANDIDATE
    if state == "coasting":
        color = _PREDICTION
    elif state == "waiting_person":
        color = _PERSON

    def text(x, y, value, fg=_TEXT, size=.43, right=False, limit=None):
        size *= scale
        thickness = 2 if size >= .8 else 1
        width = cv2.getTextSize(value, font, size, thickness)[0][0]
        if limit is not None and width > limit:
            size *= (limit - 2) / width
            thickness = 2 if size >= .8 else 1
            width = cv2.getTextSize(value, font, size, thickness)[0][0]
        if right:
            x -= width
        cv2.putText(frame, value, (x, y), font, size, fg, thickness, aa)
        return x

    wrists = result.get("wrists", [])
    if state == "waiting_ball" and not wrists:
        hint = "Show your wrist, then click the apple."
    if live is not None and state == "waiting_person":
        hint = "Stay clear of the arm. Waiting for a wrist."
    if armed and state == "waiting_ball":
        hint = "Waiting for the apple near a visible wrist."

    for i, (x1, y1, x2, y2, _) in enumerate(result["people"]):
        person = _PEOPLE[i % len(_PEOPLE)]
        cv2.rectangle(frame, (round(x1), round(y1)), (round(x2), round(y2)), person, 1, aa)
    for wrist in wrists:
        u, v = wrist[:2]
        index = wrist[4] if len(wrist) >= 5 else 0
        person = _PEOPLE[index % len(_PEOPLE)]
        point = round(u), round(v)
        cv2.circle(frame, point, pad // 2, _INK, 3, aa)
        cv2.circle(frame, point, pad // 2, person, 2, aa)
    rois = result.get("rois", [])
    if not rois and result.get("roi") is not None:
        rois = [result["roi"]]
    for roi in rois:
        left, top, right, bottom = map(round, roi)
        for x, dx in ((left, pad), (right, -pad)):
            for y, dy in ((top, pad), (bottom, -pad)):
                cv2.line(frame, (x, y), (x + dx, y), _SEARCH, 2, aa)
                cv2.line(frame, (x, y), (x, y + dy), _SEARCH, 2, aa)

    trail = np.rint(result["trail"]).astype(np.int32)
    if len(trail) > 1:
        cv2.polylines(frame, [trail], False, _TRACK, 2, aa)
    apple = result["apple"]
    if state == "coasting" and result["predicted"] is not None:
        center = tuple(map(round, result["predicted"]))
        cv2.drawMarker(frame, center, color, cv2.MARKER_DIAMOND, 2 * pad, 2, aa)
    elif apple is not None and state not in ("track_lost", "coasting"):
        x1, y1, x2, y2, score = apple
        center = round((x1 + x2) / 2), round((y1 + y2) / 2)
        cv2.circle(frame, center, round(max(x2 - x1, y2 - y1) / 2) + 4, color, 2, aa)
        if confirmed:
            cv2.drawMarker(frame, center, color, cv2.MARKER_CROSS, pad, 2, aa)
        source = result["source"]
        hint = "Manual click" if source == "click" else f"{source}  {score:.0%}"
        if result["at_hand"]:
            hint += "    Near hand"
        if state == "acquiring":
            hint += "    Hold still"
        elif state == "separated":
            hint += "    Flight unconfirmed"

    show_contact = state in ("separated", "flight") and not center_mode
    show_reach = state == "flight" and live is None
    motion = live if live is not None else result.get("motion")
    prediction = result.get("prediction") or {}
    tcp_only = motion is not None and ("tcp_preview" in motion or motion.get("tcp_only", False))
    if tcp_only and (not -2 <= age_ms <= MAX_AGE_MS or motion.get("status") == "stale"):
        prediction = dict(status="stale")
    elif tcp_only and (motion.get("status") == "expired" or prediction.get("reach_status") == "expired"):
        prediction = dict(status="late", reach_status="expired")
        motion = dict(motion, status="expired")
    if live is not None and live.get("status") == "stale":
        prediction = dict(status="stale")
    if motion is not None and prediction.get("status") == "stale":
        # Timeouts can redraw the last frame without a new observation.
        motion = dict(motion, status="stale")
    if center_mode:
        offsets = _centering(frame, result, motion, pad)
    footer = (2 + show_contact + show_reach + (motion is not None)) * row + pad
    for band in (frame[:row + pad], frame[-footer:]):
        cv2.addWeighted(band, .16, _tint(band.shape), .84, 0, dst=band)
    cv2.rectangle(frame, (0, 0), (max(2, pad // 3), row + pad), color, -1)
    text(pad, row, label, color, .53, limit=135 * scale)
    tags = []
    if result.get("pose_checked", True):
        tags.append((f"People {len(result['people'])}", _PERSON))
    if rois:
        tags.append((f"ROI {len(rois)}", _SEARCH))
    if result.get("zoom_count", 0) > 0:
        tags.append((f"Zooms {result['zoom_count']}", _SEARCH))
    if result["track_id"] is not None:
        tags.append((f"ID {result['track_id']}", _TEXT))
    if tcp_only and result.get("search_model") == "ballistic" and motion["status"] != "stale":
        tags.append(("3D search", _PREDICTION))
    if live is None:
        end = text(w - pad, row, "VIEW ONLY    Q / Esc to exit", right=True)
    else:
        end = text(w - pad, row, "LIVE ARM    SPACE stop    Q exit", _LIVE, .48, right=True)
    start = round(155 * scale)
    slot = min(95 * scale, (end - start) / max(1, len(tags)))
    for i, (value, fg) in enumerate(tags):
        text(round(start + i * slot), row, value, fg, limit=slot - pad)
    if show_contact:
        detail, fg = _contact(state, prediction, tcp_only=tcp_only)
        preview = motion.get("tcp_preview", motion.get("block", {})) if live is None and motion else {}
        left = preview.get("early_left_ms")
        if (left is not None and left > 0 and motion["status"] == "released"
                and prediction.get("status") in ("collecting", "confirming")):
            detail = (f"EARLY ONLY   X {1000*preview['early_x_m']:.0f}   Z {1000*preview['early_z_m']:.0f} mm"
                      f"   {left:.0f} ms")
            fg = _CANDIDATE
        y = h - footer + row
        end = text(w - pad, y, detail, fg, .46, right=True, limit=.60 * w)
        title = "5   TCP target at fixed Y" if tcp_only else "5   TCP plane contact estimate"
        text(pad, y, title, size=.46, limit=end - 2 * pad)
        if show_reach:
            label, detail, speed = _reach(prediction)
            if speed:
                hint += f"    {speed}"
            end = text(w - pad, y + row, detail, right=True, limit=.68 * w) if detail else w
            fg = _PERSON if label == "TIME OK" else _CANDIDATE
            text(pad, y + row, f"6   {label} (SIM) from start", fg, .46, limit=end - 2 * pad)
    if motion is not None:
        label, position, budget, fg = _motion(motion, live=live is not None)
        if center_mode:
            budget = offsets
            if budget:
                fg = _TRACK if motion["status"] == "centered" else _PERSON
        y, end = h - 2 * row - pad, w - pad
        if budget:
            end = text(end, y, budget, right=True, limit=(.32 if center_mode else .24) * w) - pad
        end = text(end, y, position, _PERSON, right=True, limit=.46 * w)
        text(pad, y, label, fg, .46, limit=end - 2 * pad)
    timing = f"Age {age_ms:.0f} ms    Processing {processing_ms:.1f} ms"
    end = text(w - pad, h - row - pad, timing, right=True, limit=.45 * w)
    selection = result.get("selection")
    if selection in _SELECTION and not show_contact and not armed:
        hint = _SELECTION[selection]
        color = _TRACK if selection == "captured" else _CANDIDATE
    text(pad, h - row - pad, hint, color, limit=end - 2 * pad)
    xyz = result["xyz"]
    if state == "coasting":
        status = "No current measurement"
    elif apple is None or state == "track_lost":
        status = "Waiting for an apple measurement"
    elif xyz is None:
        status = "RGB only    Depth unavailable"
    else:
        x, y, z = np.asarray(xyz) * 1000.
        status = f"Base (mm)    X {x:+.0f}    Y {y:+.0f}    Z {z:+.0f}"
    outside = result["in_view"] is not None and not result["in_view"] and state != "coasting"
    if live is None:
        action = "Outside observation area" if outside else "Left-click apple"
        action += "    R / right-click to reset"
    else:
        mode = "CENTER HELD" if center_mode else ("FOLLOW + BLOCK" if live.get("block") else "FOLLOW ONLY")
        if tcp_only:
            mode = "TCP BLOCK"
        if tcp_only and live.get("status") == "rechecking":
            prompt = "PAUSED / Hold still"
        elif tcp_only and armed and live.get("status") == "acquiring":
            prompt = "Hold still"
        elif tcp_only and live.get("auto_wait") and live.get("start_in_s"):
            prompt = f"START IN {live['start_in_s']:.0f} s"
        elif tcp_only and live.get("auto_wait") and live.get("away"):
            prompt = "RETURNING / Keep clear"
        elif tcp_only and live.get("auto_wait") and live.get("auto_arm_once"):
            prompt = "AUTO / Hold still" if live.get("auto_rearm") else "AUTO ONCE"
        elif tcp_only and live.get("last_stop") and not armed:
            prompt = live["last_stop"].replace("_", " ").upper() + " / R to arm"
        elif armed:
            prompt = "ARMED"
        elif live.get("auto_wait"):
            prompt = "AUTO / Hold still"
        else:
            prompt = "R to arm" if tcp_only else "R to restart"
        if "fresh_points" in live:
            prompt += f" {live['fresh_points']}/6"
        action = f"{mode}    {prompt}"
        if outside:
            action = "Outside view    " + action
    end = text(w - pad, h - pad, action, _CANDIDATE if outside else _TEXT, right=True, limit=.49 * w)
    text(pad, h - pad, status, size=.48, limit=end - 2 * pad)
    return frame
