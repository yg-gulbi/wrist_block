"""Observe a stationary wrist camera and log measurements without saving images."""

from collections import Counter, deque
import csv
import json
from time import monotonic, perf_counter

import cv2
import numpy as np

from block_preview import BLOCK_FIELDS, BlockPreview
from contact_fit import CONTACT_FIELDS, ContactPredictor
from rgb_async import AsyncAppleTracker
from rgb_input import Inputs
from rgb_flight import PreviewPredictor, ReplayPredictor, MAX_AGE_MS, TIMING_FIELDS
from rgb_motion import MOTION_FIELDS, MotionPreview, motion_values
from rgb_track import AppleTracker, center, diameter
from rgb_view import draw
from tcp_preview import TCP_FIELDS, TCPPreview, tcp_geometry
from tcp_search import BallSearch


WINDOW = "Wrist RGB | Apple tracking"
MEASUREMENT_FIELDS = ("stamp_s count state x_m y_m z_m processing_ms person_count person_x person_y "
          "person_w person_h at_hand ball_u ball_v ball_radius_px roi_x roi_y roi_w roi_h "
          "track_id source score wrist_count in_view age_ms dropped raw_apple_count "
          "red_apple_count predicted_u predicted_v pose_checked roi_count zoom_count "
          "detector selection prediction_status samples stable ballistic inside_tcp "
          "target_x_m target_y_m target_z_m remaining_ms contact_s rms_m uncertainty_m "
          "vx_mps vy_mps vz_mps az_mps2").split()
FIELDS = MEASUREMENT_FIELDS + list(TIMING_FIELDS + MOTION_FIELDS) + ["release_cue_used"]
ASYNC_FIELDS = ("hand_age_ms", "replayed")
MAX_CANDIDATE_M = 3.  # Beyond the 2.4 m observation area, before the background.
SELECTION = {"captured": "Apple selected. Hold it still for confirmation.",
             "no_red": "No red apple at that point. Click its red centre.",
             "no_wrist": "Keep the apple by a visible wrist and click again."}


def xywh(box):
    if box is None:
        return (None,) * 4
    x, y, right, bottom = box[:4]
    return x, y, right - x, bottom - y


def measurement_row(stamp_ns, result, processing, age, dropped):
    state, people = result["state"], result["people"]
    apple = None if state in ("track_lost", "coasting") else result["apple"]
    xyz = result["xyz"] if apple is not None else None
    predicted = result["predicted"]
    in_view = int(result["in_view"]) if xyz is not None else None
    ball = (*center(apple), diameter(apple) / 2) if apple is not None else (None,) * 3
    sec, ns = divmod(stamp_ns, 1_000_000_000)
    fit = result["prediction"]
    return (f"{sec}.{ns:09d}", int(apple is not None), state, *(xyz if xyz is not None else (None,) * 3),
            round(processing, 3), len(people), *xywh(people[0] if len(people) == 1 else None),
            int(result["at_hand"]) if apple is not None else None, *ball, *xywh(result["roi"]),
            result["track_id"], result["source"] if apple is not None else None,
            apple[4] if apple is not None else None, len(result["wrists"]), in_view,
            round(age, 3), dropped, result.get("raw_apple_count"), result.get("red_apple_count"),
            *(predicted if predicted is not None else (None, None)), int(result.get("pose_checked", True)),
            len(result.get("rois", [])), result.get("zoom_count", 0),
            result.get("detector"), result.get("selection"), fit["status"], fit["samples"],
            fit["stable"], int(fit["ballistic"]),
            int(fit["inside_tcp"]) if fit["inside_tcp"] is not None else None,
            *(fit["target"] or [None]*3), fit["remaining_ms"], fit["contact_s"],
            fit["rms_m"], fit["uncertainty_m"], *(fit["velocity"] or [None]*3), fit["az_mps2"])


def decision(stamp_ns, result, processing, age, dropped):
    return (*measurement_row(stamp_ns, result, processing, age, dropped),
            *(result["prediction"][key] for key in TIMING_FIELDS),
            *motion_values(result["motion"]).values(),
            int(result["prediction"].get("release_cue_used", False)),
            *result["motion"].get("block", {}).values(),
            *result["motion"].get("tcp_preview", {}).values(),
            *((result.get("search_model"),) if "tcp_preview" in result["motion"] else ()))


def report_motion(motion, elapsed, track_id):
    step = {"held": "7-1", "flight": "7-2", "idle": "7"}[motion["phase"]]
    tcp = np.round(1000*np.asarray(motion["tcp"]), 1)
    timing = ""
    if motion["required_ms"] is not None:
        timing = f" | need {motion['required_ms']:.1f} ms, left {motion['time_left_ms']:.1f} ms"
    if motion.get("block_move_m") is not None:
        timing += f" | pad move {1000*motion['block_move_m']:.1f} mm, margin {motion['block_margin_ms']:+.1f} ms"
    print(f"STEP {step} | SIM {motion['status']} | {elapsed:.3f}s ID {track_id} "
          f"| virtual TCP {tcp} mm{timing}", flush=True)


def report_timing(fit, elapsed, track_id):
    label = {"pending": "PRELIM", "within_time": "TIME OK", "too_late": "TOO LATE",
             "outside_tcp": "OUTSIDE TCP", "expired": "EXPIRED"}.get(fit["reach_status"])
    if not label:
        return
    detail = ""
    if fit["required_ms"] is not None:
        detail = (f" | apple {fit['speed_mps']:.2f} m/s | need {1000*fit['move_m']:.1f} mm"
                  f" in {fit['required_ms']:.1f} ms incl. reserve | available "
                  f"{1000*fit['reachable_m']:.1f} mm in {fit['time_left_ms']:.1f} ms")
    print(f"STEP 6 | {label} (SIM) from start | {elapsed:.3f}s ID {track_id}{detail} | VIEW ONLY", flush=True)


def percentiles(values):
    if not values:
        return {"p50": None, "p95": None}
    p50, p95 = np.percentile(values, (50, 95))
    return {"p50": round(float(p50), 3), "p95": round(float(p95), 3)}


def observe(models, measured, out, headless=False, seconds=None, *,
            preview_pad_mm=None, standby_xz_mm=None, preview_tcp=False, async_pose=False, contact_fit=False):
    """Run with an initialized rclpy context. Its owner handles shutdown."""
    pad = preview_pad_mm is not None
    if preview_tcp and (pad or standby_xz_mm is not None):
        raise ValueError("--preview-tcp cannot be combined with --preview-pad-mm or --standby-xz-mm")
    if not pad and standby_xz_mm is not None:
        raise ValueError("--standby-xz-mm requires --preview-pad-mm")
    import rclpy
    from rclpy.executors import ExternalShutdownException

    data = out / "data"
    data.mkdir(parents=True)
    search = BallSearch() if preview_tcp else None
    tracker = (AsyncAppleTracker if async_pose else AppleTracker)(models, measured, search=search)
    if contact_fit:
        tracker.max_range_m = MAX_CANDIDATE_M
    predictor = (ContactPredictor if contact_fit else ReplayPredictor if async_pose else PreviewPredictor)(
        tcp_geometry(measured) if preview_tcp else measured)
    if preview_tcp:
        preview, extra = TCPPreview(measured, predictor), (*TCP_FIELDS, "search_model")
    elif pad:
        preview, extra = BlockPreview(measured, predictor, preview_pad_mm, standby_xz_mm), BLOCK_FIELDS
    else:
        preview, extra = MotionPreview(measured), ()
    early_frames = tcp_refinements = 0
    statuses, reach_statuses, sim_statuses = Counter(), Counter(), Counter()
    release_cues = 0
    last_prediction = last_motion = None
    states, processing, ages = Counter(), [], []
    first = previous = inputs = None
    elapsed = 0.
    window_open = False
    display_until = None
    requests = deque(maxlen=1)
    feedback, feedback_until = None, 0.

    def mouse(event, x, y, flags, param):
        # Only pass the latest request to the tracker, on the observation thread.
        if event == cv2.EVENT_LBUTTONDOWN:
            requests.append((x, y))
        elif event == cv2.EVENT_RBUTTONDOWN:
            requests.append(None)

    def show(image, view, age, processing):
        cv2.imshow(WINDOW, draw(image, view, age, processing))
        key = cv2.waitKey(1) & 255
        if key in (ord("r"), ord("R")):
            requests.append(None)
        return key not in (27, ord("q"), ord("Q"))

    node = rclpy.create_node("wrist_rgb_observe", enable_rosout=False, start_parameter_services=False)
    try:
        print("STEP 1-3 | +Y ready. Show one red apple near your wrist and wait for HELD.", flush=True)
        print("STEP 4-5 | SEPARATED -> FLIGHT -> virtual contact XYZ and time left, "
              "or reason withheld. VIEW ONLY. Ctrl+C to stop.", flush=True)
        limits = predictor.limits
        print(f"STEP 6 | Simulation only, TCP {limits.max_speed_mps:g} m/s, "
              f"{limits.max_accel_mps2:g} m/s^2, {1000*limits.reserve_s:g} ms reserve. "
              "No strike or motion commands.", flush=True)
        if preview_tcp:
            print("STEP 7 | TCP ONLY (SIM) | Fixed Y and wrist. Hold during HELD and early estimates. "
                  "Update virtual X/Z on confirmed flight only. No physical motion.", flush=True)
        else:
            print(f"STEP 7 | SIM ONLY | 7-1 held X/Z up to {1000*preview.speed:g} mm/s, Y fixed. "
                  "7-2 move the virtual TCP to a confirmed contact if time permits. "
                  "The physical arm must stay stationary.", flush=True)
        if pad:
            held = f"standby X/Z {standby_xz_mm} mm" if standby_xz_mm else "follow hand"
            print(f"SIM BLOCK | pad radius {preview_pad_mm:g} mm | HELD {held} | "
                  "early estimates for display only", flush=True)
        if not headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            window_open = True
            cv2.resizeWindow(WINDOW, 960, 540)
            cv2.setMouseCallback(WINDOW, mouse)
            print("Hold still and left-click the apple centre if missed. "
                  "Right-click or R to reset. Q or Esc to exit.", flush=True)
        inputs = Inputs(node, measured["joint_reference"])
        with (data / "decisions.csv").open("x", newline="", buffering=1) as file:
            log = csv.writer(file)
            log.writerow([*FIELDS, *extra, *(ASYNC_FIELDS if async_pose else ()),
                          *(CONTACT_FIELDS if contact_fit else ())])
            while rclpy.ok():
                rclpy.spin_once(node, timeout_sec=.02)
                frame = inputs.take()
                if frame is None:
                    # Expire the last displayed crossing even if the next RGB-D pair never arrives.
                    # This is a redraw, not an exposure or an extra sample in the log.
                    if display_until is not None:
                        age_now = (node.get_clock().now().nanoseconds - stamp) * 1e-6
                        if age_now >= display_until:
                            display_until = None
                            expired = dict(result, state="track_lost", prediction=dict(status="stale"),
                                           motion=dict(result["motion"], status="stale", goal=None,
                                                       required_ms=None, time_left_ms=None),
                                           apple=None, xyz=None, in_view=None, at_hand=False)
                            if preview_tcp:
                                expired["motion"]["tcp_preview"] = {}
                            if not show(bgr, expired, age_now, ms):
                                break
                    continue
                stamp, bgr, depth, k = frame
                if first is None:
                    first = stamp
                seconds_since_first = (stamp - first) * 1e-9
                if requests:
                    point = requests.pop()
                    if point is None:
                        tracker.reset()
                        feedback = None
                        print("Tracking reset.", flush=True)
                    else:
                        tracker.select(*point)
                start = perf_counter()
                result = tracker.update(seconds_since_first, bgr, depth, k)
                # Time is in the ROS exposure clock. Never fit display or arrival timestamps.
                stamp_s = stamp / 1_000_000_000
                if contact_fit:
                    result = dict(result, k=k, image_size=(bgr.shape[1], bgr.shape[0]))
                age = (node.get_clock().now().nanoseconds - stamp) * 1e-6
                fit = predictor.update(stamp_s, result, age)
                age = round((node.get_clock().now().nanoseconds - stamp) * 1e-6, 3)
                fit = predictor.finish(fit, stamp_s, age)
                if contact_fit and fit["ballistic"]:
                    # Free fall itself is evidence of the release. The wrist may arrive later.
                    result.update(state="separated", at_hand=False)
                if search is not None:
                    search.update(predictor, fit, seconds_since_first)
                release_cues += fit.get("release_cue_used", False)
                motion = preview.update(stamp_s, result, fit, age)
                diagnostics = motion.get("tcp_preview" if preview_tcp else "block", {})
                early_left = diagnostics.get("early_left_ms")
                tcp_refinements += diagnostics.get("tcp_refined", 0)
                if early_left is not None:
                    early_frames += 1
                sim_statuses[motion["status"]] += 1
                status = fit["status"]
                statuses[status] += 1
                reach_statuses[fit["reach_status"]] += 1
                result = dict(result, prediction=fit, motion=motion)
                if fit["ballistic"]:
                    result["state"] = "flight"
                ms = (perf_counter() - start) * 1000
                log.writerow((*decision(stamp, result, ms, age, inputs.dropped),
                              *((result.get("hand_age_ms"), fit.get("replayed", 0)) if async_pose else ()),
                              *((fit.get("contact_views"), fit.get("contact_depths"), *k,
                                 *result["image_size"]) if contact_fit else ())))
                elapsed = seconds_since_first
                processing.append(ms)
                ages.append(age)
                state = result["state"]
                states[state] += 1
                was_flying = previous == "flight"
                if state != previous:
                    print(f"{elapsed:.2f}s {state} {result['source']}", flush=True)
                    previous = state
                current = (status, fit["inside_tcp"], fit["ballistic"], fit["reach_status"])
                if current != last_prediction and (fit["ballistic"] or was_flying):
                    detail = ""
                    if fit["target"] is not None:
                        point = np.round(np.array(fit["target"])*1000, 1)
                        detail = f" | virtual plane XYZ {point} mm | {fit['remaining_ms']:.0f} ms left"
                    elif fit["inside_tcp"] is False:
                        detail = " | projected outside TCP"
                    if fit["uncertainty_m"] is not None:
                        detail += f" | uncertainty {fit['uncertainty_m']*1000:.1f} mm"
                    print(f"STEP 5 | {status}{detail} | VIEW ONLY", flush=True)
                    report_timing(fit, elapsed, result["track_id"])
                last_prediction = current
                sim_key = (motion["status"], result["track_id"])
                active = ("following", "holding", "intercepting", "arrived")
                if sim_key != last_motion and (motion["status"] in (*active, "too_late", "cancelled", "pad_too_small")
                                               or (last_motion and last_motion[0] in active)):
                    report_motion(motion, elapsed, result["track_id"])
                last_motion = sim_key
                selection = result.get("selection")
                if selection:
                    print(f"{elapsed:.2f}s {selection} {SELECTION.get(selection, '')}", flush=True)
                if not headless:
                    now = monotonic()
                    if selection in SELECTION:
                        feedback, feedback_until = selection, now + 1.
                    view = result
                    if feedback and now < feedback_until:
                        view = dict(result, selection=feedback)
                    display_until = MAX_AGE_MS if motion["goal"] is not None else None
                    if fit["required_ms"] is not None:
                        display_until = min(MAX_AGE_MS, age+fit["time_left_ms"])
                    elif early_left is not None:
                        display_until = min(MAX_AGE_MS, age+early_left)
                    if not show(bgr, view, age, ms):
                        break
                if seconds is not None and elapsed >= seconds:
                    break
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if async_pose:
            tracker.close()
        node.destroy_node()
        frames = len(ages)
        summary = dict(frames=frames, states=states, prediction_statuses=statuses,
                       reach_statuses=reach_statuses, sim_statuses=sim_statuses, release_cues=release_cues,
                       dropped=inputs.dropped if inputs else 0,
                       fps=round((frames - 1) / elapsed, 2) if elapsed else None,
                       processing_ms=percentiles(processing), age_ms=percentiles(ages))
        if pad:
            summary.update(preview_pad_mm=preview_pad_mm, standby_xz_mm=standby_xz_mm, early_frames=early_frames)
        if preview_tcp:
            summary.update(preview_tcp=True, early_frames=early_frames, tcp_refinements=tcp_refinements,
                           ballistic_search_frames=search.used)
        if async_pose:
            summary.update(async_pose=True, pose_ms=percentiles(tracker.pose_ms))
        if contact_fit:
            summary.update(contact_fit=True)
        (data / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("RGB summary", json.dumps(summary), flush=True)
        if window_open:
            cv2.destroyWindow(WINDOW)
    return 0
