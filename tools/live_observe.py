"""Explicitly activated physical tracking. Enter only after STEP 0 +Y checks."""

from collections import Counter, deque
from contextlib import ExitStack, contextmanager
import csv
import json
import signal
from time import monotonic, perf_counter

import cv2
import numpy as np

from center_follow import CenterFollow
from follow_driver import FollowDriver
from live_follow import LiveFollow
from rgb_flight import FlightPredictor
from rgb_input import Inputs
from rgb_observe import MEASUREMENT_FIELDS, measurement_row, percentiles
from rgb_track import AppleTracker
from rgb_view import draw


WINDOW = "Wrist RGB | LIVE ARM | SPACE stop | Q exit"
FIELDS = MEASUREMENT_FIELDS + ("live_status live_armed auto_wait block_enabled tcp_x_m tcp_y_m tcp_z_m "
                               "goal_x_m goal_y_m goal_z_m need_ms left_ms center_mode error_u_px "
                               "error_v_px band_px goal_a_deg goal_b_deg goal_c_deg angle_deg "
                               "dispatch_age_ms decision_age_ms decision_stage").split()
IDLE_FIT = dict(status="idle", samples=0, stable=0, ballistic=False, inside_tcp=None,
                target=None, remaining_ms=None, contact_s=None, rms_m=None,
                uncertainty_m=None, velocity=None, az_mps2=None)


@contextmanager
def interruptible():
    """Let the session stop its command while the ROS context is still usable."""
    def interrupt(*_):
        raise KeyboardInterrupt

    previous = {s: signal.signal(s, interrupt) for s in (signal.SIGINT, signal.SIGTERM)}
    try:
        yield
    finally:
        for sig, handler in previous.items():
            signal.signal(sig, handler)


def observe_live(models, measured, out, arm, *, block, center_mode=False):
    if center_mode and block:
        raise ValueError("Held centering cannot be combined with blocking")
    import rclpy

    data = out / "data"
    data.mkdir(parents=True)
    statuses, states = Counter(), Counter()
    dispatch_count, stale_by_stage = 0, Counter()
    ages = []
    inputs = None
    try:
        with interruptible(), ExitStack() as stack:
            service = rclpy.create_node("wrist_follow_service", enable_rosout=False,
                                        start_parameter_services=False)
            stack.callback(service.destroy_node)
            driver = FollowDriver(service)
            stack.callback(driver.close)
            node = rclpy.create_node("wrist_live_rgb", enable_rosout=False, start_parameter_services=False)
            stack.callback(node.destroy_node)
            if node.get_clock().ros_time_is_active:
                raise RuntimeError("Physical follow requires a system clock")
            inputs = Inputs(node, measured["joint_reference"], moving=True)
            tracker = AppleTracker(models, measured)
            predictor = None if center_mode else FlightPredictor(measured)

            def now():
                return node.get_clock().now().nanoseconds

            def drain():
                # Catch up on measured angles accumulated during vision/IK. Spin
                # only the sensor node, never a service call inside a callback.
                for _ in range(16):
                    if now()-inputs.joint_ns < 12_000_000:
                        break
                    rclpy.spin_once(node, timeout_sec=0.)

            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
            stack.callback(cv2.destroyWindow, WINDOW)
            cv2.resizeWindow(WINDOW, 960, 540)
            clicks = deque(maxlen=1)

            def mouse(event, x, y, flags, param):
                if event == cv2.EVENT_LBUTTONDOWN:
                    clicks.append((x, y))
                elif event == cv2.EVENT_RBUTTONDOWN:
                    clicks.append(None)

            cv2.setMouseCallback(WINDOW, mouse)
            stream = stack.enter_context((data / "decisions.csv").open("x", newline="", buffering=1))
            log = csv.writer(stream)
            log.writerow(FIELDS)
            if center_mode:
                checker_node = rclpy.create_node("wrist_center_checker", enable_rosout=False,
                                                start_parameter_services=False)
                stack.callback(checker_node.destroy_node)
                checker = FollowDriver(checker_node, read_only=True)
                stack.callback(checker.close)
                control = CenterFollow(measured, arm, driver, inputs, now, checker=checker, drain=drain)
                instructions = ("CENTER HELD | wrist steps <=1.25 deg at 5 deg/s, "
                                "15 deg maximum from +Y. No flight move.")
            else:
                control = LiveFollow(measured, arm, driver, inputs, now, block=block, drain=drain)
                instructions = ("Held steps <=4 mm at 20 mm/s. "
                                + ("One TCP block <=10 mm at 50 mm/s enabled." if block else "No flight move."))
            # Registered last: stop before closing file, window, clients or ROS.
            stack.callback(control.close)
            print("LIVE ARM | +Y rechecked. Automatic follow after six stable HELD frames. "
                  "SPACE stops, R restarts after stop, Q exits. " + instructions, flush=True)
            first = last = previous = None
            displayed, last_reset = 0., float("-inf")
            auto_wait = True
            while rclpy.ok():
                control.guard.check()
                rclpy.spin_once(node, timeout_sec=.005)
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                reset = False
                if key in (ord("r"), ord("R")):
                    pressed = monotonic()
                    reset = pressed-last_reset > .8
                    last_reset = pressed
                if key == 32 or reset or (clicks and clicks[0] is None):
                    restart = reset and not control.armed and not clicks
                    control.disarm()
                    auto_wait = restart
                    if key != 32:
                        tracker.reset()
                    clicks.clear()
                    print("LIVE ARM | waiting for stable HELD" if restart else
                          "LIVE ARM | stopped and disarmed", flush=True)
                if clicks:
                    point = clicks.pop()
                    if auto_wait and not control.armed:
                        tracker.select(*point)
                frame = inputs.take()
                if frame is None:
                    if last is not None and monotonic()-displayed >= .100:
                        live = control.disarm("stale")
                        live["auto_wait"] = auto_wait
                        last = None
                        expired = dict(result, state="track_lost", live=live, apple=None,
                                       prediction=dict(status="stale"), xyz=None, in_view=None)
                        cv2.imshow(WINDOW, draw(bgr, expired, (now()-stamp)*1e-6, ms))
                    continue
                stamp, bgr, depth, k = frame
                if first is None:
                    first = stamp
                start = perf_counter()
                tracker.base_color = control.camera(stamp)
                result = tracker.update((stamp-first)*1e-9, bgr, depth, k)
                if center_mode:
                    result.update(k=k, image_size=(bgr.shape[1], bgr.shape[0]))
                    fit = IDLE_FIT.copy()
                    age = (now()-stamp)*1e-6
                else:
                    stamp_s = stamp/1e9
                    fit = predictor.update(stamp_s, result, (now()-stamp)*1e-6)
                    age = (now()-stamp)*1e-6
                    fit = predictor.finish(fit, stamp_s, age)
                enable = (auto_wait and not control.armed and result["state"] == "held"
                          and result.get("at_hand") is True and result.get("pose_checked") is True
                          and result["track_id"] is not None and result["source"] in ("NanoTrack", "YOLO")
                          and result.get("in_view") is True and result.get("xyz") is not None)
                live = control.update(stamp, result, fit, enable=enable)
                # Before acquiring an anchor, a missed detection can be retried.
                # Once tracking begins, a stop or loss must stay latched.
                if live["armed"] and live["status"] != "acquiring":
                    auto_wait = False
                live["auto_wait"] = auto_wait
                ms = (perf_counter()-start)*1000
                result.update(live=live, prediction=fit)
                if fit["ballistic"]:
                    result["state"] = "flight"
                error = live.get("error_px")
                zyz = live.get("goal_zyz")
                dispatch_age = live.get("dispatch_age_ms")
                decision_age = live.get("decision_age_ms")
                stage = live.get("decision_stage")
                log.writerow((*measurement_row(stamp, result, ms, age, inputs.dropped),
                              live["status"], int(live["armed"]), int(auto_wait), int(block), *live["tcp"],
                              *(live.get("goal") or [None]*3), live.get("need_ms"), live.get("left_ms"),
                              int(center_mode), *(error if error is not None else [None]*2),
                              live.get("band_px"), *(zyz if zyz is not None else [None]*3),
                              live.get("angle_deg"), dispatch_age, decision_age, stage))
                if center_mode:
                    if dispatch_age is not None:
                        dispatch_count += 1
                    if live["status"] == "stale":
                        stale_by_stage[stage or "unknown"] += 1
                statuses[live["status"]] += 1
                states[result["state"]] += 1
                ages.append(age)
                if previous != live["status"]:
                    previous = live["status"]
                    timing = (f" | need {live['need_ms']:.1f} ms, left {live['left_ms']:.1f} ms"
                              if live.get("need_ms") is not None and live.get("left_ms") is not None else "")
                    if center_mode and error is not None:
                        timing = f" | dU {error[0]:+.0f} dV {error[1]:+.0f} px"
                    if stage:
                        timing += f" | stage {stage}"
                    if decision_age is not None:
                        timing += f" | decision age {decision_age:.1f} ms"
                    print(f"LIVE ARM | {previous} | ID {result['track_id']} | TCP "
                          f"{(np.array(live['tcp'])*1000).round(1)} mm | armed={live['armed']}{timing}", flush=True)
                cv2.imshow(WINDOW, draw(bgr, result, age, ms))
                last, displayed = stamp, monotonic()
    except KeyboardInterrupt:
        print("Live session interrupted.", flush=True)
    finally:
        summary = dict(frames=len(ages), states=states, live_statuses=statuses, block_enabled=block,
                       center_mode=center_mode,
                       dropped=inputs.dropped if inputs else 0, age_ms=percentiles(ages))
        if center_mode:
            summary.update(dispatch_count=dispatch_count, stale_by_stage=stale_by_stage)
        (data / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return 0
