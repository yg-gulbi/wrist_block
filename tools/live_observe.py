"""Explicitly activated physical tracking. Enter only after STEP 0 +Y checks."""

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
import csv
import json
import signal
from time import monotonic, perf_counter, sleep

import cv2
import numpy as np

from center_follow import CenterFollow
from contact_fit import ContactPredictor
import contact_track as contact_mode
from contact_track import ContactTrack, joint_limits, rehearse, throwing_view
from follow_driver import FollowDriver
from live_follow import BLOCK, LiveFollow
from rt_stream import RtFollow
from rgb_async import AsyncAppleTracker
from rgb_flight import FlightPredictor, MAX_AGE_MS, ReplayPredictor
from rgb_input import Inputs
from rgb_observe import MAX_CANDIDATE_M, MEASUREMENT_FIELDS, measurement_row, percentiles
from rgb_track import AppleTracker
from rgb_view import draw
from tcp_display import LatestOverlay
from tcp_input import LatestInputs, StreamPause
from tcp_search import BallSearch


WINDOW = "Wrist RGB | LIVE ARM | SPACE stop | Q exit"
FIELDS = MEASUREMENT_FIELDS + ("live_status live_armed auto_wait block_enabled tcp_x_m tcp_y_m tcp_z_m "
                               "goal_x_m goal_y_m goal_z_m need_ms left_ms center_mode error_u_px "
                               "error_v_px band_px goal_a_deg goal_b_deg goal_c_deg angle_deg "
                               "dispatch_age_ms decision_age_ms decision_stage "
                               "late_retry camera_ms vision_ms control_ms "
                               "rate_x_dps rate_y_dps rate_z_dps").split()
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


def rehearse_live(measured, out, arm, limits):
    """Contact moves without an apple. Same driver, limits and stop guard as with one."""
    import rclpy

    data = out / "data"
    data.mkdir(parents=True)
    with interruptible(), ExitStack() as stack:
        service = rclpy.create_node("wrist_follow_service", enable_rosout=False, start_parameter_services=False)
        stack.callback(service.destroy_node)
        driver = RtFollow(service, data/"rt_commands.csv")
        stack.callback(driver.close)
        node = rclpy.create_node("wrist_live_rgb", enable_rosout=False, start_parameter_services=False)
        stack.callback(node.destroy_node)
        inputs = stack.enter_context(LatestInputs(node, measured["joint_reference"], **joint_limits(limits[0])))
        deadline = monotonic()+2.
        while inputs.joint_ns == 0:
            if monotonic() > deadline:
                raise RuntimeError("No joint states")
            sleep(.02)
        control = ContactTrack(measured, arm, driver, inputs, lambda: node.get_clock().now().nanoseconds,
                               speed_mm_s=limits[0], accel_mm_s2=limits[1], delay_ms=limits[2])
        stack.callback(control.close)
        rehearse(control, data)
    return 0


def observe_live(models, measured, out, arm, *, block, center_mode=False, smooth_speed=None, tcp_only=False,
                 auto_arm_once=False, async_pose=False, track_contact=None):
    if track_contact is not None and not async_pose:
        raise ValueError("Contact tracking requires the automatic throw with asynchronous pose")
    if async_pose and not auto_arm_once:
        raise ValueError("Asynchronous pose requires the automatic single throw mode")
    if auto_arm_once and not tcp_only:
        raise ValueError("Automatic single throw requires TCP-only mode")
    if tcp_only and (not block or center_mode):
        raise ValueError("TCP-only mode requires blocking without centering")
    if center_mode and block:
        raise ValueError("Held centering cannot be combined with blocking")
    if smooth_speed is not None and not center_mode:
        raise ValueError("Smooth motion requires held centering")
    import rclpy

    data = out / "data"
    data.mkdir(parents=True)
    statuses, states = Counter(), Counter()
    dispatch_count, stale_by_stage, retry_by_stage = 0, Counter(), Counter()
    ages = []
    timings = dict(camera=[], vision=[], control=[])
    inputs = control = search = overlay = tracker = None
    latency = dict(pair=[], queue=[], decision=[])
    recovered = initial_recoveries = 0
    first_ready = False
    search_batches = reused_fk = 0
    last_contact = last_dispatch = None
    pose_pool = None
    stream_gaps = []
    wait_for_pair = False
    outcome = "closed"
    attempts = ready_count = 0
    last_stop = None
    try:
        with interruptible(), ExitStack() as stack:
            service = rclpy.create_node("wrist_follow_service", enable_rosout=False,
                                        start_parameter_services=False)
            stack.callback(service.destroy_node)
            driver = RtFollow(service, data/"rt_commands.csv") if track_contact is not None else FollowDriver(service)
            stack.callback(driver.close)
            node = rclpy.create_node("wrist_live_rgb", enable_rosout=False, start_parameter_services=False)
            stack.callback(node.destroy_node)
            if node.get_clock().ros_time_is_active:
                raise RuntimeError("Physical follow requires a system clock")
            limits = {}
            if smooth_speed is not None:
                from smooth_follow import (JOINT_SPEED_STOP, JOINT_STOP, MAX_ANGLE_DEG, SmoothCenter,
                                           speedl_publisher)
                limits = dict(max_excursion=JOINT_STOP, max_rate=JOINT_SPEED_STOP)
            if track_contact is not None:
                limits = joint_limits(track_contact[0])
                measured = throwing_view(measured)
            if auto_arm_once:
                inputs = stack.enter_context(LatestInputs(node, measured["joint_reference"], **limits))
                if not async_pose:
                    pose_pool = stack.enter_context(ThreadPoolExecutor(max_workers=1, thread_name_prefix="tcp-pose"))
                overlay = LatestOverlay(draw)
                stack.callback(overlay.close)
            else:
                inputs = Inputs(node, measured["joint_reference"], moving=True, **limits)
            search = BallSearch(filtered=auto_arm_once) if tcp_only else None
            if async_pose:
                tracker = AsyncAppleTracker(models, measured, search=search)
                stack.callback(tracker.close)
                if track_contact is not None:
                    tracker.max_range_m = MAX_CANDIDATE_M
            elif tcp_only:
                tracker = AppleTracker(models, measured, search=search, batch_search=auto_arm_once)
            else:
                tracker = AppleTracker(models, measured)
            predictor = None if center_mode or tcp_only else FlightPredictor(measured)

            def now():
                return node.get_clock().now().nanoseconds

            def drain():
                if auto_arm_once:
                    return  # the private executor continuously receives joints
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
            tcp_columns = ["live_tcp_only", "search_model", "dispatch_count"] if tcp_only else []
            if auto_arm_once:
                tcp_columns.extend(("pair_age_ms", "queue_ms", "overwritten", "search_batches",
                                    "same_frame_fk", "block_speed_mm_s", "block_accel_mm_s2", "block_plan_ms",
                                    "block_feedback_ms"))
            if async_pose:
                tcp_columns.extend(("hand_age_ms", "replayed"))
            if track_contact is not None:
                tcp_columns.extend(("estimate_x_m", "estimate_z_m", "estimate_left_ms"))
            log.writerow(FIELDS + tcp_columns)
            if smooth_speed is not None:
                control = SmoothCenter(measured, arm, driver, inputs, now, speed=smooth_speed,
                                       publish=speedl_publisher(node), drain=drain)
                instructions = (f"SMOOTH CENTER HELD | continuous rotation up to {smooth_speed:g} deg/s, "
                                f"{MAX_ANGLE_DEG:g} deg maximum from +Y. No flight move. After losing the apple the arm "
                                "RESUMES BY ITSELF on six stable HELD frames. SPACE keeps it stopped until R.")
            elif center_mode:
                checker_node = rclpy.create_node("wrist_center_checker", enable_rosout=False,
                                                start_parameter_services=False)
                stack.callback(checker_node.destroy_node)
                checker = FollowDriver(checker_node, read_only=True)
                stack.callback(checker.close)
                control = CenterFollow(measured, arm, driver, inputs, now, checker=checker, drain=drain)
                instructions = ("CENTER HELD | wrist steps <=1.25 deg at 5 deg/s, "
                                "15 deg maximum from +Y. No flight move.")
            elif track_contact is not None:
                speed, accel, delay = track_contact
                control = ContactTrack(measured, arm, driver, inputs, now, drain=drain,
                                       speed_mm_s=speed, accel_mm_s2=accel, delay_ms=delay)
                instructions = ("TRACK CONTACT | Fixed Y and wrist. After release the arm moves to the estimated "
                                f"contact, up to {speed:.0f} mm/s, {accel:.0f} mm/s^2, 100 mm. Stops before contact.")
            elif tcp_only:
                control = LiveFollow(measured, arm, driver, inputs, now, block=True, tcp_only=True,
                                     throw_transition=auto_arm_once, drain=drain)
                instructions = ("TCP ONLY | Fixed Y and wrist. No held move. "
                                "One block <=10 mm, up to 50 mm/s, 250 mm/s^2, 100 ms reserve.")
            else:
                control = LiveFollow(measured, arm, driver, inputs, now, block=block, drain=drain)
                instructions = ("Held steps <=4 mm at 20 mm/s. "
                                + ("One TCP block <=10 mm at 50 mm/s enabled." if block else "No flight move."))
            # Registered last: stop before closing file, window, clients or ROS.
            stack.callback(control.close)
            if tcp_only:
                plane = dict(measured, face=control.face, normal=control.normal)
                predictor = (ContactPredictor(plane, depth_bend=contact_mode.DEPTH_BEND) if track_contact is not None else
                             (ReplayPredictor if async_pose else FlightPredictor)(plane))
            activation = ("DISARMED. R prepares one throw after six stable HELD frames. " if tcp_only
                          else "Automatic follow after six stable HELD frames. ")
            if auto_arm_once:
                activation = ("AUTO ONCE. Six stable HELD frames prepare one throw without R. "
                              "RECHECKING waits for six fresh frames of the same held object. "
                              "Speed and acceleration adapt to the contact deadline within limits. ")
                if track_contact is not None:
                    activation = ("AUTO. Six stable HELD frames prepare a throw, again after every loss and every block. "
                                  f"After a block the arm goes back by itself at {contact_mode.BACK_MM_S:.0f} mm/s. ")
            print("LIVE ARM | +Y rechecked. " + activation +
                  "SPACE stops, R restarts after stop, Q exits. " + instructions, flush=True)
            first = last = previous = None
            displayed, last_reset = 0., float("-inf")
            auto_wait = not tcp_only or auto_arm_once
            ready_at = monotonic()+contact_mode.START_WAIT_S if track_contact is not None else 0.
            if track_contact is not None:
                right, up, left, down = (1000*control.reach[::contact_mode.DIRECTIONS//4]).round().astype(int)
                print(f"LIVE ARM | reach from the waiting TCP: +X {right}, +Z {up}, -X {left}, -Z {down} mm", flush=True)
            if ready_at:
                print(f"LIVE ARM | {contact_mode.START_WAIT_S:.0f} s to walk to your place. Then hold the apple still.", flush=True)
            while rclpy.ok():
                control.guard.check()
                if overlay is None:
                    rclpy.spin_once(node, timeout_sec=.005)
                else:
                    rendered = overlay.poll()
                    if rendered is not None:
                        cv2.imshow(WINDOW, rendered)
                key = cv2.waitKey(1) & 255
                if key in (27, ord("q"), ord("Q")) or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                    break
                reset = False
                if key in (ord("r"), ord("R")):
                    pressed = monotonic()
                    reset = pressed-last_reset > .8
                    last_reset = pressed
                if key == 32 or reset or (clicks and clicks[0] is None):
                    restart = reset and not control.armed and not clicks and not wait_for_pair
                    ready_at = 0.
                    control.disarm()
                    if overlay is not None:
                        overlay.invalidate()
                    auto_wait = restart
                    last_stop = None if restart else "stopped"
                    if key != 32:
                        tracker.reset()
                    clicks.clear()
                    print("LIVE ARM | waiting for stable HELD" if restart else
                          "LIVE ARM | stopped and disarmed", flush=True)
                if clicks:
                    point = clicks.pop()
                    if auto_wait and not control.armed:
                        tracker.select(*point)
                try:
                    frame = inputs.take()
                except StreamPause as exc:
                    control.disarm("stale")
                    tracker.reset()
                    clicks.clear()
                    auto_wait = False
                    wait_for_pair = True
                    last_stop = "rgbd_gap"
                    stream_gaps.append(dict(at_ns=now(), reason=str(exc), resumed_ns=None))
                    overlay.invalidate()
                    print(f"LIVE ARM | {exc} | disarmed, waiting up to 4 s", flush=True)
                    continue
                if frame is None:
                    if last is not None and monotonic()-displayed >= .100:
                        live = control.late()
                        live["auto_wait"] = auto_wait
                        if tcp_only:
                            if not auto_wait and last_stop is None:
                                last_stop = "stale"
                            live.update(tcp_only=True, auto_arm_once=auto_arm_once, last_stop=last_stop)
                        # A held retry has its own time limit. Keep checking it
                        # while the camera stays silent.
                        displayed = monotonic()
                        if not live["armed"]:
                            last = None
                        expired = dict(result, state="track_lost", live=live, apple=None,
                                       prediction=dict(status="stale"), xyz=None, in_view=None)
                        if overlay is not None:
                            overlay.invalidate()
                        cv2.imshow(WINDOW, draw(bgr, expired, (now()-stamp)*1e-6, ms))
                    continue
                stamp, bgr, depth, k = frame
                if wait_for_pair:
                    stream_gaps[-1]["resumed_ns"] = now()
                    wait_for_pair = False
                    print("LIVE ARM | RGB-D resumed. DISARMED. R for a new attempt.", flush=True)
                if first is None:
                    first = stamp
                start = perf_counter()
                # Run pose on this exposure while FK is in flight. Consume
                # it before the next frame. No queued or borrowed detections.
                pose_task = (pose_pool.submit(models.pose, bgr)
                             if pose_pool is not None and not tracker.detached else None)
                tracker.base_color = control.camera(stamp)
                camera_done = perf_counter()
                if pose_task is None:
                    result = tracker.update((stamp-first)*1e-9, bgr, depth, k)
                else:
                    result = tracker.update((stamp-first)*1e-9, bgr, depth, k, pose=pose_task.result())
                vision_done = perf_counter()
                if center_mode:
                    result.update(k=k, image_size=(bgr.shape[1], bgr.shape[0]))
                    fit = IDLE_FIT.copy()
                    age = (now()-stamp)*1e-6
                else:
                    stamp_s = stamp/1e9
                    if track_contact is not None:
                        result.update(k=k, image_size=(bgr.shape[1], bgr.shape[0]))
                        predictor.camera = tracker.base_color
                    fit = predictor.update(stamp_s, result, (now()-stamp)*1e-6)
                    age = (now()-stamp)*1e-6
                    fit = predictor.finish(fit, stamp_s, age)
                    if search is not None:
                        search.update(predictor, fit, (stamp-first)*1e-9)
                away = track_contact is not None and control.away
                enable = (auto_wait and monotonic() >= ready_at and not away
                          and not control.armed and result["state"] == "held"
                          and result.get("at_hand") is True and result.get("pose_checked") is True
                          and result["track_id"] is not None and result["source"] in ("NanoTrack", "YOLO")
                          and result.get("in_view") is True and result.get("xyz") is not None)
                control_start = perf_counter()
                if auto_arm_once and enable:
                    # A stale image cannot begin the single acquisition.
                    enable = (0 <= (now()-stamp)*1e-6 <= MAX_AGE_MS and
                              (control.last_stamp is None or 0 < stamp-control.last_stamp <= 100_000_000))
                was_armed = tcp_only and control.armed
                if auto_wait and away and control.may_go_back():
                    print("LIVE ARM | going back to the waiting position. SPACE stops.", flush=True)
                    live = control.go_back(stamp)
                else:
                    live = control.update(stamp, result, fit, enable=enable)
                control_done = perf_counter()
                spent = [(camera_done-start)*1000, (vision_done-camera_done)*1000,
                         (control_done-control_start)*1000]
                # Before acquiring an anchor, a missed detection can be retried.
                # Once tracking begins, a stop or loss must stay latched. Smooth
                # centering resumes after a loss, but never after SPACE.
                if live["armed"] and live["status"] != "acquiring" and smooth_speed is None:
                    auto_wait = False
                if tcp_only:
                    # Consume the local operator's request once, even if the
                    # new track is lost during the six-frame acquisition.
                    if enable:
                        attempts += 1
                        first_ready = False
                        auto_wait = False
                    if live["status"] == "holding":
                        if not first_ready:
                            ready_count += 1
                            first_ready = True
                            if previous == "rechecking":
                                initial_recoveries += 1
                        elif previous == "rechecking":
                            recovered += 1
                    if (was_armed or enable) and not live["armed"]:
                        last_stop = live["status"]
                    if (track_contact is not None and not live["armed"]
                            and last_stop not in ("stopped", "rgbd_gap")):
                        # Go back if the arm moved and prepare the next throw without R.
                        # SPACE and a camera gap still wait for the operator.
                        auto_wait = True
                    live.update(tcp_only=True, auto_arm_once=auto_arm_once, last_stop=last_stop,
                                auto_rearm=track_contact is not None,
                                away=track_contact is not None and not live["armed"] and control.away)
                if auto_arm_once:
                    # Distinguish a decision from a visual estimate, including
                    # estimates calculated after the single attempt has ended.
                    live.update(decision_stage=control.tcp_decision_stage,
                                decision_age_ms=control.tcp_decision_age_ms,
                                dispatch_age_ms=control.tcp_dispatch_age_ms)
                    if live["status"] in ("acquiring", "rechecking"):
                        live["fresh_points"] = len(control.samples)
                    if live["status"] == "rechecking":
                        live["armed"] = False
                    profile = control.dispatch_profile
                    if profile is not None:
                        last_dispatch = dict(stamp_ns=stamp, speed_mm_s=profile.speed_mm_s,
                                             accel_mm_s2=profile.accel_mm_s2, plan_ms=profile.duration_s*1000,
                                             feedback_ms=control.feedback_s*1000,
                                             need_ms=live["need_ms"], left_ms=live["left_ms"])
                        print(f"TCP command | {profile.speed_mm_s:.2f} mm/s | "
                              f"{profile.accel_mm_s2:.2f} mm/s^2 | plan {profile.duration_s*1000:.1f} ms",
                              flush=True)
                    if fit["status"] == "confirmed":
                        delta = (np.asarray(fit["target"])-live["tcp"])*1000
                        left = fit["remaining_ms"]
                        last_contact = dict(stamp_ns=stamp, dx_mm=float(delta[0]), dz_mm=float(delta[2]),
                                            remaining_ms=left,
                                            reachable_mm=BLOCK.reachable(left*.001-control.feedback_s)*1000)
                        if fit["stable"] == 3:
                            print(f"TCP estimate | offset X {delta[0]:+.1f} Z {delta[2]:+.1f} mm | "
                                  f"{left:.1f} ms left | {live['status']}", flush=True)
                live["auto_wait"] = auto_wait
                live["start_in_s"] = max(0., ready_at-monotonic())
                ms = (perf_counter()-start)*1000
                result.update(live=live, prediction=fit)
                if fit["ballistic"]:
                    result["state"] = "flight"
                error = live.get("error_px")
                zyz = live.get("goal_zyz")
                dispatch_age = live.get("dispatch_age_ms")
                decision_age = live.get("decision_age_ms")
                stage = live.get("decision_stage")
                extra = (1, result.get("search_model"), control.dispatch_count) if tcp_only else ()
                if auto_arm_once:
                    calls = result.get("search_batches", 0)
                    search_batches += calls
                    reused_fk += int(control.same_frame_fk)
                    extra += (round(inputs.pair_age_ms, 3), round(inputs.queue_ms, 3), inputs.overwritten,
                              calls, int(control.same_frame_fk))
                    extra += ((profile.speed_mm_s, profile.accel_mm_s2, profile.duration_s*1000,
                               control.feedback_s*1000) if profile is not None else (None, None, None, None))
                    if async_pose:
                        extra += (result.get("hand_age_ms"), fit.get("replayed", 0))
                    if track_contact is not None:
                        at = fit.get("estimate")
                        extra += ((at[0], at[2], (fit["estimate_s"]-stamp_s)*1000-age) if at else (None, None, None))
                    for name, value in (("pair", inputs.pair_age_ms), ("queue", inputs.queue_ms),
                                        ("decision", decision_age)):
                        latency[name].append(value)
                log.writerow((*measurement_row(stamp, result, ms, age, inputs.dropped),
                              live["status"], int(live["armed"]), int(auto_wait), int(block), *live["tcp"],
                              *(live.get("goal") or [None]*3), live.get("need_ms"), live.get("left_ms"),
                              int(center_mode), *(error if error is not None else [None]*2),
                              live.get("band_px"), *(zyz if zyz is not None else [None]*3),
                              live.get("angle_deg"), dispatch_age, decision_age, stage,
                              int(bool(live.get("late_retry"))), *(round(t, 3) for t in spent),
                              *(live.get("rate_dps") or [None]*3), *extra))
                for values, t in zip(timings.values(), spent):
                    values.append(t)
                if center_mode:
                    if dispatch_age is not None:
                        dispatch_count += 1
                    if live["status"] == "stale":
                        stale_by_stage[stage or "unknown"] += 1
                    if live.get("late_retry"):
                        retry_by_stage[stage or "unknown"] += 1
                statuses[live["status"]] += 1
                states[result["state"]] += 1
                ages.append(age)
                if previous != live["status"]:
                    if overlay is not None:
                        overlay.invalidate()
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
                if overlay is None:
                    cv2.imshow(WINDOW, draw(bgr, result, age, ms))
                else:
                    overlay.submit(bgr, result, age, ms)
                last, displayed = stamp, monotonic()
    except KeyboardInterrupt:
        outcome = "interrupted"
        print("Live session interrupted.", flush=True)
    except Exception as exc:
        outcome = repr(exc)
        raise
    finally:
        summary = dict(frames=len(ages), states=states, live_statuses=statuses, block_enabled=block,
                       center_mode=center_mode,
                       dropped=inputs.dropped if inputs else 0, age_ms=percentiles(ages))
        if tcp_only:
            summary.update(live_tcp_only=True, outcome=outcome, auto_arm_once=auto_arm_once,
                           arming_attempts=attempts, ready_count=ready_count, last_stop=last_stop,
                           dispatch_count=control.dispatch_count if control else 0,
                           ballistic_search_frames=search.used if search else 0)
        if auto_arm_once:
            summary.update(held_recoveries=recovered, initial_recoveries=initial_recoveries,
                           search_batches=search_batches, same_frame_fk=reused_fk,
                           last_confirmation=last_contact, last_dispatch=last_dispatch, rgbd_gaps=stream_gaps,
                           overwritten=inputs.overwritten if inputs is not None else 0,
                           overlay_skipped=overlay.skipped if overlay is not None else 0,
                           latency_ms={k: percentiles(v) for k, v in latency.items()})
        if async_pose:
            if track_contact is not None:
                summary.update(track_contact=dict(speed_mm_s=track_contact[0], accel_mm_s2=track_contact[1],
                                                  delay_ms=track_contact[2],
                                                  depth_bend=contact_mode.DEPTH_BEND))
            summary.update(async_pose=True, pose_ms=percentiles(tracker.pose_ms if tracker is not None else []))
        if center_mode:
            summary.update(dispatch_count=dispatch_count, stale_by_stage=stale_by_stage,
                           retry_by_stage=retry_by_stage,
                           stage_ms={name: percentiles(t) for name, t in timings.items()})
        (data / "summary.json").write_text(json.dumps(summary, indent=2)+"\n", encoding="utf-8")
    return 0
