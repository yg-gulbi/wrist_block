"""Offscreen checks for the RGB preview. All detections and pixels are synthetic."""

from collections import defaultdict
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rgb_view as view


REACH = dict(status="confirmed", target=[.374, -.08, .193], remaining_ms=455.,
             velocity=[1., -2., 2.], reach_status="within_time",
             move_m=.072, required_ms=428., reachable_m=.083, time_left_ms=455.)
MOTION = dict(phase="flight", status="intercepting", tcp=[.3815, .227, .550],
              goal=[.346, .228, .492], required_ms=421., time_left_ms=455.)
LIVE = dict(armed=True, block=True, status="blocking", tcp=[.377, .228, .558],
            goal=[.374, .228, .557], need_ms=290., left_ms=345.)
CENTER = dict(LIVE, center_mode=True, block=False, status="centering",
              error_px=[-120., 80.], band_px=24.)


class RGBView(unittest.TestCase):
    def setUp(self):
        self.bgr = np.zeros((480, 640, 3), np.uint8)
        self.result = dict(
            state="waiting_ball", people=[(45, 60, 260, 340, .85), (353, 54, 542, 310, .82)],
            wrists=[(127, 166, .8, 9, 0), (403, 193, .5, 10, 1)],
            rois=[(82, 114, 182, 214), (357, 150, 457, 250)], roi=(203, 230, 252, 293),
            zoom_count=3, apple=None, trail=[], predicted=None, track_id=None,
            xyz=None, in_view=None, at_hand=False, source="")

    def render(self, age_ms=104.3):
        with patch.object(cv2, "putText", wraps=cv2.putText) as labels:
            frame = view.draw(self.bgr, self.result, age_ms, 21.6)
        self.assertEqual(frame.shape, self.bgr.shape)
        self.assertFalse(self.bgr.any())
        self.assertFalse(np.shares_memory(frame, self.bgr))
        return frame, [call.args[1:] for call in labels.call_args_list]

    def test_people_wrist_colours_search_corners_and_zoom_count(self):
        frame, labels = self.render()
        for person, wrist in zip(self.result["people"], self.result["wrists"]):
            x, y, *_ = person
            u, v, *_ = wrist
            # Thin anti-aliased strokes are dimmer than the thicker wrist circles.
            box = frame[y+15, x].astype(float)
            ring = frame[v, u+5].astype(float)
            self.assertGreater(box.max(), 0.)
            np.testing.assert_allclose(box / box.max(), ring / ring.max(), atol=.02)
        self.assertFalse(np.array_equal(frame[166, 132], frame[193, 408]))
        for left, top, right, bottom in self.result["rois"]:
            for x in (left, right):
                for y in (top, bottom):
                    np.testing.assert_array_equal(frame[y, x], view._SEARCH)
        self.assertFalse(frame[230, 203].any())  # Ignore legacy ROI when several exist.
        texts = [label[0] for label in labels]
        for value in ("People 2", "ROI 2", "Zooms 3"):
            self.assertIn(value, texts)

    def test_single_region_fallback_and_no_zoom_attempt(self):
        del self.result["rois"]
        self.result.update(zoom_count=0, pose_checked=False, wrists=[])
        frame, labels = self.render()
        np.testing.assert_array_equal(frame[230, 203], view._SEARCH)
        self.assertFalse(any(label[0].startswith(("Zoom", "People")) for label in labels))

    def test_guidance_when_person_or_wrist_is_missing(self):
        self.result.update(wrists=[], rois=[], roi=None, zoom_count=0)
        _, labels = self.render()
        self.assertTrue(any("wrist" in label[0].lower() for label in labels))
        self.result.update(people=[], state="waiting_person")
        _, labels = self.render()
        self.assertFalse(any("one person" in label[0].lower() for label in labels))

    def test_manual_selection_guidance_and_feedback(self):
        _, labels = self.render()
        text = " ".join(label[0] for label in labels)
        for instruction in ("Click apple", "Left-click", "R / right-click to reset"):
            self.assertIn(instruction, text)
        for selection, feedback in (("no_red", "No red"), ("no_wrist", "No wrist"),
                                    ("captured", "Apple selected")):
            self.result["selection"] = selection
            _, labels = self.render()
            self.assertTrue(any(feedback in label[0] for label in labels))

    def test_manual_click_is_not_reported_as_model_confidence(self):
        self.result.update(state="acquiring", source="click", apple=(195, 145, 220, 170, 1.))
        _, labels = self.render()
        self.assertFalse(any("100%" in label[0] for label in labels))
        self.result.update(state="tracking", source="NanoTrack")
        _, labels = self.render()
        self.assertTrue(any("NanoTrack" in label[0] for label in labels))

    def test_prediction_uses_diamond_without_a_measurement(self):
        self.result.update(state="coasting", predicted=(300., 270.), track_id=2)
        frame, labels = self.render()
        np.testing.assert_array_equal(frame[260, 300], view._PREDICTION)
        self.assertFalse(frame[270, 300].any())
        self.assertIn("No current measurement", [label[0] for label in labels])

    def test_separation_shows_progress_without_confirming_flight(self):
        self.result.update(state="separated", apple=(200, 180, 225, 205, .98),
                           source="NanoTrack", selection="captured",
                           prediction=dict(status="collecting", samples=4, stable=1))
        _, labels = self.render()
        text = " ".join(label[0] for label in labels)
        for value in ("SEPARATED", "Flight unconfirmed", "TCP plane contact estimate",
                      "Samples 4", "Stable 1", "VIEW ONLY"):
            self.assertIn(value, text)
        self.assertNotIn("Hold it still", text)
        self.assertNotIn("ms left", text)

    def test_pad_preview_marks_early_contact_and_hides_it_on_timeout(self):
        block = dict(standby_x_mm=None, early_x_m=.215, early_z_m=.396, early_left_ms=293.8)
        self.result.update(state="separated", apple=(200, 180, 225, 205, .98),
                           source="NanoTrack", prediction=dict(status="collecting", samples=4),
                           motion=dict(MOTION, status="released", block=block))
        text = " ".join(label[0] for label in self.render()[1])
        for value in ("PAD", "EARLY ONLY", "215", "396", "294 ms"):
            self.assertIn(value, text)
        self.result["prediction"] = dict(status="stale")
        text = " ".join(label[0] for label in self.render()[1])
        for value in ("EARLY ONLY", "215", "396", "294 ms"):
            self.assertNotIn(value, text)

    def test_tcp_only_preview_shows_fixed_y_targets_until_expiry(self):
        self.bgr = np.zeros((480, 848, 3), np.uint8)
        early = dict(early_x_m=.215, early_z_m=.396, early_left_ms=293.8)
        self.result.update(state="separated", apple=(200, 180, 225, 205, .98), source="NanoTrack",
                           prediction=dict(status="collecting", samples=4),
                           motion=dict(MOTION, status="released", tcp_preview=early))
        _, labels = self.render(50.)
        self.assert_label_bounds(labels)
        text = " ".join(label[0] for label in labels)
        for value in ("TCP ONLY", "EARLY ONLY", "215", "396", "294 ms"):
            self.assertIn(value, text)
        for value in ("PAD", "STANDBY", "Goal"):
            self.assertNotIn(value, text)
        self.assertNotIn("EARLY ONLY", " ".join(label[0] for label in self.render(101.)[1]))

        self.result.update(state="flight", prediction=REACH, search_model="ballistic",
                           motion=dict(MOTION, tcp_preview=dict(tcp_error_m=.0732)))
        _, labels = self.render(50.)
        self.assert_label_bounds(labels)
        text = " ".join(label[0] for label in labels)
        for value in ("3D search", "TCP target at fixed Y", "X+374", "Z+193", "455 ms left", "Error 73.2 mm"):
            self.assertIn(value, text)
        for changes in (dict(status="stale"), dict(reach_status="expired")):
            self.result["prediction"] = dict(REACH, **changes)
            text = " ".join(label[0] for label in self.render(50.)[1])
            for value in ("Error 73.2", "X+374", "455 ms left", "Goal"):
                self.assertNotIn(value, text)

    def test_contact_in_base_mm_and_outside_tcp_warning(self):
        self.result.update(state="flight", apple=(200, 180, 225, 205, .98), source="YOLO",
                           xyz=[.20, .60, .35], in_view=True)
        for status, x in (("confirmed", .374), ("outside_tcp", .792)):
            self.result["prediction"] = dict(status=status, target=[x, -.08, .193],
                                             remaining_ms=145.8, samples=12, stable=3)
            _, labels = self.render()
            detail = next(label[0] for label in labels if "ms left" in label[0])
            for value in (f"X+{x*1000:.0f}", "Y-80", "Z+193 mm", "146 ms left"):
                self.assertIn(value, detail)
            self.assertEqual("OUTSIDE TCP" in detail, status == "outside_tcp")
            self.assertTrue(any("Base (mm)" in label[0] for label in labels))

    def test_unsupported_or_expired_estimates_never_show_contact_values(self):
        current = dict(status="confirmed", target=[.374, -.08, .193], remaining_ms=146.)
        cases = [(state, current) for state in ("separated", "coasting", "track_lost", "held")]
        cases += [("flight", dict(current, status=status)) for status in view._CONTACT]
        cases += [("flight", dict(current, remaining_ms=ms)) for ms in (0., -12., np.nan, None)]
        cases += [("flight", dict(current, status="outside_tcp", target=point))
                  for point in (None, [1., 2.], [.34, np.inf, .123])]
        for state, prediction in cases:
            with self.subTest(state=state, prediction=prediction):
                self.result.update(state=state, prediction=prediction)
                _, labels = self.render()
                text = " ".join(label[0] for label in labels)
                self.assertNotIn("ms left", text)
                self.assertNotIn("X+374", text)
                if prediction["status"] in view._CONTACT:
                    self.assertIn(view._CONTACT[prediction["status"]], text)

    def test_step_six_simulated_time_distance_and_total_apple_speed(self):
        self.result.update(state="flight", apple=(200, 180, 225, 205, .98), source="NanoTrack")
        for h, w in ((480, 640), (720, 1280)):
            self.bgr = np.zeros((h, w, 3), np.uint8)
            for reach, label, changes in (
                ("within_time", "TIME OK", {}),
                ("too_late", "TOO LATE", dict(time_left_ms=105., reachable_m=.001)),
                ("too_late", "TOO LATE", dict(status="late", time_left_ms=-12., reachable_m=0.)),
                ("outside_tcp", "OUTSIDE TCP", dict(status="outside_tcp")),
                ("pending", "PRELIM", dict(status="confirming")),
            ):
                with self.subTest(size=(w, h), reach=reach, changes=changes):
                    fit = dict(REACH, reach_status=reach, **changes)
                    self.result["prediction"] = fit
                    _, labels = self.render()
                    text = " ".join(label[0] for label in labels)
                    self.assertIn(f"6   {label} (SIM)", text)
                    self.assertIn("VIEW ONLY", text)
                    self.assertIn("Apple 3.00 m/s", text)
                    self.assertIn("Need 72 mm, 428 ms", text)
                    self.assertIn(f"Available {fit['reachable_m']*1000:.0f} mm, "
                                  f"{fit['time_left_ms']:.0f} ms", text)
                    if fit["status"] in ("confirming", "late"):
                        self.assertNotIn("X+374", text)
                        self.assertNotIn("TIME OK", text)

    def test_step_six_expiry_and_incomplete_inputs(self):
        self.result.update(state="flight", prediction=REACH)
        self.render()
        for change in (dict(reach_status="expired"), dict(status="stale"),
                       dict(reach_status="idle"), dict(move_m=None), dict(required_ms=np.inf),
                       dict(reachable_m=-.1), dict(time_left_ms=np.nan)):
            with self.subTest(change=change):
                self.result["prediction"] = dict(REACH, **change)
                _, labels = self.render()
                text = " ".join(label[0] for label in labels)
                self.assertNotIn("TIME OK", text)
                self.assertNotIn("Need 72", text)
                self.assertNotIn("Available 83", text)
                if change.get("reach_status") == "expired" or change.get("status") == "stale":
                    self.assertIn("EXPIRED (SIM)", text)
                    self.assertNotIn("X+374", text)
                    self.assertNotIn("m/s", text)
        for velocity in (None, [np.nan, 1., 2.], [1., 2.]):
            self.result["prediction"] = dict(REACH, velocity=velocity)
            _, labels = self.render()
            self.assertFalse(any("m/s" in label[0] for label in labels))
        self.result.update(state="separated", prediction=REACH)
        _, labels = self.render()
        self.assertFalse(any("(SIM)" in label[0] for label in labels))

    def test_step_seven_keeps_simulated_positions_separate_from_the_apple(self):
        self.result.update(apple=(200, 180, 225, 205, .98), source="NanoTrack",
                           xyz=[.232, .88, .667], in_view=True, prediction=REACH)
        for h, w in ((480, 640), (720, 1280)):
            self.bgr = np.zeros((h, w, 3), np.uint8)
            for phase, status in (("held", "following"), ("held", "holding"),
                                  ("flight", "intercepting"), ("flight", "arrived")):
                with self.subTest(size=(w, h), status=status):
                    motion = dict(MOTION, phase=phase, status=status)
                    if phase == "held":
                        motion.update(required_ms=None, time_left_ms=None)
                    self.result.update(state=phase, motion=motion)
                    _, labels = self.render()
                    text = " ".join(label[0] for label in labels)
                    self.assertIn(f"7   {status.upper()} (SIM)", text)
                    self.assertIn("TCP X382 Z550", text)
                    self.assertIn("Goal X346 Z492 mm", text)
                    self.assertIn("Base (mm)    X +232", text)
                    self.assertIn("VIEW ONLY", text)
                    if phase == "flight":
                        self.assertIn("Need 421 of 455 ms", text)
                        self.assertIn("6   TIME OK (SIM)", text)
                        self.assertIn("5   TCP plane contact estimate", text)
                    else:
                        self.assertNotIn("Need 421", text)

    def test_step_seven_clears_goals_on_loss_and_invalid_data(self):
        self.result.update(state="flight", motion=MOTION)
        self.render()
        self.result["state"] = "track_lost"
        for status in ("waiting", "lost", "outside_view", "outside_tcp", "released", "too_late",
                       "expired", "stale", "invalid", "acquiring", "cancelled"):
            with self.subTest(status=status):
                self.result["motion"] = dict(MOTION, status=status)
                _, labels = self.render()
                text = " ".join(label[0] for label in labels)
                self.assertIn(f"7   {status.replace('_', ' ').upper()} (SIM)", text)
                self.assertIn("TCP X382 Z550 mm", text)
                self.assertNotIn("Goal", text)
                if status != "too_late":
                    self.assertNotIn("421", text)
        self.result["state"] = "flight"
        for change in (dict(goal=None), dict(goal=[1., 2.]), dict(goal=[.2, np.nan, .4]),
                       dict(tcp=None), dict(tcp=[np.inf, .2, .4]), dict(phase="idle")):
            with self.subTest(change=change):
                self.result["motion"] = dict(MOTION, **change)
                _, labels = self.render()
                text = " ".join(label[0] for label in labels)
                self.assertNotIn("Goal", text)
                self.assertNotIn("421", text)
        self.result.update(state="separated", motion=MOTION, prediction=dict(status="stale"))
        _, labels = self.render()
        text = " ".join(label[0] for label in labels)
        self.assertIn("7   STALE (SIM)", text)
        self.assertNotIn("Goal", text)
        self.assertNotIn("421", text)
        self.assertEqual(MOTION["status"], "intercepting")

    def test_live_controls_auto_wait_armed_and_latched_stop(self):
        self.result.update(live=dict(LIVE, armed=False, auto_wait=True, block=False, status="acquiring"))
        _, labels = self.render()
        text = " ".join(label[0] for label in labels)
        for value in ("LIVE ARM", "SPACE stop", "Q exit", "ACQUIRING", "FOLLOW ONLY", "AUTO / Hold still",
                      "TCP X377 Z558 mm", "Click apple"):
            self.assertIn(value, text)
        for value in ("VIEW ONLY", "Goal", "Need", "(SIM)", "R to restart", "ARMED"):
            self.assertNotIn(value, text)
        self.result.update(live=dict(LIVE, status="acquiring"), selection="captured")
        _, labels = self.render()
        text = " ".join(label[0] for label in labels)
        for value in ("LIVE ARM", "FOLLOW + BLOCK", "ARMED", "ACQUIRING"):
            self.assertIn(value, text)
        for value in ("auto /", "restart", "click", "reset", "selected"):
            self.assertNotIn(value, text.lower())
        for status in ("stopped", "lost"):
            self.result.update(live=dict(LIVE, armed=False, auto_wait=False, status=status))
            _, labels = self.render()
            text = " ".join(label[0] for label in labels)
            self.assertIn("R to restart", text)
            self.assertNotIn("AUTO /", text)
            self.assertNotIn("ARMED", text)

    def test_tcp_auto_wait_acquisition_and_latched_reason(self):
        for status, armed, waiting, reason, prompt in (
                ("disarmed", False, True, None, "AUTO ONCE"),
                ("acquiring", True, False, None, "Hold still"),
                ("rechecking", False, False, None, "PAUSED / Hold still"),
                ("holding", True, False, None, "ARMED"),
                ("disarmed", False, False, "lost", "LOST / R to arm")):
            self.result.update(live=dict(LIVE, tcp_only=True, auto_arm_once=True, armed=armed,
                                         auto_wait=waiting, status=status, last_stop=reason))
            _, labels = self.render()
            text = " ".join(label[0] for label in labels)
            self.assertIn("TCP BLOCK    " + prompt, text)
            if status != "holding":
                self.assertNotIn("TCP BLOCK    ARMED", text)

    def test_live_motion_displaces_simulation_and_suppresses_rejected_targets(self):
        self.result.update(state="flight", prediction=REACH, motion=MOTION, track_id=5,
                           apple=(200, 180, 225, 205, .98), source="NanoTrack",
                           xyz=[.232, .88, .667], in_view=True)
        for status in ("following", "moving", "holding", "blocking", "aligned", "cancelled",
                       "released", "lost", "outside_tcp", "too_late", "stopped", "stale"):
            with self.subTest(status=status):
                self.result.update(live=dict(LIVE, status=status))
                _, labels = self.render()
                text = " ".join(label[0] for label in labels)
                for value in ("VIEW ONLY", "SIM", "TIME OK", "X382", "421", "428", "R to restart"):
                    self.assertNotIn(value, text)
                self.assertIn("7   " + status.replace("_", " ").upper(), text)
                moving = status in ("following", "moving", "holding", "blocking", "aligned")
                self.assertEqual("TCP X377 Z558" in text, status != "stale")
                self.assertEqual("Goal X374 Z557 mm" in text, moving)
                self.assertEqual("Need 290 of 345 ms" in text, moving or status == "too_late")
                self.assertEqual("ms left" in text, status != "stale")
        self.result.update(live=LIVE, prediction=dict(status="stale"))
        _, labels = self.render()
        text = " ".join(label[0] for label in labels)
        self.assertIn("7   STALE", text)
        self.assertIn("TCP unavailable", text)
        self.assertNotIn("Goal", text)
        self.assertEqual(LIVE["status"], "blocking")

    def test_center_held_reticle_and_signed_pixel_offsets(self):
        self.result.update(state="held", source="NanoTrack", at_hand=True, track_id=3,
                           xyz=[.25, 1.23, .49], in_view=True, live=CENTER)
        for h, w in ((480, 640), (720, 1280)):
            with self.subTest(size=(w, h)):
                self.bgr = np.zeros((h, w, 3), np.uint8)
                x, y = w//2, h//2
                self.result.update(apple=(x-130, y+70, x-110, y+90, .99))
                frame, labels = self.render()
                self.assert_label_bounds(labels)
                text = " ".join(v[0] for v in labels)
                for value in ("LIVE ARM", "SPACE stop", "Q exit", "CENTER HELD", "ARMED",
                              "CENTERING", "dU -120  dV +80 px", "TCP X377 Z558 mm"):
                    self.assertIn(value, text)
                for value in ("BLOCK", "FOLLOW ONLY", "Goal", "Need", "contact estimate"):
                    self.assertNotIn(value, text)
                self.assertTrue(frame[y, x].any())             # exact crosshair
                self.assertTrue(frame[y-24, x].any())          # image pixels, independent of scale
                self.assertTrue(frame[y+40, x-60].any())       # halfway to the held apple
                self.assertFalse(frame[y-40, x+60].any())

    def test_center_held_loss_clears_line_and_offsets_without_switching_to_block(self):
        self.result.update(state="held", at_hand=True, xyz=[.25, 1.23, .49], in_view=True,
                           apple=(190, 310, 210, 330, .98), source="YOLO", track_id=3,
                           live=CENTER, people=[], wrists=[], rois=[], roi=None)
        for change in (dict(state="flight", prediction=REACH), dict(state="track_lost"),
                       dict(apple=None), dict(at_hand=False), dict(pose_checked=False),
                       dict(xyz=None), dict(in_view=False), dict(prediction=dict(status="stale")),
                       dict(live=dict(CENTER, error_px=None)), dict(live=dict(CENTER, band_px=np.nan)),
                       dict(live=dict(CENTER, error_px=[np.nan, 80.])),
                       dict(live=dict(CENTER, armed=False, status="stopped"))):
            with self.subTest(change=change), patch.dict(self.result, change):
                frame, labels = self.render()
                text = " ".join(v[0] for v in labels)
                self.assertIn("CENTER HELD", text)
                self.assertTrue(frame[240, 320].any())
                self.assertFalse(frame[280, 260].any())
                for value in ("dU ", "dV ", "BLOCK", "contact estimate", "ms left"):
                    self.assertNotIn(value, text)
                if not self.result["live"]["armed"]:
                    self.assertIn("R to restart", text)

    def assert_label_bounds(self, labels):
        h, w = self.bgr.shape[:2]
        rows = defaultdict(list)
        for value, (x, y), font, size, _, thickness, _ in labels:
            (width, height), baseline = cv2.getTextSize(value, font, size, thickness)
            self.assertTrue(0 <= x < x + width <= w, value)
            self.assertTrue(0 <= y - height < y + baseline <= h, value)
            rows[y].append((x, x + width, value))
        for row in rows.values():
            ordered = sorted(row)
            for left, right in zip(ordered, ordered[1:]):
                self.assertLess(left[1], right[0], (left[2], right[2]))

    def test_labels_fit_their_rows_with_many_detections(self):
        self.result.update(people=self.result["people"] * 16, rois=self.result["rois"] * 32,
                           zoom_count=1234, track_id=999999, xyz=[-1.05, 2.3, 4.9], in_view=False,
                           prediction=dict(REACH, status="outside_tcp", target=[-1.05, 2.3, 4.9],
                                           remaining_ms=1234., reach_status="outside_tcp",
                                           move_m=1.47, required_ms=6000., time_left_ms=1234.),
                           motion=dict(MOTION, goal=[.525, .227, 1.225], required_ms=3000.,
                                       time_left_ms=3333.))
        for h, w in ((480, 640), (720, 1280)):
            self.bgr = np.zeros((h, w, 3), np.uint8)
            for state in view._STATES:
                with self.subTest(size=(w, h), state=state):
                    detected = state in {"acquiring", "held", "tracking", "separated", "flight"}
                    self.result.update(state=state, source="template", at_hand=True,
                                       apple=(200, 180, 225, 205, .98) if detected else None)
                    for live in (None, LIVE, dict(LIVE, armed=False, status="stopped"),
                                 dict(LIVE, armed=False, auto_wait=True, status="acquiring")):
                        self.result.update(live=live)
                        _, labels = self.render()
                        self.assert_label_bounds(labels)


if __name__ == "__main__":
    unittest.main()
