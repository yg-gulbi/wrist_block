"""Exercise the CSV writer, summary and shutdown paths without ROS or a display."""

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import rgb_observe as observer
from calibrate import write_yaml
from follow_demo import geometry, RELEASE, SLOW, trajectory
from rgb_replay import replay


START = 1_790_000_000_000_000_001
HELD = dict(state="held", people=[(4, 6, 15, 30, .8)], wrists=[(7, 15, .9)],
            roi=(4, 10, 20, 24), apple=(5, 10, 15, 20, .95), source="YOLO",
            xyz=[.3, .8, .5], in_view=True, at_hand=True, track_id=2,
            predicted=None, raw_apple_count=3, red_apple_count=1)


def scene_camera():
    return np.asarray(geometry()["T_base_color"], float)


class TestRGBObserve(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        self.data = self.out / "data"
        self.ros = Mock()
        self.node = self.ros.create_node.return_value
        self.node.get_clock.return_value.now.return_value.nanoseconds = START + 75_000_000
        self.inputs = Mock(dropped=3)
        self.tracker = Mock()
        self.cv = Mock()
        executors = SimpleNamespace(ExternalShutdownException=type("Shutdown", (Exception,), {}))
        self.enterContext(patch.dict(sys.modules, {"rclpy": self.ros, "rclpy.executors": executors}))
        self.enterContext(patch.multiple(observer, Inputs=Mock(return_value=self.inputs),
                                         AppleTracker=Mock(return_value=self.tracker),
                                         draw=Mock(), cv2=self.cv))
        self.printed = self.enterContext(patch("builtins.print"))

    def run_loop(self, **kwargs):
        tcp = np.eye(4)
        tcp[:3, 3] = [.3, .23, .55]
        geometry = dict(joint_reference=[0.] * 6, face=tcp[:3, 3], normal=[0., 1., 0.],
                        T_base_tcp=tcp, T_base_color=scene_camera(), object=dict(radius_m=.04),
                        tcp_workspace=dict(x_min_m=0., x_max_m=.58, y_min_m=-.3,
                                           y_max_m=.3, z_min_m=.02))
        result = observer.observe(None, geometry, self.out, **kwargs)
        self.assertEqual(result, 0)
        self.node.destroy_node.assert_called_once()
        self.assertEqual({p.name for p in self.data.iterdir()}, {"decisions.csv", "summary.json"})
        return json.loads((self.data / "summary.json").read_text())

    def test_duration_alignment_and_summary(self):
        self.inputs.take.side_effect = [None, (START, None, None, None),
                                        (START + 25_000_000, None, None, None)]
        self.tracker.update.side_effect = [HELD, dict(HELD, state="coasting", predicted=(11., 15.))]
        summary = self.run_loop(headless=True, seconds=.025)
        self.cv.namedWindow.assert_not_called()
        self.cv.setMouseCallback.assert_not_called()
        self.assertEqual(summary["states"], {"held": 1, "coasting": 1})
        # The mock clock has not advanced between these two decisions.
        self.assertEqual(summary["sim_statuses"], {"acquiring": 1, "discontinuity": 1})
        self.assertEqual(summary["fps"], 40.)
        self.assertEqual(summary["age_ms"], {"p50": 62.5, "p95": 73.75})
        self.assertEqual(summary["dropped"], 3)
        with (self.data / "decisions.csv").open() as f:
            held, coast = csv.DictReader(f)
        self.assertEqual(held["stamp_s"], "1790000000.000000001")
        self.assertEqual(held["count"], "1")
        self.assertEqual(held["person_w"], "11")
        self.assertEqual(held["roi_h"], "14")
        self.assertEqual(held["ball_radius_px"], "5.0")
        self.assertEqual(held["raw_apple_count"], "3")
        self.assertEqual(coast["count"], "0")
        self.assertEqual(coast["predicted_u"], "11.0")
        for name in ("x_m", "y_m", "z_m", "in_view", "source", "ball_u", "score"):
            self.assertEqual(coast[name], "")

    def test_flight_predictions_reach_overlay_console_and_csv_then_expire(self):
        timestamps = iter([START + i*33_333_333 for i in range(8)] + [None, START + 8*33_333_333])

        def frame():
            stamp = next(timestamps)
            if stamp is None:
                self.node.get_clock.return_value.now.return_value.nanoseconds += 40_000_000
                return None
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 65_000_000
            return stamp, None, None, None

        def measurement(t, *args):
            dt = t - .45
            xyz = [.302, .27 - 3.*dt, .55 - 2.2*dt - 4.905*dt**2] if t < .26 else None
            return dict(HELD, state="separated", at_hand=False, source="NanoTrack", xyz=xyz)

        self.inputs.take.side_effect = frame
        self.tracker.update.side_effect = measurement
        self.cv.waitKey.return_value = -1
        summary = self.run_loop(seconds=.26)
        self.assertEqual(summary["states"], {"separated": 6, "flight": 3})
        self.assertEqual(summary["prediction_statuses"],
                         {"collecting": 5, "confirming": 2, "confirmed": 1, "missing_depth": 1})
        self.assertEqual(summary["reach_statuses"], {"idle": 6, "pending": 2, "within_time": 1})
        self.assertEqual(summary["sim_statuses"], {"released": 7, "intercepting": 1, "missing_depth": 1})
        with (self.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        valid, missing = rows[-2:]
        self.assertEqual(valid["state"], "flight")
        self.assertEqual(valid["inside_tcp"], "1")
        self.assertAlmostEqual(float(valid["remaining_ms"]), 151.667, places=2)
        self.assertAlmostEqual(float(valid["target_z_m"]), .55, places=5)
        self.assertAlmostEqual(float(valid["vy_mps"]), -3., places=4)
        self.assertEqual(valid["reach_status"], "within_time")
        self.assertEqual(valid["samples"], "6")
        self.assertEqual(valid["time_left_ms"], valid["remaining_ms"])
        self.assertAlmostEqual(float(valid["move_m"]), .002, places=6)
        self.assertAlmostEqual(float(valid["required_ms"]), 55.+1000*np.sqrt(.02/np.sqrt(3)/3), places=3)
        self.assertIn("STEP 6 | TIME OK (SIM)", str(self.printed.call_args_list))
        self.assertIn("STEP 7-2 | SIM intercepting", str(self.printed.call_args_list))
        self.assertIn("STEP 7-2 | SIM missing_depth", str(self.printed.call_args_list))
        self.assertAlmostEqual(float(valid["sim_goal_X_m"]), .302, places=6)
        self.assertEqual(missing["sim_goal_X_m"], "")
        self.assertEqual(missing["sim_required_ms"], "")
        self.assertEqual(missing["prediction_status"], "missing_depth")
        self.assertEqual(missing["reach_status"], "idle")
        self.assertEqual(missing["gap_frames"], "1")
        for field in ("remaining_ms", "contact_s", "target_x_m", "inside_tcp", "move_m", "time_left_ms",
                      "required_ms", "speed_mps", "reachable_m"):
            self.assertEqual(missing[field], "")
        displayed = [c.args[1]["prediction"] for c in observer.draw.call_args_list]
        # A gap in the RGB-D feed clears the window without adding a fictional CSV measurement.
        self.assertEqual(displayed[-2]["status"], "stale")
        stale = observer.draw.call_args_list[-2].args[1]["motion"]
        self.assertEqual(stale["status"], "stale")
        self.assertIsNone(stale["goal"])
        self.assertIsNone(displayed[-2].get("target"))
        self.assertEqual([p["status"] for p in displayed[:-2]+displayed[-1:]],
                         [r["prediction_status"] for r in rows])
        self.assertIsNone(displayed[-1]["target"])
        for status in ("confirmed", "missing_depth"):
            self.assertIn(f"STEP 5 | {status}", str(self.printed.call_args_list))

    def test_follow_then_no_frame_clears_goal_without_a_fake_sample(self):
        def frame(i):
            stamp = START + i*33_333_333
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 30_000_000
            return (stamp, None, None, None) if i < 4 else None

        ticks = iter([0, 1, 2, 3, 7])
        self.inputs.take.side_effect = lambda: frame(next(ticks))
        self.tracker.update.return_value = HELD
        self.cv.waitKey.side_effect = [-1, -1, -1, -1, ord("q")]
        summary = self.run_loop()
        self.assertEqual(summary["sim_statuses"], {"acquiring": 2, "following": 2})
        moving, stopped = [call.args[1]["motion"] for call in observer.draw.call_args_list[-2:]]
        self.assertLess(moving["tcp"][2], .55)
        self.assertEqual(moving["goal"], HELD["xyz"][:1]+[.23, .5])
        self.assertIsNone(stopped["goal"])
        self.assertEqual(moving["tcp"], stopped["tcp"])
        self.assertEqual(stopped["status"], "stale")
        self.node.create_publisher.assert_not_called()
        self.node.create_client.assert_not_called()

    def test_window_quit(self):
        observer.Inputs.side_effect = lambda *args: self.inputs if self.cv.namedWindow.called else None
        self.inputs.take.return_value = (START, None, None, None)
        self.tracker.update.return_value = HELD
        self.cv.waitKey.return_value = ord("q")
        self.assertEqual(self.run_loop()["frames"], 1)
        self.cv.destroyWindow.assert_called_once()

    def test_live_simulation_and_csv_replay_agree_on_every_frame(self):
        # Match run_loop's X=300 mm TCP instead of the demo's X=380 mm.
        scene = geometry()
        scene["T_base_tcp"][0, 3] = .30
        scene["object"]["drag_per_s"] = 0.
        write_yaml(self.out / "pose.yml", scene)
        count = RELEASE + round(30*SLOW)
        ticks = iter(range(count))

        def frame():
            i = next(ticks)
            stamp = START + round(i*1e9/30)
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 30_000_000
            return stamp, None, None, None

        self.inputs.take.side_effect = frame
        self.tracker.update.side_effect = [
            dict(HELD, state="held" if i < RELEASE else "separated", at_hand=i < RELEASE,
                 xyz=(trajectory(i, SLOW)-[.08, 0., 0.]).tolist()) for i in range(count)]
        live = self.run_loop(headless=True, seconds=(count-1.1)/30)
        output = self.out / "replay.csv"
        saved = replay(self.out, output)
        self.assertGreater(live["sim_statuses"]["following"], 0)
        self.assertGreater(live["sim_statuses"]["arrived"], 0)
        self.assertEqual(live["sim_statuses"], saved["sim_statuses"])
        with (self.data / "decisions.csv").open() as a, output.open() as b:
            for x, y in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
                for key in observer.MOTION_FIELDS:
                    self.assertEqual(x[key], y[key], key)

    def test_pad_observation_and_replay_agree_without_moving_before_confirmation(self):
        scene = geometry()
        scene["T_base_tcp"][0, 3] = .30
        scene["object"]["drag_per_s"] = 0.
        write_yaml(self.out / "pose.yml", scene)
        ticks = iter(range(16))

        def frame():
            stamp = START + round(next(ticks)*1e9/30)
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 50_000_000
            return stamp, None, None, None

        self.inputs.take.side_effect = frame
        samples = [HELD]*3
        for i in range(13):
            dt = i/30 - .45
            samples.append(dict(HELD, state="separated", at_hand=False, source="NanoTrack",
                                xyz=[.358, .27 - 3*dt, .55 - 2.2*dt - 4.905*dt**2]))
        self.tracker.update.side_effect = samples
        summary = self.run_loop(headless=True, seconds=.49, preview_pad_mm=60., standby_xz_mm=[300., 550.])
        self.node.create_publisher.assert_not_called()
        self.node.create_client.assert_not_called()
        self.assertGreater(summary["early_frames"], 0)
        self.assertGreater(summary["sim_statuses"]["arrived"], 0)
        output = self.out / "replay.csv"
        saved = replay(self.out, output)
        for key in ("preview_pad_mm", "standby_xz_mm", "early_frames", "sim_statuses"):
            self.assertEqual(summary[key], saved[key])
        with (self.data / "decisions.csv").open() as a, output.open() as b:
            for x, y in zip(csv.DictReader(a), csv.DictReader(b), strict=True):
                for key in observer.MOTION_FIELDS + observer.BLOCK_FIELDS:
                    self.assertEqual(x[key], y[key], key)
                if x["early_left_ms"]:
                    self.assertEqual(x["sim_status"], "released")
                    self.assertEqual(x["sim_goal_X_m"], "")
        event, = saved["confirmations"]
        self.assertEqual(event["early"]["samples"], 4)
        self.assertGreater(event["block"]["block_margin_ms"], 0.)
        self.assertLess(event["followed"]["margin_ms"], 0.)
        self.assertGreater(replay(self.out, no_preview_pad=True)["sim_statuses"]["too_late"], 0)

    def test_tcp_only_replay_matches_observation_and_window_clears_on_timeout(self):
        scene = geometry()
        scene["T_base_tcp"][0, 3] = .30
        scene["object"]["drag_per_s"] = 0.
        write_yaml(self.out / "pose.yml", scene)
        ticks = iter([*range(12), None])

        def frame():
            i = next(ticks)
            if i is None:
                self.node.get_clock.return_value.now.return_value.nanoseconds += 60_000_000
                return None
            stamp = START + round(i*1e9/30)
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 50_000_000
            return stamp, None, None, None

        self.inputs.take.side_effect = frame
        self.cv.waitKey.side_effect = [-1]*12 + [ord("q")]
        samples = [dict(HELD, xyz=[.4, 1., .5])]*4
        for i in range(8):
            dt = i/30 - .45
            samples.append(dict(HELD, state="separated", at_hand=False, source="NanoTrack",
                                search_model="ballistic" if i >= 6 else "linear",
                                xyz=[.305, .27 - 3*dt, .55 - 2.2*dt - 4.905*dt**2]))
        self.tracker.update.side_effect = samples
        summary = self.run_loop(preview_tcp=True)
        self.node.create_publisher.assert_not_called()
        self.node.create_client.assert_not_called()
        search = observer.AppleTracker.call_args.kwargs["search"]
        self.assertAlmostEqual(search.stamp, 11/30)  # Same relative clock as the tracker.
        self.assertEqual(summary["ballistic_search_frames"], 0)  # Tracker is mocked.
        self.assertGreater(summary["early_frames"], 0)
        self.assertIn("TCP ONLY (SIM)", str(self.printed.call_args_list))
        expired = observer.draw.call_args_list[-1].args[1]["motion"]
        self.assertEqual(expired["status"], "stale")
        self.assertIsNone(expired["goal"])
        self.assertFalse(expired["tcp_preview"])

        output = self.out / "replay.csv"
        saved = replay(self.out, output)
        for key in ("preview_tcp", "early_frames", "tcp_refinements", "sim_statuses"):
            self.assertEqual(summary[key], saved[key])
        with (self.data / "decisions.csv").open() as a, output.open() as b:
            rows = list(csv.DictReader(a))
            self.assertEqual(len(rows), 12)
            self.assertNotIn("preview_pad_mm", rows[0])
            self.assertEqual([r["search_model"] for r in rows[-3:]], ["linear", "ballistic", "ballistic"])
            for x, y in zip(rows, csv.DictReader(b), strict=True):
                for key in (*observer.MOTION_FIELDS, *observer.TCP_FIELDS):
                    self.assertEqual(x[key], y[key], key)
                self.assertEqual(x["tcp_only"], "1")
                self.assertEqual(float(x["sim_Y_m"]), .23)
                if x["prediction_status"] != "confirmed":
                    self.assertEqual([float(x[k]) for k in ("sim_X_m", "sim_Z_m")], [.30, .55])
            self.assertEqual(rows[-1]["sim_status"], "intercepting")
            self.assertAlmostEqual(float(rows[-1]["tcp_error_m"]), .005, places=5)

    def test_tcp_observer_rejects_pad_settings_before_camera_setup(self):
        for settings in (dict(preview_pad_mm=60.), dict(standby_xz_mm=[300., 550.])):
            with self.subTest(settings=settings), self.assertRaisesRegex(ValueError, "preview-tcp"):
                observer.observe(None, {}, self.out, preview_tcp=True, **settings)
        self.ros.create_node.assert_not_called()
        self.assertFalse(self.data.exists())

    def test_release_cue_earns_one_frame_in_stationary_observation_and_replay(self):
        scene = geometry()
        scene["T_base_tcp"][0, 3] = .30
        scene["object"]["drag_per_s"] = 0.
        write_yaml(self.out / "pose.yml", scene)
        ticks = iter(range(10))

        def frame():
            stamp = START + round(next(ticks)*1e9/30)
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 50_000_000
            return stamp, None, None, None

        self.inputs.take.side_effect = frame
        # The first off-wrist measurement still has the tracker's HELD label.
        observations = [HELD]
        for i in range(9):
            dt = i/30 - .45
            observations.append(dict(HELD, state="held" if i == 0 else "separated",
                                     at_hand=False, source="NanoTrack",
                                     xyz=[.302, .27 - 3*dt, .55 - 2.2*dt - 4.905*dt**2]))
        self.tracker.update.side_effect = observations
        summary = self.run_loop(headless=True, seconds=.29)
        self.assertEqual(summary["release_cues"], 1)
        self.node.create_publisher.assert_not_called()
        self.node.create_client.assert_not_called()

        log = self.data / "decisions.csv"
        original = log.read_bytes()
        with log.open() as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames[-1], "release_cue_used")
            rows = list(reader)
        self.assertEqual([r["release_cue_used"] for r in rows], ["0", "0", "1"] + ["0"]*7)
        self.assertEqual(rows[1]["prediction_status"], "idle")
        self.assertEqual(rows[2]["samples"], "2")
        self.assertEqual(rows[8]["sim_status"], "intercepting")

        output, baseline = self.out / "replay.csv", self.out / "baseline.csv"
        replay(self.out, output)
        replay(self.out, baseline, release_cue=False)
        with output.open() as f:
            actual = list(csv.DictReader(f))
        with baseline.open() as f:
            previous = list(csv.DictReader(f))
        for a, b in zip(actual, rows, strict=True):
            self.assertEqual(a["status"], b["prediction_status"])
            for key in ("samples", "stable", "target_x_m", "target_y_m", "target_z_m",
                        "contact_s", "remaining_ms", *observer.MOTION_FIELDS):
                self.assertEqual(a[key], b[key], key)
        self.assertEqual([r["status"] for r in actual].index("confirmed"), 8)
        self.assertEqual([r["status"] for r in previous].index("confirmed"), 9)
        self.assertEqual(log.read_bytes(), original)

    def test_late_separation_and_its_replay_agree_on_every_frame(self):
        """AS-06. The recorded columns are enough to reproduce the predictions offline."""
        scene = geometry()
        scene["T_base_tcp"][0, 3] = .30
        scene["object"]["drag_per_s"] = 0.
        write_yaml(self.out / "pose.yml", scene)
        ticks = iter(range(14))

        def frame():
            stamp = START + next(ticks)*33_333_333
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 30_000_000
            return stamp, None, None, None

        rows = []
        for i in range(14):
            dt = i/30-.60
            rows.append(dict(HELD, state="held" if i < 9 else "separated", at_hand=i < 3, source="NanoTrack",
                             xyz=[.302, .27 - 3*dt, .55 - 2.2*dt - 4.905*dt**2], hand_age_ms=33.3,
                             pose_checked=i < 3, hand_pending=3 <= i < 9))
        self.inputs.take.side_effect = frame
        self.tracker.update.side_effect = rows
        self.tracker.pose_ms = [28., 32.]
        create = self.enterContext(patch.object(observer, "AsyncAppleTracker", return_value=self.tracker))
        summary = self.run_loop(headless=True, seconds=.43, async_pose=True)
        create.assert_called_once()
        observer.AppleTracker.assert_not_called()
        self.tracker.close.assert_called_once()
        self.assertTrue(summary["async_pose"])
        self.assertEqual(summary["pose_ms"]["p50"], 30.)
        with (self.data / "decisions.csv").open() as f:
            reader = csv.DictReader(f)
            self.assertEqual(reader.fieldnames[-2:], ["hand_age_ms", "replayed"])
            recorded = list(reader)
        self.assertEqual([r["replayed"] for r in recorded], ["0"]*9+["9"]+["0"]*4)
        self.assertEqual([r["prediction_status"] for r in recorded][8:10], ["idle", "confirmed"])
        output = self.out / "replay.csv"
        replay(self.out, output)
        with output.open() as f:
            for a, b in zip(csv.DictReader(f), recorded, strict=True):
                self.assertEqual(a["status"], b["prediction_status"])
                for key in ("samples", "stable", "target_x_m", "target_y_m", "target_z_m",
                            "contact_s", "remaining_ms", *observer.MOTION_FIELDS):
                    self.assertEqual(a[key], b[key], key)
        # The same recording also shows the result without the recovered points.
        self.assertEqual(replay(self.out)["confirmed"], 5)
        self.assertEqual(replay(self.out, release_cue=False)["confirmed"], 0)

    def test_contact_fit_confirms_while_held_and_replays(self):
        """The wrist evidence never arrives. Free fall alone must reach the overlay and the CSV."""
        scene = geometry()
        scene["T_base_tcp"][0, 3] = .30
        scene["object"]["drag_per_s"] = 0.
        write_yaml(self.out / "pose.yml", scene)
        camera, k = np.asarray(scene["T_base_color"], float), (909.5, 908.8, 654.1, 367.8)
        bgr = np.zeros((720, 1280, 3), np.uint8)
        ticks = iter(range(14))

        def frame():
            stamp = START + next(ticks)*33_333_333
            self.node.get_clock.return_value.now.return_value.nanoseconds = stamp + 30_000_000
            return stamp, bgr, None, k

        rows = []
        for i in range(14):
            dt = i/30-.55
            p = np.array([.302, .27-3*dt, .55-1.2*dt-4.905*dt**2])
            x, y, z = camera[:3, :3].T @ (p-camera[:3, 3])
            u, v = k[0]*x/z+k[2], k[1]*y/z+k[3]
            rows.append(dict(HELD, source="NanoTrack", apple=(u-15, v-15, u+15, v+15, .9),
                             xyz=None if i == 7 else p.tolist()))
        self.inputs.take.side_effect = frame
        self.tracker.update.side_effect = rows
        summary = self.run_loop(headless=True, seconds=.43, contact_fit=True)
        self.assertTrue(summary["contact_fit"])
        self.assertEqual(self.tracker.max_range_m, observer.MAX_CANDIDATE_M)
        with (self.data / "decisions.csv").open() as f:
            recorded = list(csv.DictReader(f))
        last = recorded[-1]
        self.assertEqual((last["state"], last["prediction_status"]), ("flight", "confirmed"))
        self.assertAlmostEqual(float(last["target_x_m"]), .302, places=4)
        self.assertAlmostEqual(float(last["target_z_m"]), .55, places=4)
        output = self.out / "replay.csv"
        replayed = replay(self.out, output)
        self.assertEqual(len(replayed["confirmations"]), 1)
        with output.open() as f:
            for a, b in zip(csv.DictReader(f), recorded, strict=True):
                self.assertEqual(a["status"], b["prediction_status"])
                for key in ("samples", "stable", "target_x_m", "target_z_m", "contact_s", *observer.MOTION_FIELDS):
                    self.assertEqual(bool(a[key]), bool(b[key]), key)
                    if a[key] != b[key]:
                        self.assertAlmostEqual(float(a[key]), float(b[key]), places=6, msg=key)
        self.assertEqual(replay(self.out, contact_fit=False)["confirmed"], 0)

    def test_mouse_and_keyboard_requests_run_before_next_update(self):
        self.inputs.take.side_effect = [(START + i * 10_000_000, None, None, None) for i in range(6)]
        selections = [None, "no_red", "no_wrist", "captured", None, None]
        self.tracker.update.side_effect = [dict(HELD, selection=s, detector="test") for s in selections]
        self.cv.EVENT_LBUTTONDOWN, self.cv.EVENT_RBUTTONDOWN = 1, 2

        def wait_key(delay):
            click = self.cv.setMouseCallback.call_args.args[1]
            i = self.tracker.update.call_count
            calls = len(self.tracker.method_calls)
            click(0, 80, 40, 0, None)  # Mouse movement does not select.
            if i <= 4:
                click(1 if i <= 3 else 2, 11, 15, 0, None)
            self.assertEqual(len(self.tracker.method_calls), calls)
            return ord("R") if i == 5 else 27 if i == 6 else -1

        self.cv.waitKey.side_effect = wait_key
        self.assertEqual(self.run_loop()["frames"], 6)
        self.assertEqual([name for name, _, _ in self.tracker.method_calls],
                         ["update"] + ["select", "update"] * 3 + ["reset", "update"] * 2)
        self.tracker.select.assert_called_with(11, 15)
        with (self.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([r["selection"] for r in rows], [s or "" for s in selections])
        self.assertEqual(rows[3]["detector"], "test")
        for message in observer.SELECTION.values():
            self.assertIn(message, str(self.printed.call_args_list))

    def test_interrupted_before_first_frame(self):
        self.ros.spin_once.side_effect = KeyboardInterrupt()
        summary = self.run_loop(headless=True)
        self.assertEqual(summary["frames"], 0)
        self.assertIsNone(summary["age_ms"]["p50"])

    def test_selection_feedback_persists_only_on_screen_for_one_second(self):
        self.inputs.take.side_effect = [(START + i * 10_000_000, None, None, None) for i in range(3)]
        self.tracker.update.side_effect = [dict(HELD, selection="no_red"), HELD, HELD]
        self.cv.waitKey.side_effect = [-1, -1, 27]
        with patch.object(observer, "monotonic", side_effect=[10., 10.99, 11.]):
            self.run_loop()
        overlays = [c.args[1].get("selection") for c in observer.draw.call_args_list]
        self.assertEqual(overlays, ["no_red", "no_red", None])
        with (self.data / "decisions.csv").open() as f:
            self.assertEqual([r["selection"] for r in csv.DictReader(f)], ["no_red", "", ""])
        self.assertEqual(str(self.printed.call_args_list).count("no_red"), 1)

    def test_stationarity_errors_propagate_after_summary(self):
        self.inputs.take.side_effect = RuntimeError("arm_moved")
        with self.assertRaisesRegex(RuntimeError, "arm_moved"):
            self.run_loop(headless=True)
        self.node.destroy_node.assert_called_once()
        self.assertTrue((self.data / "summary.json").exists())


if __name__ == "__main__":
    unittest.main()
