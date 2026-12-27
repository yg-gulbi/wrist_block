"""Offline replay fixtures for both versions of the RGB observer log."""

import csv
from collections import Counter
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from calibrate import write_yaml
from check_workspace import Limits
import rgb_replay


HEADER = "stamp_s,state,x_m,y_m,z_m,processing_ms,at_hand,track_id,source,in_view,age_ms\n"
HELD = "10.000000001,held,.25,.9,.35,4,1,7,NanoTrack,1,54\n"
FLIGHT = "10.040000001,flight,.25,.8,.34,6,0,7,NanoTrack,1,58\n"
LIMITS = dict(max_speed_mps=.40, max_accel_mps2=2., reserve_s=.061)


class TestReplay(unittest.TestCase):
    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.run_dir = Path(folder.name)
        self.log = self.run_dir / "data/decisions.csv"
        self.log.parent.mkdir()
        self.out = self.run_dir / "predictions.csv"
        tcp = np.array([[-1., 0., 0., .25], [0., 0., 1., .2], [0., 1., 0., .35], [0., 0., 0., 1.]])
        self.pose = dict(
            face=tcp[:3, 3:], normal=tcp[:3, 2:3], T_base_tcp=tcp,
            object=dict(radius_m=.04, drag_per_s=0.),
            observation=dict(near_m=.1, far_m=1.8, half_width_m=.5,
                             min_height_m=-.35, max_height_m=.75),
            tcp_workspace=dict(x_min_m=0., x_max_m=.58, y_min_m=-.30, y_max_m=.3, z_min_m=.02))
        write_yaml(self.run_dir / "pose.yml", self.pose)
        self.log.write_text(HEADER + HELD + FLIGHT)

    def test_recorded_limits_must_be_complete_when_present(self):
        path = self.run_dir / "pose.yml"
        self.assertNotIn("workspace", rgb_replay.geometry(path))
        write_yaml(path, dict(self.pose, workspace=LIMITS))
        self.assertEqual(rgb_replay.geometry(path)["workspace"], LIMITS)
        for limits in (42, {}, dict(max_speed_mps=.4), dict(LIMITS, extra=1),
                       dict(LIMITS, max_speed_mps=0), dict(LIMITS, max_accel_mps2=-1.),
                       dict(LIMITS, reserve_s="0.05"), dict(LIMITS, reserve_s=np.nan)):
            with self.subTest(limits=limits):
                write_yaml(path, dict(self.pose, workspace=limits))
                with self.assertRaisesRegex(ValueError, "workspace"):
                    rgb_replay.geometry(path)

    def test_arrival_budget_accounts_for_speed_acceleration_and_reserve(self):
        limits = Limits(max_travel_m=None, **LIMITS)
        zero = np.zeros(3)
        for distance in (.004, .2):
            goal = np.array([distance, 0., 0.])
            result = rgb_replay.arrival_budget(limits, zero, goal, 161.)
            self.assertAlmostEqual(result["distance_mm"], 1000*distance)
            self.assertAlmostEqual(result["margin_ms"], 100.-1000*limits.move_time(distance))
            # Of 161 ms, 100 ms remain for motion after the 61 ms reserve.
            radius = min(.4*.1/1.875, 2.*.1**2*np.sqrt(3)/10)
            self.assertAlmostEqual(result["closer_mm"], 1000*(distance-radius))
        short = rgb_replay.arrival_budget(limits, zero, zero, 60.)
        self.assertEqual(short["margin_ms"], -1.)
        self.assertIsNone(short["closer_mm"])
        self.assertIsNone(short["xz_radius_mm"])
        self.assertEqual(rgb_replay.arrival_budget(limits, zero, zero, 61.)["closer_mm"], 0.)
        # After settling, only 3.464 mm of 3D reach remain. A 4 mm Y gap
        # cannot be compensated by any choice of X and Z.
        for dy, expected in ((.002, np.sqrt(8.)), (.004, None)):
            b = rgb_replay.arrival_budget(limits, zero, [.1, dy, 0.], 161.)
            self.assertAlmostEqual(b["xz_radius_mm"], expected)

    def test_fixed_ready_point_is_an_independent_estimate_per_release(self):
        # Pad centre 20 mm higher than the TCP. Only the TCP is constrained.
        self.pose["face"] = self.pose["face"] + np.array([[0.], [0.], [.02]])
        write_yaml(self.run_dir / "pose.yml", dict(self.pose, workspace=LIMITS))
        with self.log.open("w", newline="") as f:
            f.write(HEADER)
            writer = csv.writer(f)
            for j in range(2):
                for i in range(11):
                    dt = i/30 - .5
                    writer.writerow([10+j+i/30, "held" if i == 0 else "separated", .35,
                                     .24-3*dt, .37-2.2*dt-4.905*dt**2, 3, 0, 1, "NanoTrack", 1, 50])
        original = rgb_replay.replay(self.run_dir)
        self.assertFalse(original["release_cue"])
        self.assertEqual(original["confirmations"][0]["line"], 10)
        trial = rgb_replay.replay(self.run_dir, release_cue=True, ready_xz_mm=(350, 350))
        self.assertEqual(trial["release_cues"], 2)
        self.assertEqual(len(trial["confirmations"]), 2)
        self.assertGreater(trial["confirmed"], 2)
        event = trial["confirmations"][0]
        self.assertEqual(event["line"], 9)
        self.assertAlmostEqual(event["decision_ms"], 7000/30+50.)
        self.assertAlmostEqual(event["from_separation_ms"], 500.-1000/30)
        np.testing.assert_allclose(event["goal_mm"], [350., 200., 350.])
        self.assertAlmostEqual(event["ready"]["required_ms"], 61., places=3)
        self.assertLess(event["followed"]["margin_ms"], 0.)
        self.assertGreater(event["ready"]["margin_ms"], 0.)
        self.assertEqual(trial["sim_statuses"], rgb_replay.replay(self.run_dir, release_cue=True)["sim_statuses"])
        for xz in ((581, 350), (300, 19), (np.nan, 350)):
            with self.assertRaisesRegex(ValueError, "outside recorded workspace"):
                rgb_replay.replay(self.run_dir, ready_xz_mm=xz)

    def test_current_view_rechecks_held_points_without_changing_recording(self):
        original = (HEADER +
                    "10.00,held,-.45,2.2,.15,4,1,7,NanoTrack,0,54\n"
                    "10.03,held,-.70,2.2,.15,4,1,7,NanoTrack,0,54\n"
                    "10.06,held,-.45,2.7,.15,4,1,7,NanoTrack,0,54\n"
                    "10.09,held,,,,4,1,7,NanoTrack,,54\n")
        self.log.write_text(original)
        self.assertEqual(rgb_replay.replay(self.run_dir)["hand_in_view"], 0)
        checked = rgb_replay.replay(self.run_dir, current_view=True)
        self.assertEqual(checked["hand_xyz"], 3)
        self.assertEqual(checked["hand_in_view"], 1)
        self.assertEqual(self.log.read_text(), original)

    def test_read_only_log_and_unfinished_live_row(self):
        with self.log.open("a") as f:
            f.write("10.080000001,flight,.23,")
        original = self.log.read_bytes()
        summary = rgb_replay.replay(self.run_dir)
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["legacy_flight"], 1)
        self.assertEqual(summary["held"], 1)
        self.assertTrue(summary["partial_tail"])
        self.assertTrue(summary["default_limits"])
        self.assertAlmostEqual(summary["fps"], 25.)
        self.assertAlmostEqual(summary["longest_id_s"], .04)
        self.assertEqual(summary["confirmed"], 0)
        self.assertEqual(self.log.read_bytes(), original)
        self.assertEqual(sorted(p.name for p in self.run_dir.iterdir()), ["data", "pose.yml"])

    def test_new_flight_label_is_counted_but_rechecked(self):
        self.log.write_text(HEADER.strip() + ",prediction_status,reach_status,sim_status\n" +
                            HELD.strip() + ",idle,idle,saved\n" + FLIGHT.strip() + ",confirmed,within_time,saved\n")
        summary = rgb_replay.replay(self.run_dir)
        self.assertEqual(summary["recorded_flight"], 1)
        self.assertEqual(summary["legacy_flight"], 0)
        self.assertEqual(summary["tracked_xyz"], 2)
        self.assertEqual(summary["confirmed"], 0)
        self.assertEqual(summary["reach_statuses"]["within_time"], 0)
        self.assertEqual(summary["sim_statuses"]["saved"], 0)
        self.assertEqual(sum(summary["sim_statuses"].values()), 2)
        self.assertIsNone(summary["timing_example"])

    def test_synthetic_flight_with_real_predictor(self):
        write_yaml(self.run_dir / "pose.yml", dict(self.pose, workspace=LIMITS))
        with self.log.open("w", newline="") as f:
            f.write(HEADER)
            writer = csv.writer(f)
            for i in range(11):
                t = i * .022
                # The surface reaches the virtual plane at t = .300 s.
                writer.writerow([10 + t, "separated", .25, 1.2 - 3.2*t, .35 + 4.905*t*(.3-t),
                                 3, 0, 1, "NanoTrack", 1, 50])
        summary = rgb_replay.replay(self.run_dir, self.out)
        self.assertGreater(summary["confirmed"], 0)
        with self.out.open() as f:
            reader = csv.DictReader(f)
            self.assertEqual(tuple(reader.fieldnames[-len(rgb_replay.MOTION_FIELDS):]), rgb_replay.MOTION_FIELDS)
            rows = list(reader)
        self.assertEqual(summary["sim_statuses"], Counter(row["sim_status"] for row in rows))
        self.assertTrue(all(row["sim_status"] and row["sim_phase"] for row in rows))
        self.assertEqual(rows[-1]["status"], "confirmed")
        self.assertEqual(rows[-1]["inside_tcp"], "1")
        self.assertAlmostEqual(float(rows[-1]["contact_s"]), 10.3)
        self.assertAlmostEqual(float(rows[-1]["remaining_ms"]), 30.)
        self.assertAlmostEqual(float(rows[-1]["target_z_m"]), .35)
        self.assertAlmostEqual(float(rows[-1]["vy_mps"]), -3.2)
        self.assertAlmostEqual(float(rows[-1]["az_mps2"]), -9.81)
        self.assertEqual(rows[-1]["samples"], "6")
        self.assertEqual(rows[-1]["reach_status"], "too_late")
        self.assertAlmostEqual(float(rows[-1]["required_ms"]), 61., places=3)
        self.assertAlmostEqual(float(rows[-1]["time_left_ms"]), 30.)
        self.assertAlmostEqual(float(rows[-1]["speed_mps"]), np.hypot(3.2, 9.81*.07))
        self.assertEqual(rows[-1]["gap_frames"], "0")
        self.assertEqual(sum(summary["reach_statuses"].values()), len(rows))
        self.assertGreater(summary["reach_statuses"]["too_late"], 0)
        self.assertEqual(summary["timing_example"]["reach_status"], "within_time")
        self.assertFalse(summary["default_limits"])
        with patch.object(sys, "argv", ["rgb_replay.py", str(self.run_dir)]), \
                patch.object(sys, "stdout", new_callable=StringIO) as console:
            rgb_replay.main()
        self.assertIn("STEP 6 simulated timing", console.getvalue())
        self.assertIn("STEP 7 simulated TCP motion", console.getvalue())
        self.assertIn("First confirmed", console.getvalue())
        self.assertIn("61.0 ms required including reserve", console.getvalue())

    def test_simulated_intercept_recomputed_from_measured_age(self):
        write_yaml(self.run_dir / "pose.yml", dict(self.pose, workspace=LIMITS))
        with self.log.open("w", newline="") as f:
            f.write(HEADER.strip() + ",sim_status,sim_X_m\n")
            writer = csv.writer(f)
            for i in range(12):
                # Five millimetres in X, with surface crossing at t = .5 s.
                dt = i/30 - .5
                writer.writerow([10 + i/30, "flight", .255, .24-3*dt, .35-2.2*dt-4.905*dt**2,
                                 3, 0, 1, "NanoTrack", 1, 50, "saved", .55])
        original = self.log.read_bytes()
        summary = rgb_replay.replay(self.run_dir, self.out)
        self.assertEqual(self.log.read_bytes(), original)
        self.assertGreater(summary["sim_statuses"]["intercepting"], 0)
        self.assertGreater(summary["sim_statuses"]["arrived"], 0)
        with self.out.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[7]["sim_status"], "intercepting")
        self.assertAlmostEqual(float(rows[7]["sim_time_left_ms"]), (.5-7/30)*1000 - 50.)
        self.assertAlmostEqual(float(rows[7]["sim_goal_X_m"]), .255)
        self.assertAlmostEqual(float(rows[7]["sim_X_m"]), .25)
        self.assertTrue(.25 < float(rows[8]["sim_X_m"]) < .255)
        self.assertEqual(rows[-1]["sim_status"], "arrived")
        self.assertAlmostEqual(float(rows[-1]["sim_X_m"]), .255)
        self.assertAlmostEqual(float(rows[-1]["sim_Y_m"]), .2)
        self.assertAlmostEqual(float(rows[-1]["sim_Z_m"]), .35)

    def test_unspecified_hand_never_authorizes_following_or_release(self):
        with self.log.open("w", newline="") as f:
            f.write(HEADER)
            writer = csv.writer(f)
            for i in range(15):
                writer.writerow([10 + i/30, "held" if i < 4 else "flight", .29, .9, .35,
                                 3, "", 1, "NanoTrack", 1, 50])
        with self.log.open() as f:
            self.assertIsNone(rgb_replay.measurement(next(csv.DictReader(f)))["at_hand"])
        summary = rgb_replay.replay(self.run_dir, self.out)
        self.assertEqual(summary["statuses"], {"idle": 15})
        self.assertEqual(summary["sim_statuses"], {"lost": 15})
        with self.out.open() as f:
            for row in csv.DictReader(f):
                self.assertEqual(row["sim_goal_X_m"], "")
                self.assertAlmostEqual(float(row["sim_X_m"]), .25)

    def test_replay_separation_and_measurements_not_saved_predictions(self):
        lines = (HEADER + HELD.replace("held", "acquire") + FLIGHT +
                 "10.080000001,separated,.25,.7,.32,3,0,7,YOLO,0,53\n"
                 "10.120000001,coasting,,,,2,,7,,,52\n"
                 "10.160000001,separated,.25,.5,.30,2,0,8,YOLO,1,52\n").splitlines()
        self.log.write_text("\n".join([lines[0] + ",status"] + [s + ",confirmed" for s in lines[1:]]) + "\n")
        empty = dict(status="idle", samples=0, stable=0, target=None, remaining_ms=None,
                     contact_s=None, rms_m=None, uncertainty_m=None, reach_status="idle")
        with patch.object(rgb_replay, "FlightPredictor") as predictor, \
                patch.object(rgb_replay, "MotionPreview") as motion, \
                patch.object(rgb_replay, "motion_values") as values:
            motion.return_value.update.return_value = dict(status="preview", phase="rest", tcp=[.25, .2, .35])
            values.return_value = dict.fromkeys(reversed(rgb_replay.MOTION_FIELDS))
            values.return_value.update(sim_status="preview", sim_phase="rest")
            update = predictor.return_value.update
            fits = [empty, dict(empty, status="confirming", ballistic=True, reach_status="pending"),
                    dict(empty, status="confirmed", ballistic=True, inside_tcp=True,
                         target=[.25, .2, .25], stable=3, remaining_ms=100.,
                         reach_status="too_late", move_m=.1, required_ms=500., time_left_ms=100.,
                         reachable_m=.001, speed_mps=2.8, gap_frames=1),
                    empty, dict(empty, status="outside_tcp", ballistic=True, inside_tcp=False,
                                reach_status="outside_tcp")]
            update.side_effect = fits
            summary = rgb_replay.replay(self.run_dir, self.out)
        self.assertEqual(update.call_count, 5)
        self.assertIs(motion.call_args.args[0], predictor.call_args.args[0])
        calls = motion.return_value.update.call_args_list
        self.assertEqual(len(calls), 5)
        for prediction, preview, fit in zip(update.call_args_list, calls, fits):
            stamp, result, age = prediction.args
            self.assertEqual(preview.args, (stamp, result, fit, age))
        self.assertTrue(calls[0].args[1]["at_hand"])
        self.assertEqual(summary["sim_statuses"], {"preview": 5})
        self.assertEqual(update.call_args_list[0].args[1]["state"], "acquiring")
        _, cue, age = update.call_args_list[1].args
        self.assertEqual(cue, dict(state="separated", source="NanoTrack", track_id=7,
                                   xyz=[.25, .8, .34], in_view=True, at_hand=False))
        self.assertEqual(age, 58.)
        self.assertIsNone(update.call_args_list[3].args[1]["xyz"])
        self.assertEqual(summary["confirmed"], 1)
        self.assertEqual(summary["xyz_frames"], 4)
        self.assertEqual(summary["ids"], 2)
        self.assertEqual(summary["ballistic_frames"], 3)
        self.assertEqual(summary["reach_statuses"], dict(idle=2, pending=1, too_late=1, outside_tcp=1))
        self.assertAlmostEqual(summary["timing_example"]["elapsed_s"], .08)
        self.assertEqual(summary["timing_example"]["move_m"], .1)
        np.testing.assert_allclose(summary["longest_ballistic_s"], [.04, .04, .08])
        with self.out.open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(rows[1]["stamp_s"], "10.040000001")
        self.assertEqual(rows[1]["input_state"], "flight")
        self.assertEqual(rows[1]["target_x_m"], "")
        self.assertEqual(rows[2]["target_x_m"], "0.25")
        self.assertEqual([r["inside_tcp"] for r in rows], ["", "", "1", "", "0"])
        self.assertEqual(rows[2]["reach_status"], "too_late")
        self.assertEqual(rows[2]["gap_frames"], "1")
        self.assertEqual(rows[2]["reachable_m"], "0.001")
        self.assertEqual(rows[2]["sim_status"], "preview")
        self.assertEqual(rows[2]["sim_phase"], "rest")
        self.assertEqual(rows[0]["move_m"], "")

    def test_pad_log_options_and_corrupt_dimensions(self):
        for options in (dict(standby_xz_mm=[200., 300.]), dict(preview_pad_mm=0.),
                        dict(preview_pad_mm=60., no_preview_pad=True),
                        dict(preview_pad_mm=60., standby_xz_mm=[600., 350.])):
            with self.assertRaises(ValueError):
                rgb_replay.replay(self.run_dir, self.out, **options)
        self.log.write_text(HEADER.strip() + ",preview_pad_mm,standby_x_mm,standby_z_mm\n"
                            + HELD.strip() + ",60,230,\n")
        with self.assertRaises(ValueError):
            rgb_replay.replay(self.run_dir, self.out)
        self.assertFalse(self.out.exists())
        self.assertIsNone(rgb_replay.replay(self.run_dir, no_preview_pad=True)["preview_pad_mm"])

    def test_pad_arrival_does_not_hide_later_loss_of_confirmation(self):
        with self.log.open("w", newline="") as f:
            f.write(HEADER)
            writer = csv.writer(f)
            for i in range(11):
                t = i/30
                x = .25 if i < 9 else .30
                writer.writerow([10+t, "separated", x, 1.2-2.4*t, .35+4.905*t*(.4-t),
                                 3, 0, 1, "NanoTrack", 1, 50])
        event, = rgb_replay.replay(self.run_dir, self.out, preview_pad_mm=60.)["confirmations"]
        self.assertEqual(event["trace"], [(9, "arrived"), (11, "cancelled")])
        with self.out.open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(not row["early_left_ms"] for row in rows[7:]))
        # Losing the track ends the release itself. Retain that final transition.
        lines = self.log.read_text().splitlines()[:10]
        for row, reason in (("10.30,coasting,,,,3,,1,,,50", "coasting"),
                            ("10.30,separated,.25,.45,.35,3,0,2,YOLO,1,50", "track_changed")):
            self.log.write_text("\n".join([*lines, row]) + "\n")
            event, = rgb_replay.replay(self.run_dir, preview_pad_mm=60.)["confirmations"]
            self.assertEqual(event["trace"], [(9, "arrived"), (11, reason)])

    def test_reject_overwrite_and_corrupt_complete_rows(self):
        original = self.log.read_bytes()
        with self.assertRaises(FileExistsError):
            rgb_replay.replay(self.run_dir, self.log)
        self.assertEqual(self.log.read_bytes(), original)
        for text in ("stamp_s,state\n1,held\n", HEADER + HELD + HELD,
                     HEADER + "1,flight,.23,\n", HEADER + HELD.replace(".25", "nan")):
            self.log.write_text(text)
            with self.assertRaises(ValueError):
                rgb_replay.replay(self.run_dir, self.out)
            self.assertFalse(self.out.exists())


if __name__ == "__main__":
    unittest.main()
