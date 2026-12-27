"""L2. Real estimator and block state machine with mocked I/O and keyboard."""

import csv
import json
import unittest
from unittest.mock import Mock, patch

import numpy as np

import test_live_observe as fixtures
from test_live_follow import Robot, POS
import live_observe as live
from follow_demo import geometry
from live_follow import LiveFollow
from rgb_flight import FlightPredictor


class TestLiveTCPFlow(unittest.TestCase):
    def setUp(self):
        self.h = fixtures.TestLiveObserve()
        self.addCleanup(self.h.doCleanups)
        self.h.setUp()
        self.robot = Robot()
        self.robot.ready = Mock(return_value=True)
        self.robot.close = Mock()
        self.h.inputs.at.side_effect = self.robot.at
        self.h.inputs.latest_joints.side_effect = self.robot.latest_joints
        self.h.inputs.joint_ns = fixtures.START + 10_000_000_000
        self.h.inputs.pair_age_ms = 44.
        self.h.inputs.queue_ms = 1.
        self.h.inputs.overwritten = 3
        self.receiver = self.enterContext(patch.object(live, "LatestInputs"))
        self.receiver.return_value.__enter__.return_value = self.h.inputs
        self.h.geometry = dict(geometry(), joint_reference=np.zeros(6))
        self.h.geometry["normal"] = np.array([.01, np.sqrt(.9999), 0.])
        self.h.driver = self.robot
        live.FollowDriver.return_value = self.robot

        def create(*args, **kwargs):
            self.control = LiveFollow(*args, **kwargs)
            return self.control

        self.enterContext(patch.object(live, "LiveFollow", side_effect=create))
        self.enterContext(patch.object(live, "FlightPredictor", FlightPredictor))

    def loop(self, samples, keys, *, auto=False):
        h = self.h
        h.cv.waitKey.side_effect = [*keys, ord("q")]
        seq = iter(samples)
        self.projections = []

        def detect(t, bgr, depth, k):
            search = live.AppleTracker.call_args.kwargs["search"]
            row = dict(next(seq))
            uv = search.project(t, row["track_id"], h.tracker.base_color,
                                (400., 400., 320., 240.), (480, 640))
            if uv is not None:
                row.update(predicted=uv.tolist(), search_model="ballistic")
                self.projections.append((h.tracker.base_color.copy(), uv))
            if self.robot.moving:
                self.robot.finish()
                self.control.started -= .20
            return row

        h.tracker.update.side_effect = detect
        rc = live.observe_live(h.model, h.geometry, h.out, self.robot, block=True, tcp_only=True,
                               auto_arm_once=auto)
        self.assertEqual(rc, 0)
        self.summary = json.loads((h.data / "summary.json").read_text())
        with (h.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(samples))
        self.assertTrue(all(row["live_tcp_only"] == "1" and None not in row.values() for row in rows))
        return rows

    @staticmethod
    def arc(start_index=None):
        held = fixtures.HELD
        flight = []
        for i in range(12):
            # Match the estimator's exposure time grid, including the rounding
            # of large epoch timestamps when represented as float seconds.
            if start_index is None:
                t = i/30-.68
            else:
                start = fixtures.START + start_index*33_333_333
                t = (start+i*33_333_333)/1e9 - start/1e9 - .68
            xyz = [.382, .27-1.13/.68*t, .55-4.905*t*(t+.68)]
            flight.append(dict(held, xyz=xyz, at_hand=False, state="separated"))
        return flight

    def test_one_armed_throw_and_continued_search_after_measured_stop(self):
        held = fixtures.HELD
        samples = [held]*13 + self.arc() + [held]*8
        rows = self.loop(samples, [-1]*7 + [ord("r")] + [-1]*(len(samples)-8))
        self.assertTrue(all(row["live_status"] == "disarmed" for row in rows[:7]))
        self.assertEqual(rows[12]["live_status"], "holding")
        (target, block), = self.robot.moves
        self.assertTrue(block)
        np.testing.assert_allclose(target, POS + [2., 0., 0., 0., 0., 0.], atol=.001)
        self.assertEqual(self.summary["dispatch_count"], 1)
        self.assertEqual(self.summary["outcome"], "closed")
        self.assertEqual(rows[20]["live_status"], "blocking")
        self.assertEqual(rows[21]["live_status"], "aligned")
        self.assertTrue(all(r["live_armed"] == "0" for r in rows[21:]))
        self.assertEqual(rows[22]["search_model"], "ballistic")
        self.assertGreater(self.summary["ballistic_search_frames"], 2)
        np.testing.assert_allclose(self.projections[-1][0][:3, 3] - self.projections[0][0][:3, 3],
                                   [.002, 0., 0.], atol=1e-6)

    def test_space_and_bad_acquisition_require_a_new_key(self):
        lost = dict(fixtures.HELD, xyz=None)
        rows = self.loop([fixtures.HELD, lost] + [fixtures.HELD]*9, [ord("R"), -1, -1, 32]+[-1]*7)
        self.assertEqual(rows[0]["live_status"], "acquiring")
        self.assertTrue(all(r["live_armed"] == "0" and r["auto_wait"] == "0" for r in rows[1:]))
        self.assertEqual(self.robot.moves, [])
        self.assertEqual(self.summary["dispatch_count"], 0)

    def test_auto_wait_one_fast_throw_and_no_second_dispatch_without_key(self):
        held = dict(fixtures.HELD, xyz=[.382, 1.64, .55])
        waiting = dict(held, state="waiting_ball", xyz=None, track_id=None, at_hand=False)
        windup = [dict(held, xyz=[.382, y, .55]) for y in (1.60, 1.50, 1.43)]
        samples = [waiting]*2 + ([held]*6 + windup + self.arc(start_index=11))*2
        rows = self.loop(samples, [-1]*len(samples), auto=True)
        self.assertEqual(rows[0]["auto_wait"], "1")
        self.assertEqual(rows[7]["live_status"], "holding")
        self.assertEqual(rows[9]["live_status"], "throwing")
        self.assertTrue(all(r["dispatch_count"] == "0" for r in rows[:18]))
        self.assertEqual(rows[18]["live_status"], "blocking")
        self.assertEqual(rows[19]["live_status"], "aligned")
        self.assertTrue(all(r["live_armed"] == "0" and r["auto_wait"] == "0" for r in rows[19:]))
        self.assertTrue(self.summary["auto_arm_once"])
        self.assertEqual(self.summary["arming_attempts"], 1)
        self.assertEqual(self.summary["ready_count"], 1)
        self.assertEqual(self.summary["last_stop"], "aligned")
        self.assertEqual(self.summary["dispatch_count"], 1)
        (target, blocking), = self.robot.moves
        self.assertTrue(blocking)
        np.testing.assert_allclose(target, POS + [2., 0., 0., 0., 0., 0.], atol=.001)

    def test_space_cancels_auto_wait_before_acquisition(self):
        samples = [fixtures.HELD]*8 + self.arc()
        rows = self.loop(samples, [32] + [-1]*(len(samples)-1), auto=True)
        self.assertTrue(all(r["live_armed"] == "0" and r["auto_wait"] == "0" for r in rows))
        self.assertEqual(self.summary["last_stop"], "stopped")
        self.assertEqual(self.summary["arming_attempts"], 0)
        self.assertFalse(self.robot.moves)

    def test_lost_during_auto_acquisition_cannot_restart(self):
        held = fixtures.HELD
        samples = [held, dict(held, track_id=9)] + [held]*8 + self.arc()
        rows = self.loop(samples, [-1]*len(samples), auto=True)
        self.assertEqual(rows[1]["live_status"], "lost")
        self.assertTrue(all(r["live_armed"] == "0" and r["auto_wait"] == "0" for r in rows[1:]))
        self.assertEqual(self.summary["last_stop"], "lost")
        self.assertEqual(self.summary["ready_count"], 0)
        self.assertFalse(self.robot.moves)

    def test_stale_first_image_does_not_start_acquisition(self):
        def frame():
            result = self.h.frame()
            if self.h.index == 1:
                self.h.clock.now.return_value.nanoseconds += 50_000_000
            return result

        self.h.inputs.take.side_effect = frame
        rows = self.loop([fixtures.HELD]*7, [-1]*7, auto=True)
        self.assertEqual(rows[0]["live_status"], "stale")
        self.assertEqual(rows[0]["auto_wait"], "1")
        self.assertEqual(rows[6]["live_status"], "holding")
        self.assertEqual(self.summary["arming_attempts"], 1)
        self.assertFalse(self.robot.moves)

    def test_camera_silence_before_acquisition_does_not_consume_attempt(self):
        def frame():
            if self.h.index == 1:
                self.h.index += 4
                self.h.wall += .14
                return None
            return self.h.frame()

        self.h.inputs.take.side_effect = frame
        waiting = dict(fixtures.HELD, state="waiting_ball", track_id=None, xyz=None)
        rows = self.loop([waiting]+[fixtures.HELD]*7, [-1]*9, auto=True)
        self.assertEqual(rows[1]["live_status"], "stale")
        self.assertEqual(rows[1]["auto_wait"], "1")
        self.assertEqual(rows[2]["live_status"], "acquiring")
        self.assertEqual(rows[-1]["live_status"], "holding")
        self.assertEqual(self.summary["arming_attempts"], 1)
        self.assertFalse(self.robot.moves)

    def test_invalidate_pending_overlay_on_arm_change_and_tracking_loss(self):
        overlay = self.enterContext(patch.object(live, "LatestOverlay")).return_value
        overlay.skipped = 0
        lost = dict(fixtures.HELD, xyz=None)
        rows = self.loop([fixtures.HELD]*6+[lost], [-1]*7, auto=True)
        self.assertEqual(rows[-1]["live_status"], "outside_view")
        self.assertEqual(overlay.invalidate.call_count, 3)  # acquiring, holding, lost
        overlay.close.assert_called_once()
        self.assertFalse(self.robot.moves)

    def test_worker_owns_sensor_node_and_short_delay_needs_new_held_evidence(self):
        def frame():
            result = self.h.frame()
            if self.h.index in (8, 9):
                self.h.clock.now.return_value.nanoseconds += 58_000_000
            return result

        self.h.inputs.take.side_effect = frame
        rows = self.loop([fixtures.HELD]*16, [-1]*16, auto=True)
        self.h.ros.spin_once.assert_not_called()
        self.receiver.return_value.__exit__.assert_called_once()
        self.assertEqual(rows[5]["live_status"], "holding")
        self.assertEqual(rows[7]["decision_stage"], "input")
        self.assertEqual(float(rows[7]["decision_age_ms"]), 113.)
        self.assertTrue(all(r["live_status"] == "rechecking" and r["live_armed"] == "0"
                            for r in rows[7:14]))
        self.assertEqual(rows[14]["live_status"], "holding")
        self.assertEqual(self.summary["arming_attempts"], 1)
        self.assertEqual(self.summary["held_recoveries"], 1)
        self.assertEqual(self.summary["overwritten"], 3)
        self.assertEqual(self.summary["latency_ms"]["pair"]["p50"], 44.)
        self.assertEqual(float(rows[5]["queue_ms"]), 1.)
        self.assertIsNone(self.summary["last_stop"])
        self.assertFalse(self.robot.moves)

    def test_stop_during_recheck_cannot_resume_or_dispatch(self):
        def frame():
            result = self.h.frame()
            if self.h.index == 7:
                self.h.clock.now.return_value.nanoseconds += 52_000_000
            return result

        self.h.inputs.take.side_effect = frame
        samples = [fixtures.HELD]*16 + self.arc()
        rows = self.loop(samples, [-1]*7 + [32] + [-1]*(len(samples)-8), auto=True)
        self.assertEqual(rows[6]["live_status"], "rechecking")
        self.assertTrue(all(r["live_armed"] == "0" and r["auto_wait"] == "0" for r in rows[7:]))
        self.assertEqual(self.summary["last_stop"], "stopped")
        self.assertEqual(self.summary["held_recoveries"], 0)
        self.assertFalse(self.robot.moves)
