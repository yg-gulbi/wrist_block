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
        self.h.geometry = dict(geometry(), joint_reference=np.zeros(6))
        self.h.geometry["normal"] = np.array([.01, np.sqrt(.9999), 0.])
        self.h.driver = self.robot
        live.FollowDriver.return_value = self.robot

        def create(*args, **kwargs):
            self.control = LiveFollow(*args, **kwargs)
            return self.control

        self.enterContext(patch.object(live, "LiveFollow", side_effect=create))
        self.enterContext(patch.object(live, "FlightPredictor", FlightPredictor))

    def loop(self, samples, keys):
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
        rc = live.observe_live(h.model, h.geometry, h.out, self.robot, block=True, tcp_only=True)
        self.assertEqual(rc, 0)
        self.summary = json.loads((h.data / "summary.json").read_text())
        with (h.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), len(keys))
        self.assertTrue(all(row["live_tcp_only"] == "1" and None not in row.values() for row in rows))
        return rows

    def test_one_armed_throw_and_continued_search_after_measured_stop(self):
        held = fixtures.HELD
        flight = []
        for i in range(12):
            t = i/30-.68
            xyz = [.382, .27-1.13/.68*t, .55-4.905*t*(t+.68)]
            flight.append(dict(held, xyz=xyz, at_hand=False, state="separated"))
        rows = self.loop([held]*13 + flight + [held]*8, [-1]*7 + [ord("r")] + [-1]*24)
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
