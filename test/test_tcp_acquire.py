"""S1/S2. Single automatic acquisition with a fake clock and robot."""

import unittest

import numpy as np

from test_live_follow import HELD, RELEASED, Robot, geometry
from live_follow import LiveFollow


class TCPAcquire(unittest.TestCase):
    def setUp(self):
        self.robot = Robot()
        self.stamp = 1_000_000_000
        g = dict(geometry(), joint_reference=np.zeros((6, 1)))
        self.c = LiveFollow(g, self.robot, self.robot, self.robot, lambda: self.now,
                            block=True, tcp_only=True, throw_transition=True)
        self.addCleanup(self.c.close)

    def tearDown(self):
        self.assertEqual(self.robot.moves, [])
        self.assertEqual(self.c.dispatch_count, 0)

    def frame(self, sample=HELD, *, enable=False, age=95, feedback=2, dt=33.3584):
        self.stamp += round(dt*1e6)
        self.now = self.stamp + round(age*1e6)

        def drain():
            self.now += round(feedback*1e6)

        self.c.drain = drain
        return self.c.update(self.stamp, sample, dict(status="idle"), enable=enable)["status"]

    def six_fresh(self):
        for i in range(6):
            self.assertIsNone(self.c.anchor)
            self.assertEqual(self.frame(), "holding" if i == 5 else "rechecking")
            self.assertEqual(len(self.c.samples), i+1)
        self.assertIsNotNone(self.c.anchor)
        self.assertIsNone(self.c.recheck_point)

    def test_two_samples_then_six_delays_then_six_fresh(self):
        # step123-ff258pe3 rows 140-153. Model row 144 with full control time.
        self.assertEqual(self.frame(enable=True), "acquiring")
        start = self.stamp
        self.assertEqual(self.frame(), "acquiring")
        self.assertEqual(self.frame(age=99.472, feedback=4.393211), "rechecking")
        self.assertEqual(self.c.tcp_decision_stage, "feedback")
        self.assertAlmostEqual(self.c.tcp_decision_age_ms, 103.865211)
        for age in (100.719, 98.731, 102.329, 100.565, 100.466):
            self.assertEqual(self.frame(age=age, feedback=4.321), "rechecking")
            self.assertTrue(self.c.armed)
            self.assertEqual(self.c.enabled_at, start)
            self.assertFalse(self.c.samples)
        self.six_fresh()

    def test_first_candidate_late_only_after_feedback(self):
        self.assertEqual(self.frame(enable=True, age=99), "rechecking")
        self.assertTrue(self.c.armed)
        self.assertFalse(self.c.samples)
        self.six_fresh()

    def test_never_begin_on_old_input_or_without_enable(self):
        for kwargs in (dict(enable=True, age=101), dict(enable=True, age=99, feedback=52),
                       dict(enable=True, dt=120), dict(age=99)):
            self.frame(**kwargs)
            self.assertFalse(self.c.armed)
            self.assertIsNone(self.c.recheck_point)

    def test_only_delays_expire_250ms_after_last_good_point(self):
        self.frame(enable=True)
        for _ in range(5):
            self.assertEqual(self.frame(age=110, dt=50), "rechecking")
        self.assertEqual(self.frame(age=110, dt=1), "stale")
        self.assertFalse(self.c.armed)
        self.assertEqual(self.frame(), "disarmed")

    def test_intermittent_delays_never_renew_initial_two_seconds(self):
        for age in (95, 110):
            self.frame(enable=True)
            start = self.stamp
            for i in range(1, 21):
                self.frame(dt=100, age=110 if i % 3 == 0 else 95)
                self.assertEqual(self.c.enabled_at, start)
                self.assertTrue(self.c.armed)
            self.frame(dt=1, age=age)
            self.assertFalse(self.c.armed)
            self.assertEqual(self.frame(), "disarmed")

    def test_stop_latches_and_rejects_late_or_fresh_reentry(self):
        self.frame(enable=True)
        self.assertEqual(self.frame(age=103), "rechecking")
        self.c.disarm()  # SPACE
        self.assertFalse(self.c.armed)
        self.assertEqual(self.frame(age=103), "stale")
        for _ in range(6):
            self.assertEqual(self.frame(), "disarmed")

    def test_invalid_continuity_in_acquisition_or_recheck(self):
        for sample in (RELEASED, dict(HELD, track_id=3), dict(HELD, at_hand=False),
                       dict(HELD, pose_checked=False), dict(HELD, in_view=False),
                       dict(HELD, xyz=None), dict(HELD, xyz=[.43, 1.4, .55]),
                       dict(HELD, source="prediction")):
            for recheck, age in ((False, 110), (True, 110), (True, 95)):
                with self.subTest(sample=sample, recheck=recheck, age=age):
                    self.assertEqual(self.frame(enable=True), "acquiring")
                    if recheck:
                        self.assertEqual(self.frame(age=110), "rechecking")
                    self.frame(sample, age=age)
                    self.assertFalse(self.c.armed)
                    self.assertEqual(self.frame(), "disarmed")

    def test_clock_and_age_limits(self):
        for kwargs in (dict(dt=0), dict(dt=-1), dict(dt=151), dict(age=-1), dict(age=151)):
            self.assertEqual(self.frame(enable=True), "acquiring")
            self.assertEqual(self.frame(**kwargs), "stale")
            self.assertFalse(self.c.armed)

    def test_manual_mode_does_not_recheck(self):
        self.c.throw_transition = False
        self.assertEqual(self.frame(enable=True), "acquiring")
        self.assertEqual(self.frame(age=103), "stale")
        self.assertFalse(self.c.armed)
