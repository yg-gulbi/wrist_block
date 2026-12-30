"""S1/S2. Single automatic acquisition with a fake clock and robot."""

import unittest

import numpy as np

from test_live_follow import HELD, RELEASED, Robot, geometry
from live_follow import LiveFollow


PENDING = dict(HELD, at_hand=False, pose_checked=False, hand_pending=True)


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

    # AS-05. The wrist of a recent exposure is still being computed.

    def ready(self):
        for i in range(6):
            state = self.frame(enable=i == 0, age=30)
        self.assertEqual(state, "holding")

    def test_pending_hand_restarts_the_six_samples_before_ready(self):
        self.frame(enable=True, age=30)
        for _ in range(3):
            self.assertEqual(self.frame(age=30), "acquiring")
        self.assertEqual(self.frame(PENDING, age=30), "acquiring")
        self.assertFalse(self.c.samples)
        self.assertEqual([self.frame(age=30) for _ in range(6)], ["acquiring"]*5+["holding"])

    def test_pending_hand_during_recheck_needs_six_new_samples(self):
        self.ready()
        self.assertEqual(self.frame(age=110), "rechecking")
        self.assertEqual(self.frame(PENDING, age=30), "acquiring")
        self.assertIsNone(self.c.anchor)
        self.assertEqual([self.frame(age=30) for _ in range(6)], ["acquiring"]*5+["holding"])

    def test_pending_after_ready_keeps_identity_for_350ms_without_a_move(self):
        self.ready()
        for i in range(1, 11):
            self.assertEqual(self.frame(dict(PENDING, xyz=[.32, 1.4-.06*i, .55]), age=30), "throwing")
            self.assertTrue(self.c.armed)
        self.assertEqual(self.frame(dict(PENDING, xyz=[.32, .74, .55]), age=30), "throwing")
        self.assertEqual(self.frame(dict(PENDING, xyz=[.32, .68, .55]), age=30), "lost")
        self.assertFalse(self.c.armed)
        self.assertEqual(self.frame(), "disarmed")

    def test_returning_evidence_renews_and_separation_releases(self):
        self.ready()
        for _ in range(3):
            for _ in range(8):
                self.assertEqual(self.frame(PENDING, age=30), "throwing")
            self.assertEqual(self.frame(age=30), "holding")
        self.assertEqual(self.frame(PENDING, age=30), "throwing")
        self.assertEqual(self.frame(dict(RELEASED, xyz=[.32, 1.35, .55]), age=30), "released")
        self.assertTrue(self.c.armed)
        # A pending hand cannot reopen a released throw.
        self.assertEqual(self.frame(PENDING, age=30), "lost")

    def test_pending_rejects_jumps_identity_view_and_long_depth_gaps(self):
        far = dict(PENDING, xyz=[.32, .9, .55])
        for sample, state in ((far, "lost"), (dict(PENDING, track_id=3), "lost"),
                              (dict(PENDING, in_view=False), "outside_view"),
                              (dict(PENDING, source="template"), "lost")):
            with self.subTest(sample=sample):
                self.ready()
                self.assertEqual(self.frame(sample, age=30), state)
                self.assertFalse(self.c.armed)
        missing = dict(PENDING, xyz=None, in_view=None)
        self.ready()
        self.assertEqual([self.frame(missing, age=30) for _ in range(3)], ["depth_gap"]*2+["lost"])
        self.ready()
        self.assertEqual([self.frame(s, age=30) for s in (missing, PENDING, missing, HELD)],
                         ["depth_gap", "throwing", "depth_gap", "holding"])

    def test_pending_never_arms_and_is_lost_in_manual_mode(self):
        self.assertEqual(self.frame(PENDING, age=30), "disarmed")
        self.ready()
        self.c.throw_transition = False
        self.assertEqual(self.frame(PENDING, age=30), "lost")
