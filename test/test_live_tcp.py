"""L1. Hardware state machine with an in-memory driver, no ROS or robot."""

import unittest
from unittest.mock import Mock

import numpy as np

from test_live_follow import Robot, HELD, RELEASED, POS
from follow_demo import geometry
from live_follow import LiveFollow, BLOCK
from rgb_flight import FlightPredictor


class LiveTCP(unittest.TestCase):
    def setUp(self):
        self.now = 1_798_354_919_000_000_000
        self.robot = Robot()
        self.robot.ready = Mock(return_value=True)
        # The measured camera pose and contact convention are separate.
        self.g = dict(geometry(), joint_reference=np.zeros((6, 1)),
                      normal=np.array([.01, np.sqrt(.9999), 0.]))
        self.c = self.create(self.g)
        self.addCleanup(self.c.close)
        self.predictor = FlightPredictor(dict(self.g, face=self.c.face, normal=self.c.normal))

    def create(self, g):
        return LiveFollow(g, self.robot, self.robot, self.robot, lambda: self.now,
                          block=True, tcp_only=True)

    def frame(self, sample=HELD, *, enable=False, fit=None):
        self.now += 33_333_333
        stamp = self.now-30_000_000
        if fit is None:
            fit = self.predictor.update(stamp/1e9, sample, 30.)
        return self.c.update(stamp, sample, fit, enable=enable)

    def arm(self):
        for i in range(6):
            state = self.frame(enable=i == 0)
        self.assertEqual(state["status"], "holding")
        self.assertTrue(state["armed"])

    def flight(self, *, dx=.002, duration=.68, frames=8):
        for i in range(frames):
            t = i/30-duration
            point = [.38+dx, .27-1.13/duration*t, .55-4.905*t*(t+duration)]
            state = self.frame(dict(RELEASED, xyz=point))
        return state

    def test_check_mount_before_switching_to_fixed_y(self):
        for change in (dict(face=[.38, .24, .55]), dict(normal=[1., 0., 0.])):
            with self.assertRaisesRegex(RuntimeError, "verified"):
                self.create(dict(self.g, **change))
        np.testing.assert_array_equal(self.c.normal, [0., 1., 0.])
        self.assertEqual(self.g["normal"][0], .01)
        self.assertEqual(self.c.face[1], POS[1]*.001)
        with self.assertRaisesRegex(RuntimeError, "fixed-Y"):
            self.c._command(self.now, self.c.tcp.copy())

    def test_hold_and_early_are_stationary_then_one_line_and_verified_stop(self):
        self.arm()
        for i in range(12):
            state = self.frame(dict(HELD, xyz=[.32+.012*i, 1.4, .55+.01*i]))
            self.assertEqual(state["status"], "holding")
        self.assertEqual(self.flight(frames=7)["status"], "released")
        self.assertEqual(self.robot.moves, [])
        target = np.array([.382, .23, .553])
        fit = dict(status="confirmed", target=target, contact_s=self.now*1e-9+.55,
                   inside_tcp=True, ballistic=True)
        state = self.frame(RELEASED, fit=fit)
        self.assertEqual(state["status"], "blocking")
        self.assertLessEqual(state["need_ms"], state["left_ms"])
        self.robot.ready.assert_called_once()
        (cmd, block), = self.robot.moves
        self.assertTrue(block)
        np.testing.assert_allclose(cmd, POS+[2, 0, 3, 0, 0, 0])
        self.robot.finish()
        self.c.started -= .22
        state = self.frame(RELEASED, fit=fit)
        self.assertEqual(state["status"], "aligned")
        self.assertFalse(state["armed"])
        self.assertEqual(self.robot.stops, 0)
        for _ in range(8):
            self.frame()
        self.flight()
        self.assertEqual(self.c.dispatch_count, 1)
        self.assertEqual(len(self.robot.moves), 1)

    def test_track_through_quintic_motion_and_arrive_before_contact(self):
        self.c.throw_transition = True
        self.arm()
        self.assertEqual(self.flight()["status"], "blocking")
        contact = self.c.contact
        (goal, _), = self.robot.moves
        duration = self.robot.profiles[0].duration_s
        self.assertGreater(duration, BLOCK.move_time(.002))
        for i in range(8, 19):
            s = min(1., (i-7)/30/duration)
            self.robot.q = (goal-POS)*.001*(10*s**3-15*s**4+6*s**5)
            if s >= 1:
                self.robot.finish()
            self.c.started -= 1/30
            t = i/30-.68
            point = [.382, .27-1.13/.68*t, .55-4.905*t*(t+.68)]
            state = self.frame(dict(RELEASED, xyz=point))
            if s >= 1:
                break
            self.assertEqual(state["status"], "blocking")
        self.assertEqual(state["status"], "aligned")
        self.assertFalse(state["armed"])
        self.assertGreater(contact-self.now*1e-9, BLOCK.reserve_s)
        self.assertEqual((len(self.robot.moves), self.robot.stops), (1, 0))

    def test_lost_or_deviating_ball_stops_command_and_never_chases(self):
        for change in ("lost", "drift", "time"):
            self.arm()
            self.assertEqual(self.flight()["status"], "blocking")
            n = self.c.dispatch_count
            if change == "lost":
                state = self.frame(dict(RELEASED, xyz=None))
            else:
                fit = dict(status="confirmed", target=[.389 if change == "drift" else .382, .23, .55],
                           contact_s=self.c.contact+(.006 if change == "time" else 0.),
                           inside_tcp=True, ballistic=True)
                state = self.frame(RELEASED, fit=fit)
            self.assertFalse(state["armed"])
            self.assertEqual(self.robot.stops, n)
            self.assertEqual(len(self.robot.moves), n)

    def test_time_distance_and_actuator_limits(self):
        self.assertEqual((BLOCK.max_travel_m, BLOCK.max_speed_mps, BLOCK.max_accel_mps2,
                          BLOCK.reserve_s), (.01, .05, .25, .1))
        self.arm()
        self.assertEqual(self.flight(duration=.30)["status"], "too_late")
        self.arm()
        fit = dict(status="confirmed", target=[.391, .23, .55], contact_s=self.now*1e-9+.90,
                   inside_tcp=True, ballistic=True)
        self.assertEqual(self.frame(RELEASED, fit=fit)["status"], "outside_tcp")
        self.assertFalse(self.robot.moves)

    def test_last_ready_and_age_checks(self):
        self.arm()
        self.robot.ready.return_value = False
        with self.assertRaisesRegex(RuntimeError, "no longer ready"):
            self.flight()
        self.assertFalse(self.robot.moves)
        self.c.disarm()
        self.arm()
        def slow():
            self.now += 71_000_000
            return True
        self.robot.ready.side_effect = slow
        self.assertEqual(self.flight()["status"], "stale")
        self.assertFalse(self.robot.moves)

    def test_endpoint_error_keeps_stop_guard_until_cleanup(self):
        self.arm()
        self.flight()
        self.robot.finish()
        self.c.started -= .2
        self.robot.snapshot = Mock(side_effect=RuntimeError("unknown endpoint"))
        fit = dict(status="confirmed", target=[.382, .23, .55], contact_s=self.c.contact,
                   inside_tcp=True, ballistic=True)
        with self.assertRaisesRegex(RuntimeError, "unknown endpoint"):
            self.frame(RELEASED, fit=fit)
        self.doCleanups()
        self.assertEqual(self.robot.stops, 1)

    def test_throw_transition_requires_fixed_y_and_an_established_track(self):
        with self.assertRaisesRegex(ValueError, "fixed-Y"):
            LiveFollow(self.g, self.robot, self.robot, self.robot, lambda: self.now,
                       block=True, throw_transition=True)
        self.c.throw_transition = True
        self.frame(enable=True)
        self.assertEqual(self.frame(dict(HELD, xyz=None))["status"], "outside_view")
        self.arm()
        self.assertEqual(self.frame(dict(HELD, xyz=[.32, 1.30, .55]))["status"], "lost")
        self.assertFalse(self.robot.moves)

    def test_two_missing_depths_then_measured_approach_before_flight(self):
        self.c.throw_transition = True
        self.arm()
        for y in (1.37, 1.33):
            self.frame(dict(HELD, xyz=[.32, y, .55]))
        missing = dict(HELD, xyz=None, in_view=None, apple=(0, 0, 20, 20, .9))
        for _ in range(2):
            self.assertEqual(self.frame(missing)["status"], "depth_gap")
        self.assertEqual(self.c.samples[-1][1], 1.33)
        for y in (1.13, 1.03):
            self.assertEqual(self.frame(dict(HELD, xyz=[.32, y, .55]))["status"], "throwing")
        self.assertFalse(self.robot.moves)
        # A real separated sample is needed to enter the flight state.
        state = self.frame(dict(RELEASED, xyz=[.32, .93, .55]))
        self.assertEqual(state["status"], "released")
        self.assertFalse(self.robot.moves)

    def test_fast_release_only_enters_flight_after_a_consistent_approach(self):
        self.c.throw_transition = True
        self.arm()
        for y in (1.37, 1.27, 1.17):
            state = self.frame(dict(HELD, xyz=[.32, y, .55]))
        self.assertEqual(state["status"], "throwing")
        self.assertFalse(self.robot.moves)
        self.assertEqual(self.frame(dict(RELEASED, xyz=[.32, 1.07, .55]))["status"], "released")
        self.assertEqual(self.frame(dict(RELEASED, xyz=None))["status"], "outside_view")
        self.assertFalse(self.robot.moves)

    def test_throws_up_to_ten_metres_per_second_stay_ready_at_60_hz(self):
        """Depth noise on a 17 ms step must not look like a jump. It was 4 mm at 1.5 m in the recorded runs."""
        self.c.throw_transition = True
        noise = np.random.default_rng(1)
        for speed in (3.3, 3.9, 6., 8., 10.)*8:
            for pending in (0, 3):  # Immediate hand evidence, or three images late.
                for i in range(6):
                    state = self.frame(dict(HELD, xyz=[.32, 2.2, .55]), enable=i == 0, fit=dict(status="idle"))
                self.assertEqual(state["status"], "holding")
                t, left, late = 0., False, pending
                while not left:
                    t += 1/60
                    y = 2.2-.5*speed/.16*min(t, .16)**2-speed*max(0., t-.16)
                    sample = dict(HELD, xyz=[.32, y+noise.normal(0, .004), .55])
                    if speed*(t-.16) > .25:  # The apple is clear of the hand.
                        left = late == 0
                        sample.update(dict(state="separated", at_hand=False) if left else
                                      dict(at_hand=False, pose_checked=False, hand_pending=True))
                        late -= 1
                    self.now += 16_666_667-33_333_333  # frame() adds the 30 Hz interval.
                    state = self.frame(sample, fit=dict(status="idle"))
                    self.assertTrue(state["armed"], (speed, pending, round(t, 3), state["status"]))
                self.assertEqual(state["status"], "released")
                self.c.disarm()
        # At 2 m the noise is 8 mm. One 4 mm step in between is still the start of a throw.
        self.arm()
        for y in (1.381, 1.377, 1.322, 1.244):
            self.now += 16_666_667-33_333_333
            state = self.frame(dict(HELD, xyz=[.32, y, .55]), fit=dict(status="idle"))
        self.assertEqual(state["status"], "throwing")
        self.assertFalse(self.robot.moves)

    def test_throw_must_remain_bounded_and_cannot_move_on_incomplete_depth(self):
        self.c.throw_transition = True
        gap = dict(HELD, xyz=None, in_view=None, apple=(0, 0, 20, 20, .9))
        for invalid in ([gap]*3, [gap, dict(RELEASED, xyz=[.32, 1.27, .55])],
                        [gap, dict(HELD, xyz=[.32, 1.24, .55]), RELEASED],
                        [dict(gap, track_id=8)], [dict(gap, apple=None)], [dict(gap, pose_checked=False)],
                        [dict(HELD, xyz=[.32, .94, .55])], [dict(HELD, xyz=[.42, 1.36, .55])],
                        [dict(HELD, xyz=[.32, 1.27, .55]), dict(HELD, xyz=[.32, 1.30, .55])]):
            self.arm()
            self.frame(dict(HELD, xyz=[.32, 1.37, .55]))
            for sample in invalid:
                state = self.frame(sample)
            self.assertFalse(state["armed"], invalid)
            self.assertFalse(self.robot.moves)

    def test_manual_tcp_keeps_held_step_limit_and_auto_stops_on_moving_gap(self):
        self.arm()
        self.frame(dict(HELD, xyz=[.32, 1.37, .55]))
        self.assertEqual(self.frame(dict(HELD, xyz=[.32, 1.27, .55]))["status"], "lost")
        self.c.throw_transition = True
        self.arm()
        self.assertEqual(self.flight()["status"], "blocking")
        self.assertFalse(self.frame(dict(HELD, xyz=None, apple=(0, 0, 20, 20, .9)))["armed"])
        self.assertEqual(self.robot.stops, 1)

    def test_sustained_hand_motion_times_out_before_release(self):
        self.c.throw_transition = True
        self.arm()
        self.frame(dict(HELD, xyz=[.32, 1.37, .55]))
        for i in range(12):
            state = self.frame(dict(HELD, xyz=[.32, 1.27-.024*i, .55]))
            self.assertEqual(state["status"], "throwing" if i < 11 else "cancelled")
        self.assertFalse(state["armed"])
        self.assertFalse(self.robot.moves)

    def delayed(self, sample=HELD, age_ms=108, dt_ns=33_333_333):
        stamp = self.c.last_stamp + dt_ns
        self.now = stamp + age_ms*1_000_000
        return self.c.update(stamp, sample, dict(status="idle"))

    def test_recover_same_held_id_only_after_six_fresh_points(self):
        self.c.throw_transition = True
        self.arm()
        self.assertEqual(self.delayed()["status"], "rechecking")
        self.assertIsNone(self.c.anchor)
        for i in range(6):
            state = self.delayed(age_ms=80)
            self.assertEqual(state["status"], "holding" if i == 5 else "rechecking")
        self.assertFalse(self.robot.moves)
        self.assertIsNotNone(self.c.anchor)

    def test_stale_after_feedback_is_recorded_without_appending_to_held(self):
        self.c.throw_transition = True
        self.arm()
        original = self.c._feedback
        def slow():
            original()
            self.now += 7_412_000
        self.c._feedback = slow
        state = self.delayed(age_ms=98)
        self.assertEqual(state["status"], "rechecking")
        self.assertEqual(self.c.tcp_decision_stage, "feedback")
        self.assertAlmostEqual(self.c.tcp_decision_age_ms, 105.412)
        self.assertFalse(self.c.samples)
        self.assertFalse(self.robot.moves)

    def test_recheck_fails_closed_on_release_loss_gap_or_reversal(self):
        self.c.throw_transition = True
        for sample in (RELEASED, dict(HELD, xyz=None), dict(HELD, xyz=[.72, 1.4, .55]),
                       dict(HELD, track_id=7), dict(HELD, at_hand=False),
                       dict(HELD, state="coasting"), dict(HELD, pose_checked=False)):
            self.arm()
            self.assertEqual(self.delayed()["status"], "rechecking")
            self.assertFalse(self.delayed(sample, 80)["armed"])
        self.arm()
        self.assertFalse(self.delayed(age_ms=151)["armed"])
        self.frame()  # First ordinary image still has a long exposure gap.
        self.arm()
        self.assertFalse(self.delayed(age_ms=80, dt_ns=160_000_000)["armed"])
        self.arm()
        for _ in range(8):
            state = self.delayed()
        self.assertFalse(state["armed"])
        self.assertFalse(self.robot.moves)

    def test_no_stale_retry_during_flight_or_motion_and_manual_mode(self):
        self.arm()
        self.assertEqual(self.delayed()["status"], "stale")
        self.c.throw_transition = True
        self.frame()
        self.arm()
        self.assertEqual(self.flight(frames=3)["status"], "released")
        self.assertFalse(self.delayed()["armed"])
        self.frame()
        self.arm()
        self.assertEqual(self.flight()["status"], "blocking")
        self.assertEqual(self.delayed()["status"], "stale")
        self.assertEqual(self.robot.stops, 1)
        self.assertEqual(len(self.robot.moves), 1)
