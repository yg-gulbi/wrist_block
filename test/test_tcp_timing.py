"""S1/S2. Independent timing checks and the actual MoveLine message without ROS."""

from pathlib import Path
import sys
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from live_follow import BLOCK
from tcp_timing import BlockProfile, block_profile
from test_live_follow import HELD, POS, RELEASED
import test_live_tcp
import test_follow_driver


class Timing(unittest.TestCase):
    def test_tighter_budget_increases_both_parameters_within_caps(self):
        for mm in (1.1, 2., 5., 10.):
            distance = mm*.001
            previous = None
            fastest = BLOCK.move_time(distance)
            limit = fastest + BLOCK.reserve_s + 1/30
            self.assertIsNone(block_profile(distance, limit-1e-6, BLOCK))
            for left in (.99, .8, .65, limit+1e-6):
                profile = block_profile(distance, left, BLOCK)
                self.assertLessEqual(profile.duration_s+BLOCK.reserve_s+1/30, left)
                self.assertGreaterEqual(profile.duration_s, fastest)
                self.assertTrue(0 < profile.speed_mm_s <= 50.)
                self.assertTrue(0 < profile.accel_mm_s2 <= 250.)
                # Sample the independent analytic first and second derivatives.
                t = np.linspace(0., 1., 501)
                speed = mm * 30*t*t*(1-t)**2 / profile.duration_s
                accel = mm * 60*t*(1-t)*(1-2*t) / profile.duration_s**2
                self.assertAlmostEqual(np.max(speed), profile.speed_mm_s)
                self.assertAlmostEqual(np.max(abs(accel)), profile.accel_mm_s2, delta=.01)
                if previous is not None:
                    self.assertLess(profile.duration_s, previous.duration_s)
                    self.assertGreater(profile.speed_mm_s, previous.speed_mm_s)
                    self.assertGreater(profile.accel_mm_s2, previous.accel_mm_s2)
                previous = profile

    def test_invalid_deadline_or_distance(self):
        for d in (-1., 0., .0101, np.nan, np.inf):
            self.assertIsNone(block_profile(d, .7, BLOCK))
        for t in (-1., 0., .09, .1, .2, 1.1, np.nan, np.inf):
            self.assertIsNone(block_profile(.002, t, BLOCK))

    def test_settling_requires_time_for_the_next_observation(self):
        self.assertIsNone(block_profile(.002, .330, BLOCK))
        self.assertIsNotNone(block_profile(.002, .350, BLOCK))
        self.assertIsNone(block_profile(.002, .350, BLOCK, feedback_s=.050))
        for invalid in (0., -.1, np.nan, np.inf, .101):
            self.assertIsNone(block_profile(.002, .6, BLOCK, feedback_s=invalid))

    def test_late_measured_arrival_cannot_report_alignment(self):
        fx = self.plant()
        fx.arm()
        fx.flight()
        fx.robot.finish()
        fx.c.started -= .32
        fx.now = int((fx.c.contact-.125)*1e9)
        stamp = fx.now - 30_000_000
        fx.c.last_stamp = stamp
        fit = dict(status="confirmed", target=[.382, .23, .55], contact_s=fx.c.contact,
                   inside_tcp=True, ballistic=True)
        self.assertEqual(fx.frame(RELEASED, fit=fit)["status"], "cancelled")
        self.assertEqual(fx.robot.stops, 1)

    def test_idle_query_must_not_consume_stop_margin(self):
        fx = self.plant()
        fx.arm()
        fx.flight()
        fx.now = int((fx.c.contact-.145)*1e9)
        fx.c.last_stamp = fx.now-30_000_000
        def delayed_idle():
            fx.now += 20_000_000
            return False
        fx.robot.idle = delayed_idle
        fit = dict(status="confirmed", target=[.382, .23, .55], contact_s=fx.c.contact,
                   inside_tcp=True, ballistic=True)
        self.assertEqual(fx.frame(RELEASED, fit=fit)["status"], "cancelled")
        self.assertEqual(fx.robot.stops, 1)

    def test_profile_in_driver_service_and_invalid_rejection(self):
        fx = test_follow_driver.TestFollowDriver()
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        profile = block_profile(.002, .52, BLOCK)
        for bad in (BlockProfile(.5, 51., 100.), BlockProfile(.5, 20., 251.),
                    BlockProfile(.5, np.nan, 20.), BlockProfile(0., 10., 20.),
                    BlockProfile(.5, 10., -1.), object()):
            with self.assertRaises(ValueError):
                fx.robot.move(POS, block=True, profile=bad)
        with self.assertRaises(ValueError):
            fx.robot.move(POS, profile=profile)
        fx.clients["MoveLine"].call_async.assert_not_called()
        fx.robot.move(POS, block=True, profile=profile)
        req = fx.request("MoveLine")
        self.assertEqual(req["vel"], [profile.speed_mm_s, 5.])
        self.assertEqual(req["acc"], [profile.accel_mm_s2, 20.])
        self.assertEqual((req["time"], req["radius"], req["sync_type"]), (0., 0., 1))

    def plant(self):
        fx = test_live_tcp.LiveTCP()
        self.addCleanup(fx.doCleanups)
        fx.setUp()
        fx.c.throw_transition = True
        return fx

    def test_late_preflight_recomputes_deadline_or_rejects(self):
        for remaining, delay in ((.52, .0), (.52, .040), (.33, .040), (.52, .075)):
            fx = self.plant()
            fx.arm()
            def ready():
                fx.now += round(delay*1e9)
                return True
            fx.robot.ready.side_effect = ready
            fit = dict(status="confirmed", target=[.382, .23, .55], inside_tcp=True,
                       ballistic=True, contact_s=fx.now*1e-9+1/30+remaining)
            state = fx.frame(RELEASED, fit=fit)
            if remaining == .33 or delay > .07:
                self.assertEqual(state["status"], "stale" if delay > .07 else "too_late")
                self.assertFalse(fx.robot.moves)
                continue
            self.assertEqual(state["status"], "blocking")
            p, = fx.robot.profiles
            expected = block_profile(.002, remaining-delay, BLOCK)
            self.assertAlmostEqual(p.speed_mm_s, expected.speed_mm_s, delta=.001)
            self.assertAlmostEqual(state["need_ms"], p.duration_s*1000+100+fx.c.feedback_s*1000)
            self.assertLessEqual(state["need_ms"], state["left_ms"])
            fx.c.disarm()

    def test_fk_reuse_requires_matching_current_feedback_and_this_exposure(self):
        fx = self.plant()
        fx.c.arm = Mock(wraps=fx.robot)
        fx.c.arm.lower, fx.c.arm.upper = fx.robot.lower, fx.robot.upper
        fx.c.arm.fk = fx.robot.fk
        fx.robot.fk = Mock(wraps=fx.robot.fk)
        for difference, timestamp_delta, expected in ((0., 0, True), (1e-8, 0, False), (0., -1, False)):
            fx.robot.q[0] = 0.
            stamp = fx.now + 33_333_333 - 30_000_000
            fx.c.camera(stamp+timestamp_delta)
            fx.robot.q[0] = difference
            fx.frame(HELD)
            self.assertEqual(fx.c.same_frame_fk, expected)
            self.assertEqual(fx.robot.fk.call_count, 1 if expected else 2)
            fx.robot.fk.reset_mock()
        fx.frame()
        self.assertFalse(fx.c.same_frame_fk)
        self.assertFalse(fx.robot.moves)
