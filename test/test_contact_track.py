"""Closed loop: thrown apple, moving camera, real estimator and a servo with delay and limits. No ROS or robot."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_live_follow import HELD, POS, Robot
import contact_track
from contact_fit import ContactPredictor, depth_sigma
from contact_track import RADIUS_M, ContactTrack, check_limits, reach, rehearse
from follow_demo import geometry

F, SIZE, DT = 606., (848, 480), 16_666_667
G = np.array([0., 0., -9.81])


class Servo(Robot):
    """Follows the newest goal after a delay, within the commanded speed and acceleration."""

    def __init__(self, delay=.040):
        super().__init__()
        self.delay, self.now = delay, 0
        self.v = np.zeros(3)
        self.goals, self.queue, self.target, self.history = [], [], None, []
        self.ready = Mock(return_value=True)

    def move(self, *args, **kwargs):
        raise AssertionError("No MoveLine while tracking a contact")

    def stream(self, pos, speed, accel):
        self.goals.append((self.now, pos.copy(), speed, accel))
        self.queue.append((self.now+int(self.delay*1e9), pos[:3].copy(), speed, accel))

    def advance(self, to):
        h = .001
        while self.now < to:
            self.now += 1_000_000
            while self.queue and self.queue[0][0] <= self.now:
                self.target = self.queue.pop(0)[1:]
            if self.target is not None:
                goal, speed, accel = self.target
                e = goal-(POS[:3]+1000*self.q[:3])
                d = np.linalg.norm(e)
                want = e/d*min(speed, np.sqrt(2*accel*d)) if d > 1e-6 else np.zeros(3)
                dv = want-self.v
                self.v += dv*min(1., accel*h/max(np.linalg.norm(dv), 1e-9))
                self.q[:3] += self.v*h*.001
            self.history.append((self.now, self.q.copy()))

    def stop(self):
        super().stop()
        self.target, self.queue, self.v = None, [], np.zeros(3)

    def latest_joints(self):
        return self.now, self.q.copy()

    def at(self, stamp):
        return min(self.history, key=lambda x: abs(x[0]-stamp))[1].copy()


class TestContactTrack(unittest.TestCase):
    def setUp(self):
        self.now = 1_798_354_919_000_000_000
        self.random = np.random.default_rng(4)
        self.robot = Servo()
        self.robot.now = self.now-1
        self.robot.history = [(self.now-1, self.robot.q.copy())]
        self.g = dict(geometry(), joint_reference=np.zeros((6, 1)))
        self.g["object"] = dict(self.g["object"], drag_per_s=0.)

    def create(self, speed=450., accel=5000., delay=40.):
        self.c = ContactTrack(self.g, self.robot, self.robot, self.robot, lambda: self.now,
                              speed_mm_s=speed, accel_mm_s2=accel, delay_ms=delay)
        self.addCleanup(self.close, self.c)
        self.predictor = ContactPredictor(dict(self.g, face=self.c.face, normal=self.c.normal))

    @staticmethod
    def close(control):
        if not control.guard.closed and not control.guard.fault:
            control.close()

    def image(self, point, *, enable=False, visible=True, **state):
        self.now += DT
        self.robot.advance(self.now)
        stamp = self.now-30_000_000
        camera = self.c.camera(stamp)
        q = camera[:3, :3].T @ (point-camera[:3, 3])
        r = F*.04/max(q[2], .05)
        uv = F*q[:2]/q[2]+[424., 240.]+self.random.normal(0, 1., 2)
        z = q[2]+self.random.normal(0, .3*depth_sigma(q[2]))
        inside = visible and q[2] > .2 and np.all((uv > r) & (uv < np.array(SIZE)-r))
        row = dict(HELD, apple=(*(uv-r), *(uv+r)), k=(F, F, 424., 240.), image_size=SIZE,
                   xyz=(camera[:3, :3] @ np.r_[(uv-[424., 240.])/F*z, z]+camera[:3, 3]).tolist(), **state)
        if not inside:
            row = dict(row, state="track_lost", track_id=None, apple=None, xyz=None, source=None, at_hand=None)
        self.predictor.camera = camera
        fit = self.predictor.update(stamp/1e9, row, 30.)
        fit = self.predictor.finish(fit, stamp/1e9, 30.)
        return self.c.update(stamp, row, fit, enable=enable)

    def throw(self, offset, *, flight=.6, change=lambda t: {}, until=.25):
        hand, end = np.array([.36, 2.2, .45]), np.array([.38, .27, .55])+[offset[0], 0., offset[1]]
        v = (end-hand)/flight-.5*G*flight
        for i in range(100):   # The thrower waits for HOLDING.
            state = self.image(hand, enable=i == 0)
            if i >= 7 and state["status"] == "holding":
                break
        self.assertEqual((state["status"], self.robot.goals), ("holding", []))
        begin, states = self.now, []
        contact = begin+int(flight*1e9)
        self.at_contact = None
        while self.now-begin < (flight+until)*1e9:
            t = (self.now+DT-30_000_000-begin)*1e-9
            late = t < .17
            row = dict(dict(state="held", at_hand=False, hand_pending=True, pose_checked=False) if late
                       else dict(state="separated", at_hand=False), **change(t))
            states.append(self.image(hand+v*t+.5*G*t*t if t > 0 else hand, **row))
            if self.at_contact is None and self.now >= contact:
                self.at_contact = 1000*self.robot.q[:3], np.linalg.norm(self.robot.v)
            if not states[-1]["armed"]:
                break
        return states

    def test_arm_meets_the_contact_and_is_at_rest(self):
        for offset in ((.07, .03), (-.06, -.05), (.0, .08), (-.09, .0)):
            with self.subTest(offset=offset):
                self.setUp()
                self.create()
                states = self.throw(offset)
                position, speed = self.at_contact
                self.assertLess(np.linalg.norm(position[[0, 2]]-1000*np.array(offset)), 20.)
                self.assertLess(speed, 20.)
                self.assertAlmostEqual(position[1], 0., places=6)
                self.assertEqual(states[-1]["status"], "finished")
                self.assertGreater(len(self.robot.goals), 10)
                self.assertEqual((self.c.dispatch_count, self.robot.stops, self.robot.moves), (1, 1, []))

    def test_the_arm_rests_before_contact_with_a_longer_known_delay(self):
        self.robot.delay = .150
        self.create(delay=150.)
        self.throw((.06, .04))
        self.assertLess(self.at_contact[1], 20.)

    def test_goals_stay_in_the_circle_and_within_the_limits(self):
        self.create(50., 250.)
        self.throw((-.20, .15))
        goals = np.array([g[1] for g in self.robot.goals])
        self.assertLess(np.linalg.norm(goals[:, :3]-POS[:3], axis=1).max(), 1000*RADIUS_M+1e-6)
        np.testing.assert_array_equal(np.unique(goals[:, 3:], axis=0), [POS[3:]])
        np.testing.assert_allclose(goals[:, 1], POS[1])
        self.assertEqual({g[2:] for g in self.robot.goals}, {(50., 250.)})
        # The arm has stopped before the contact although the apple passes far away.
        position, speed = self.at_contact
        self.assertLess(speed, 5.)
        self.assertGreater(np.linalg.norm(position), 3.)

    def test_no_move_without_release_or_when_the_apple_is_carried(self):
        self.create()
        states = self.throw((.05, .05), change=lambda t: dict(state="held", at_hand=True, hand_pending=False, pose_checked=True))
        self.assertEqual((self.robot.goals, self.c.dispatch_count), ([], 0))
        self.assertNotIn("tracking", {s["status"] for s in states})

    def test_no_move_when_not_enabled(self):
        self.create()
        for i in range(30):
            t = i/60
            self.image(np.array([.38, 2.2-3.*t, .5+2.9*t-4.905*t*t]), state="separated", at_hand=False)
        self.assertEqual(self.robot.goals, [])

    def test_losing_the_apple_keeps_the_last_goal_only_for_a_short_time(self):
        self.create()
        # At rest on the goal, waiting is safe. While it may move, it is not.
        states = self.throw((.06, .04), change=lambda t: dict(visible=t < .30))
        self.assertEqual(states[-1]["status"], "finished")
        self.setUp()
        self.create()
        states = self.throw((.06, .04), flight=.85, change=lambda t: dict(visible=t < .36))
        self.assertIn(states[-1]["status"], ("lost", "outside_view"))
        self.assertLess(self.now, 1_798_354_919_000_000_000+int(1.0*1e9))

    def test_late_goals_only_allow_braking(self):
        self.create()
        self.throw((.08, .05))
        contact = [g for g in self.robot.goals][-1][0]
        self.assertLess(contact*1e-9, self.c.now_ns()*1e-9-self.c.reserve_s)
        self.assertAlmostEqual(reach(0., .3, .45, 5.), .45*.3-.45**2/5., places=9)
        self.assertAlmostEqual(reach(0., .1, .45, 5.), 5.*.1**2/4, places=9)
        self.assertAlmostEqual(reach(.4, .01, .45, 5.), .4**2/10, places=9)
        self.assertEqual(reach(0., -.1, .45, 5.), 0.)

    def test_runaway_and_not_ready_end_the_session(self):
        self.create(50., 250.)
        def fast(pos, speed, accel):
            Servo.stream(self.robot, pos+[60., 0, 0, 0, 0, 0], 900., 9000.)
        self.robot.stream = fast
        with self.assertRaisesRegex(RuntimeError, "faster"):
            self.throw((.08, .0))
        self.c.close()
        self.assertGreaterEqual(self.robot.stops, 1)
        self.setUp()
        self.create()
        self.robot.ready.return_value = False
        with self.assertRaisesRegex(RuntimeError, "not ready"):
            self.throw((.05, .0))
        self.assertEqual(self.robot.goals, [])

    def test_watchdog_stops_when_images_end(self):
        self.create()
        self.throw((.06, .04), until=-.30)
        self.assertEqual(self.c.status, "tracking")
        self.c.guard.thread.join(1.)
        self.assertGreaterEqual(self.robot.stops, 1)
        with self.assertRaisesRegex(RuntimeError, "watchdog"):
            self.image(np.array([.4, 1., .8]))
        with self.assertRaisesRegex(RuntimeError, "watchdog"):
            self.c.close()

    def test_disagreeing_kinematics_are_rejected_before_any_throw(self):
        self.robot.ik = lambda pos, branch: (pos-POS)*.0011
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.create()

    def test_limits(self):
        for bad in ((0, 250), (451, 250), (50, 5001), (float("nan"), 250), (50, 250, -1), (50, 250, 201)):
            with self.assertRaises(ValueError):
                check_limits(*bad)

    def test_rehearsal_measures_delay_and_returns(self):
        self.robot.delay = .080
        self.create(100., 1000.)
        def wait(seconds):
            self.now += int(max(seconds, .0005)*1e9)
            self.robot.advance(self.now)
        with TemporaryDirectory() as out, patch.object(contact_track, "sleep", wait), \
                patch.object(contact_track, "monotonic", lambda: self.now*1e-9), patch("builtins.print") as shown:
            rehearse(self.c, Path(out), moves=2)
            rows = (Path(out)/"rehearsal.csv").read_text().splitlines()
        text = [c.args[0] for c in shown.call_args_list]
        self.assertGreater(len(rows), 60)
        delays = [float(line.split("delay about ")[1].split(" ms")[0]) for line in text if "delay about" in line]
        self.assertEqual(len(delays), 2)
        self.assertTrue(all(70 <= d <= 120 for d in delays), delays)
        self.assertLess(np.linalg.norm(1000*self.robot.q[:3]), 8.)
        self.assertEqual(self.robot.stops, 2)


if __name__ == "__main__":
    unittest.main()
