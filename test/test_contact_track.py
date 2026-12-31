"""Closed loop: thrown apple, moving camera, real estimator and a servo with delay and limits. No ROS or robot."""

from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import monotonic, sleep
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_live_follow import HELD, POS, Robot
import contact_track
from contact_fit import ContactPredictor, depth_sigma
from contact_track import RADIUS_M, ContactTrack, check_limits, rehearse
from follow_demo import geometry
from rt_path import HORIZON_S, PERIOD_S
from rt_stream import Follower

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


class RtArm(Servo):
    """Runs the real sender path. The arm passes each requested state HORIZON_S plus the delay after its message."""

    def __init__(self, delay=.010):
        super().__init__(delay)
        self.follower, self.points, self.next = None, [], 0
        self.limits = Mock()

    def stream(self, *args):
        raise AssertionError("No servol goals while tracking a contact")

    def follow(self, start, goal=None, rest_by=None, speed=None, accel=None):
        if goal is None:
            return
        left = rest_by-contact_track.monotonic()
        self.goals.append((self.now, np.r_[1000*goal, start[3:]], speed, accel, left))
        if self.follower is None:
            self.follower = Follower(start[:3]*.001, speed*.001, accel*.001)
            self.points, self.next = [(self.now, start[:3]*.001)], self.now
        self.follower.target(goal, left)

    def advance(self, to):
        while self.now < to:
            self.now += 1_000_000
            if self.follower is not None:
                if self.now >= self.next:
                    self.points.append((self.now+int((HORIZON_S+self.delay)*1e9), self.follower.step(PERIOD_S)[0]))
                    self.next += int(PERIOD_S*1e9)
                t = [p[0]-self.now for p in self.points]
                x = np.array([np.interp(0, t, [p[1][i] for p in self.points]) for i in range(3)])
                q = x-.001*POS[:3]
                self.v = (q-self.q[:3])*1e6
                self.q[:3] = q
                self.points = self.points[max(0, sum(a <= 0 for a in t)-1):]
            self.history.append((self.now, self.q.copy()))

    def stop(self):
        super().stop()
        self.follower = None


class TestContactTrack(unittest.TestCase):
    def setUp(self):
        self.now = 1_798_354_919_000_000_000
        self.random = np.random.default_rng(4)
        self.robot = RtArm()
        self.robot.now = self.now-1
        self.robot.history = [(self.now-1, self.robot.q.copy())]
        self.g = dict(geometry(), joint_reference=np.zeros((6, 1)))
        self.g["object"] = dict(self.g["object"], drag_per_s=0.)

    def create(self, speed=450., accel=5000., delay=30.):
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

    def throw(self, offset, *, flight=.6, change=lambda t: {}, until=.25, swing=()):
        hand, end = np.array([.36, 2.2, .45]), np.array([.38, .27, .55])+[offset[0], 0., offset[1]]
        v = (end-hand)/flight-.5*G*flight
        for i in range(100):   # The thrower waits for HOLDING.
            state = self.image(hand, enable=i == 0)
            if i >= 7 and state["status"] == "holding":
                break
        self.assertEqual((state["status"], self.robot.goals), ("holding", []))
        self.swing_states = self.swing(swing)
        self.assertEqual(self.robot.goals, [])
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
                self.assertLess(np.linalg.norm(position[[0, 2]]-1000*np.array(offset)), 25.)
                self.assertLess(speed, 20.)
                self.assertAlmostEqual(position[1], 0., places=6)
                self.assertEqual(states[-1]["status"], "finished")
                self.assertGreater(len(self.robot.goals), 10)
                self.assertEqual((self.c.dispatch_count, self.robot.stops, self.robot.moves), (1, 1, []))

    def test_the_arm_rests_before_contact_with_a_longer_known_delay(self):
        self.robot.delay = .100
        self.create(delay=120.)
        self.throw((.06, .04))
        self.assertLess(self.at_contact[1], 20.)

    def test_goals_stay_in_the_circle_and_within_the_limits(self):
        self.create(50., 250.)
        self.throw((-.20, .15))
        goals = np.array([g[1] for g in self.robot.goals])
        self.assertLess(np.linalg.norm(goals[:, :3]-POS[:3], axis=1).max(), 1000*RADIUS_M+1e-6)
        np.testing.assert_array_equal(np.unique(goals[:, 3:], axis=0), [POS[3:]])
        np.testing.assert_allclose(goals[:, 1], POS[1])
        self.assertEqual({g[2:4] for g in self.robot.goals}, {(50., 250.)})
        self.robot.limits.assert_called_once_with(50., 250.)
        # The arm has stopped before the contact although the apple passes far away.
        position, speed = self.at_contact
        self.assertLess(speed, 5.)
        self.assertGreater(np.linalg.norm(position), 1.)

    def test_no_move_without_release_or_when_the_apple_is_carried(self):
        self.create()
        states = self.throw((.05, .05), change=lambda t: dict(state="held", at_hand=True, hand_pending=False, pose_checked=True))
        self.assertEqual((self.robot.goals, self.c.dispatch_count), ([], 0))
        self.assertNotIn("tracking", {s["status"] for s in states})

    def swing(self, depths, **state):
        """Images of an apple in the hand at these distances. None is an image without depth."""
        states = []
        for y in depths:
            self.now += DT
            self.robot.advance(self.now)
            row = dict(HELD, xyz=None if y is None else [.36, y, .45], in_view=None if y is None else True, **state)
            states.append(self.c.update(self.now-30_000_000, row, dict(status="uncertain")))
        return states

    def test_bad_depth_in_the_swing_does_not_stop_the_flight_decision(self):
        """Run sj4of1p5: two images without depth, then 21 mm backwards, ended HOLDING 150 ms before the flight."""
        self.create()
        states = self.throw((.06, .04), swing=(2.12, 2.05, 2.01, 1.91, None, None, 1.93, 1.77))
        self.assertEqual([s["status"] for s in self.swing_states], ["holding"]*8)
        self.assertEqual((states[-1]["status"], self.c.dispatch_count), ("finished", 1))
        self.assertLess(np.linalg.norm(self.at_contact[0][[0, 2]]-[60., 40.]), 25.)

    def hold(self):
        for i in range(100):
            state = self.image(np.array([.36, 2.2, .45]), enable=i == 0)
            if state["status"] == "holding":
                break
        self.assertEqual(state["status"], "holding")

    def test_separation_without_a_free_fall_path_never_moves(self):
        self.create()
        self.hold()
        states = self.swing(np.linspace(2.2, 1.2, 20), state="separated", at_hand=False)
        self.assertEqual({s["status"] for s in states}, {"released"})
        self.assertEqual(self.swing([2.2])[0]["status"], "holding")   # Back in the hand.
        self.assertIsNone(self.c.release)
        self.assertEqual(self.robot.goals, [])

    def test_holding_ends_without_usable_points_or_with_another_apple(self):
        self.create()
        self.hold()
        states = [s["status"] for s in self.swing([None]*25)]
        self.assertEqual(states[:20], ["holding"]*20)
        self.assertIn("outside_view", states)
        self.setUp()
        self.create()
        self.hold()
        self.assertEqual(self.swing([2.2], track_id=99)[0]["status"], "lost")
        self.assertEqual(self.robot.goals, [])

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

    def test_runaway_and_not_ready_end_the_session(self):
        self.create(50., 250.)
        def fast(start, goal=None, rest_by=None, speed=None, accel=None):
            RtArm.follow(self.robot, start, goal, rest_by, 800., 5000.)
        self.robot.follow = fast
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

    def pause(self, robot_stop=None):
        """The images end during a move until the watchdog has acted."""
        self.create()
        self.throw((.06, .04), until=-.30)
        self.assertEqual(self.c.status, "tracking")
        if robot_stop:
            self.robot.stop = robot_stop
        deadline = monotonic()+2.
        while not self.c.guard.tripped and not self.c.guard.fault and monotonic() < deadline:
            sleep(.01)

    def test_paused_images_stop_the_arm_but_not_the_session(self):
        """Run mgjlv39s: image work paused after the contact and the program ended."""
        self.pause()
        self.assertEqual(self.robot.stops, 1)
        goals = len(self.robot.goals)
        state = self.image(np.array([.4, 1., .8]), state="separated", at_hand=False)
        self.assertEqual((state["status"], state["armed"], state["goal"]), ("stale", False, None))
        self.assertEqual((self.robot.stops, len(self.robot.goals)), (1, goals))   # No second stop, no new goal.
        self.assertTrue(self.c.away)
        self.enterContext(patch.object(contact_track, "monotonic", lambda: self.now*1e-9))
        self.c.stopped_at = self.now*1e-9
        self.assertEqual(self.go_back()[-1]["status"], "returned")

    def test_a_trip_while_this_image_is_processed_sends_no_goal(self):
        self.create()
        self.throw((.06, .04), until=-.30)
        with self.c.guard.lock:
            self.c.guard.deadline, self.c.guard.tripped = None, True   # As after the watchdog stop.
        goals = len(self.robot.goals)
        stamp = self.c.last_stamp+DT
        self.now = stamp+30_000_000
        self.robot.advance(self.now)
        self.assertEqual(self.c.steer(stamp, self.c.tcp+[.05, 0., 0.], self.c.contact)["status"], "stale")
        self.assertEqual(len(self.robot.goals), goals)
        self.assertFalse(self.c.guard.tripped)

    def test_an_unconfirmed_watchdog_stop_ends_the_session(self):
        self.pause(Mock(side_effect=RuntimeError("no reply")))
        with self.assertRaisesRegex(RuntimeError, "UNCONFIRMED"):
            self.image(np.array([.4, 1., .8]))
        with self.assertRaisesRegex(RuntimeError, "UNCONFIRMED"):
            self.c.close()

    def test_disagreeing_kinematics_are_rejected_before_any_throw(self):
        self.robot.ik = lambda pos, branch: (pos-POS)*.0011
        with self.assertRaisesRegex(RuntimeError, "disagree"):
            self.create()

    def test_region_allows_the_joint_angles_measured_on_the_robot(self):
        # J3 turns 24.5 deg over the first 100 mm in +X +Z, then faster because the arm gets straight.
        def ik(pos, branch):
            d = (pos[:3]-POS[:3])*.001
            r = 1000*np.linalg.norm(d)
            bend = .245*r+(max(0., r-130.)*.3 if d[0] > .001 and d[2] > .001 else 0.)
            return np.r_[d, 0., np.deg2rad(bend if d[0] > .001 else .1*r), 0.]
        self.robot.ik = ik
        with patch.object(ContactTrack, "_model", lambda c, q: np.block([[np.eye(3), (.001*POS[:3]+q[:3])[:, None]], [np.zeros(3), 1.]])), \
                patch.object(contact_track, "rotation_error", return_value=0.):
            self.create()
            self.assertAlmostEqual(self.c.reach[2], .125)     # +X +Z
            self.assertAlmostEqual(self.c.reach[8], .250)     # -X
            far = self.c.tcp+[.3, 0., .3]
            self.assertAlmostEqual(np.linalg.norm(self.c._inside(far)-self.c.tcp), .125, places=6)
            self.assertAlmostEqual(np.linalg.norm(self.c._inside(self.c.tcp-[.4, 0., 0.])-self.c.tcp), .250, places=6)
            self.c.joint_range_deg = 20.
            with self.assertRaisesRegex(RuntimeError, "Joint"):
                self.c._check_region()

    def test_depth_noise_does_not_end_holding(self):
        self.create()
        stamp = self.now
        for y in (2.5, 2.51, 2.5, 2.49, 2.5, 2.5, 2.561, 2.50, 2.552, 2.5):   # Jumps recorded on 2026-12-31.
            stamp += DT
            state = self.c._held(stamp, np.array([.03, y, .51])) if self.c.last_hand else self.first(stamp, y)
        self.assertEqual(state["status"], "holding")
        self.assertEqual(self.c._held(stamp+DT, np.array([.6, 2.5, .51]))["status"], "lost")

    def first(self, stamp, y):
        self.c.tid, self.c.enabled_at = 1, stamp
        return self.c._held(stamp, np.array([.03, y, .51]))

    def test_throwing_view_only_grows(self):
        view = contact_track.throwing_view(dict(self.g, observation=dict(self.g["observation"], far_m=2.4, min_height_m=-.5)))
        self.assertEqual((view["observation"]["far_m"], view["observation"]["min_height_m"]), (2.8, -.75))

    def go_back(self, limit=400):
        states = []
        for _ in range(limit):
            self.now += DT
            self.robot.advance(self.now)
            stamp = self.now-30_000_000
            self.c.camera(stamp)
            states.append(self.c.go_back(stamp) if self.c.may_go_back() else self.c.update(stamp, dict(HELD), {}))
            if states[-1]["status"] == "returned":
                break
        return states

    def test_goes_back_slowly_and_blocks_a_second_throw(self):
        self.enterContext(patch.object(contact_track, "monotonic", lambda: self.now*1e-9))
        self.create()
        self.assertFalse(self.c.away)
        self.throw((.06, .04))
        self.assertTrue(self.c.away)
        self.assertFalse(self.c.may_go_back())   # Waits first.
        first, begun = len(self.robot.goals), self.now
        states = self.go_back()
        self.assertEqual(states[-1]["status"], "returned")
        self.assertFalse(self.c.away)
        self.assertLess(np.linalg.norm(self.robot.q[:3]), .002)
        self.assertEqual([g[2:4] for g in self.robot.goals[first:]], [(50., 250.)])
        self.assertGreaterEqual(self.robot.goals[first][0]-begun, .98e9)
        path = np.array([(t*1e-9, *q[:3]) for t, q in self.robot.history if t > begun])[::5]
        self.assertLess((np.linalg.norm(np.diff(path[:, 1:], axis=0), axis=1)/np.diff(path[:, 0])).max(), .055)
        self.predictor = ContactPredictor(dict(self.g, face=self.c.face, normal=self.c.normal))
        self.robot.goals.clear()
        self.throw((-.06, .03))
        self.assertLess(np.linalg.norm(self.at_contact[0][[0, 2]]-[-60., 30.]), 25.)
        self.assertEqual(self.c.dispatch_count, 2)

    def test_the_way_back_stops_on_request_and_after_an_image_gap(self):
        self.enterContext(patch.object(contact_track, "monotonic", lambda: self.now*1e-9))
        self.create()
        self.throw((.06, .04))
        self.assertEqual(self.go_back(90)[-1]["status"], "returning")
        stops = self.robot.stops
        self.c.disarm()
        self.assertEqual(self.robot.stops, stops+1)
        self.assertTrue(self.c.away)
        self.now += 1_000_000_000
        self.assertEqual(self.go_back(30)[-1]["status"], "returning")
        self.now += 120_000_000
        self.robot.advance(self.now)
        self.assertEqual(self.c.update(self.now-30_000_000, dict(HELD), {})["status"], "stale")
        self.assertEqual(self.robot.stops, stops+2)

    def test_limits(self):
        for bad in ((0, 250), (801, 250), (50, 5001), (float("nan"), 250), (50, 250, -1), (50, 250, 201)):
            with self.assertRaises(ValueError):
                check_limits(*bad)

    def test_rehearsal_measures_delay_and_returns(self):
        self.robot.delay = .020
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
        self.assertTrue(all(0 <= d <= 80 for d in delays), delays)
        self.assertLess(np.linalg.norm(1000*self.robot.q[:3]), 8.)
        self.assertEqual(self.robot.stops, 2)


if __name__ == "__main__":
    unittest.main()
