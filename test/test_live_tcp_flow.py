"""L2. Real estimator and block state machine with mocked I/O and keyboard."""

import csv
import json
import unittest
from unittest.mock import Mock, patch
from threading import Event

import numpy as np

import test_live_observe as fixtures
from test_contact_track import RtArm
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

    def loop(self, samples, keys, *, auto=False, **options):
        h = self.h
        h.cv.waitKey.side_effect = [*keys, ord("q")]
        seq = iter(samples)
        self.projections = []

        def detect(t, bgr, depth, k, *, pose=None):
            self.latest_pose = pose
            create = live.AsyncAppleTracker if options.get("async_pose") else live.AppleTracker
            search = create.call_args.kwargs["search"]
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
                               auto_arm_once=auto, **options)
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
        profile, = self.robot.profiles
        self.assertLessEqual(profile.speed_mm_s, 50.)
        self.assertAlmostEqual(float(rows[18]["block_speed_mm_s"]), profile.speed_mm_s)
        self.assertAlmostEqual(float(rows[18]["block_accel_mm_s2"]), profile.accel_mm_s2)
        self.assertAlmostEqual(self.summary["last_dispatch"]["plan_ms"], profile.duration_s*1000)
        self.assertEqual(rows[19]["block_plan_ms"], "")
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

    def test_initial_retry_counts_readiness_once_then_can_block(self):
        def frame():
            frame = self.h.frame()
            if self.h.index == 3:
                self.h.clock.now.return_value.nanoseconds += 49_000_000
            return frame

        self.h.inputs.take.side_effect = frame
        samples = [fixtures.HELD]*9 + self.arc(start_index=9)
        rows = self.loop(samples, [-1]*len(samples), auto=True)
        self.assertTrue(live.AppleTracker.call_args.kwargs["batch_search"])
        self.assertEqual([r["live_status"] for r in rows[:9]],
                         ["acquiring"]*2+["rechecking"]*6+["holding"])
        self.assertTrue(all(r["live_armed"] == "0" for r in rows[2:8]))
        self.assertEqual(self.summary["ready_count"], 1)
        self.assertEqual(self.summary["initial_recoveries"], 1)
        self.assertEqual(self.summary["held_recoveries"], 0)
        self.assertEqual(self.summary["arming_attempts"], 1)
        self.assertEqual(self.summary["dispatch_count"], 1)
        self.assertEqual(self.summary["last_stop"], "aligned")

    def test_pose_overlaps_camera_query_and_belongs_to_this_frame(self):
        self.h.tracker.detached = False
        self.h.model = Mock()
        started, camera = Event(), Event()
        original = LiveFollow.camera
        def pose(bgr):
            started.set()
            self.assertTrue(camera.wait(1.))
            return (bgr, [])
        def fk(control, stamp):
            self.assertTrue(started.wait(1.))
            camera.set()
            return original(control, stamp)
        self.h.model.pose.side_effect = pose
        with patch.object(LiveFollow, "camera", fk):
            rows = self.loop([dict(fixtures.HELD, search_batches=2)], [-1], auto=True)
        self.assertIs(self.latest_pose[0], self.h.tracker.update.call_args.args[1])
        self.assertEqual(rows[0]["search_batches"], "2")
        self.assertEqual(self.summary["search_batches"], 2)
        self.assertEqual(self.summary["same_frame_fk"], 1)
        self.assertFalse(self.robot.moves)

    def test_pose_failure_cannot_send_a_move(self):
        self.h.tracker.detached = False
        self.h.model = Mock()
        self.h.model.pose.side_effect = RuntimeError("pose failure")
        with self.assertRaisesRegex(RuntimeError, "pose failure"):
            self.loop([fixtures.HELD], [-1], auto=True)
        self.assertTrue(self.control.guard.closed)
        self.assertFalse(self.robot.moves)

    def late_throw(self):
        """The release is confirmed on the eighth flight exposure."""
        held = dict(fixtures.HELD, xyz=[.382, 1.64, .55], hand_age_ms=33.3)
        windup = [dict(held, xyz=[.382, y, .55]) for y in (1.60, 1.50, 1.43)]
        arc = [dict(row, hand_age_ms=66.7) for row in self.arc(start_index=9)]
        for row in arc[:7]:
            row.update(state="held", pose_checked=False, hand_pending=True)
        return [held]*6 + windup + arc

    def test_late_release_recovers_measured_points_and_moves_once(self):
        """AS-06. Same command as with immediate evidence, on the frame of the confirmation."""
        tracker = self.enterContext(patch.object(live, "AsyncAppleTracker", return_value=self.h.tracker))
        self.h.tracker.pose_ms = [30., 40.]
        self.h.model = Mock()
        order = Mock()
        order.attach_mock(self.h.tracker.close, "worker")
        self.robot.close = order.driver
        samples = self.late_throw()
        rows = self.loop(samples, [-1]*len(samples), auto=True, async_pose=True)
        self.assertEqual([r["live_status"] for r in rows[5:18]],
                         ["holding"]*2+["throwing"]*9+["blocking", "aligned"])
        self.assertTrue(all(r["dispatch_count"] == "0" for r in rows[:16]))
        self.assertEqual([r["replayed"] for r in rows[15:18]], ["0", "10", "0"])
        self.assertEqual(rows[16]["prediction_status"], "confirmed")
        self.assertEqual((rows[0]["hand_age_ms"], rows[16]["hand_age_ms"]), ("33.3", "66.7"))
        (target, blocking), = self.robot.moves
        self.assertTrue(blocking)
        np.testing.assert_allclose(target, POS + [2., 0., 0., 0., 0., 0.], atol=.001)
        self.assertEqual((self.summary["dispatch_count"], self.summary["arming_attempts"]), (1, 1))
        self.assertTrue(self.summary["async_pose"])
        self.assertEqual(self.summary["pose_ms"]["p50"], 35.)
        self.h.model.pose.assert_not_called()
        live.AppleTracker.assert_not_called()
        self.assertIs(tracker.call_args.args[0], self.h.model)
        # Motion is already closed when the worker and the driver are released.
        self.assertEqual([c[0] for c in order.mock_calls], ["worker", "driver"])
        self.assertTrue(self.control.guard.closed)

    def test_without_the_option_the_same_late_release_cannot_move(self):
        rows = self.loop(self.late_throw(), [-1]*21, auto=True)
        self.assertNotIn("replayed", rows[0])
        self.assertNotIn("async_pose", self.summary)
        self.assertNotIn("confirmed", [r["prediction_status"] for r in rows])
        self.assertFalse(self.robot.moves)

    def test_worker_failure_stops_before_a_move(self):
        self.enterContext(patch.object(live, "AsyncAppleTracker", return_value=self.h.tracker))
        self.h.tracker.pose_ms = []
        samples = iter(self.late_throw()[:12])

        def update(*args):
            row = next(samples, None)
            if row is None:
                raise RuntimeError("Pose worker failed: device lost")
            return row

        self.h.cv.waitKey.return_value = -1
        self.h.tracker.update.side_effect = update
        with self.assertRaisesRegex(RuntimeError, "device lost"):
            live.observe_live(self.h.model, self.h.geometry, self.h.out, self.robot, block=True,
                              tcp_only=True, auto_arm_once=True, async_pose=True)
        self.h.tracker.close.assert_called_once()
        self.assertTrue(self.control.guard.closed)
        self.assertFalse(self.robot.moves)

    def test_asynchronous_pose_requires_the_automatic_throw(self):
        with self.assertRaisesRegex(ValueError, "automatic single throw"):
            live.observe_live(self.h.model, self.h.geometry, self.h.out, self.robot, block=True,
                              tcp_only=True, async_pose=True)
        self.h.ros.create_node.assert_not_called()

    def test_no_automatic_restart_or_queued_key_after_rgbd_outage(self):
        def receive():
            if self.h.index == 6:
                self.h.index += 32
                raise live.StreamPause("RGB-D timeout")
            return self.h.frame()

        self.h.inputs.take.side_effect = receive
        samples = [fixtures.HELD]*14 + self.arc()
        keys = [-1]*7 + [ord("r")] + [-1]*(len(samples)-7)
        rows = self.loop(samples, keys, auto=True)
        self.assertEqual(rows[5]["live_status"], "holding")
        self.assertTrue(all(r["auto_wait"] == r["live_armed"] == "0" for r in rows[6:]))
        self.assertEqual(self.summary["arming_attempts"], 1)
        self.assertEqual(len(self.summary["rgbd_gaps"]), 1)
        self.assertIsNotNone(self.summary["rgbd_gaps"][0]["resumed_ns"])
        self.assertFalse(self.robot.moves)

    def test_contact_tracking_waits_before_the_single_attempt(self):
        with self.assertRaises(AssertionError):
            self.test_contact_tracking_streams_goals_and_stops(wait=1000.)
        summary = json.loads((self.h.data / "summary.json").read_text())
        self.assertEqual((summary["arming_attempts"], summary["dispatch_count"]), (0, 0))

    def test_contact_tracking_prepares_again_after_a_loss(self):
        """Another track ID during HOLDING ends the first attempt. The throw is still followed, without R."""
        self.test_contact_tracking_streams_goals_and_stops(lose=8, hold=24)
        summary = json.loads((self.h.data / "summary.json").read_text())
        self.assertGreaterEqual(summary["arming_attempts"], 2)

    def test_contact_tracking_stays_stopped_after_space(self):
        with self.assertRaises(AssertionError):
            self.test_contact_tracking_streams_goals_and_stops(space=9, hold=24)
        summary = json.loads((self.h.data / "summary.json").read_text())
        self.assertEqual((summary["arming_attempts"], summary["dispatch_count"], summary["last_stop"]), (1, 0, "stopped"))

    def after_block(self, space=None):
        self.enterContext(patch.object(live.contact_mode, "BACK_WAIT_S", 0.))
        with self.assertRaises(AssertionError):      # The base test expects no motion after the block.
            self.test_contact_tracking_streams_goals_and_stops(space=space, more=230)
        with (self.h.data / "decisions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        return rows, [row["live_status"] for row in rows], json.loads((self.h.data / "summary.json").read_text())

    def test_after_a_block_the_arm_goes_back_and_waits_for_the_next_throw(self):
        rows, statuses, summary = self.after_block()
        self.assertEqual(summary["outcome"], "closed")
        self.assertLess(statuses.index("finished"), statuses.index("returning"))
        self.assertLess(statuses.index("returning"), statuses.index("returned"))
        self.assertEqual((rows[-1]["auto_wait"], rows[-1]["live_status"]), ("1", "disarmed"))
        self.assertEqual({row["live_armed"] for row in rows[statuses.index("returning"):]}, {"0"})
        self.assertAlmostEqual(float(rows[-1]["tcp_x_m"]), float(rows[0]["tcp_x_m"]), delta=.002)

    def test_space_ends_the_way_back_and_the_repetition(self):
        rows, statuses, summary = self.after_block(space=90)
        self.assertIn("returning", statuses)
        self.assertNotIn("returned", statuses)
        self.assertEqual(set(statuses[95:]), {"disarmed"})
        self.assertEqual((rows[-1]["auto_wait"], summary["last_stop"]), ("0", "stopped"))
        self.assertGreater(abs(float(rows[-1]["tcp_x_m"])-float(rows[0]["tcp_x_m"])), .005)

    def test_contact_tracking_streams_goals_and_stops(self, wait=0., lose=None, space=None, hold=12, more=0):
        """Real loop, estimator and controller. The camera moves with a servo that has delay and limits."""
        h, robot = self.h, RtArm()
        robot.close = Mock()
        robot.now = fixtures.START-1
        robot.history = [(robot.now, robot.q.copy())]
        h.inputs.at.side_effect = robot.at
        h.inputs.latest_joints.side_effect = robot.latest_joints
        h.driver = robot
        driver = self.enterContext(patch.object(live, "RtFollow", return_value=robot))
        self.enterContext(patch.object(live.contact_mode, "START_WAIT_S", wait))
        self.enterContext(patch.object(live.contact_mode, "DEPTH_BEND", 0.))   # The simulated depth is exact.
        self.enterContext(patch.object(live, "AsyncAppleTracker", return_value=h.tracker))
        h.tracker.pose_ms = [30.]
        period, f, size = 16_666_667, 606., (848, 480)
        release, flight = hold*period*1e-9, .60
        hand, end = np.array([.38, 2.0, .45]), np.array([.44, .27, .58])
        v = (end-hand)/flight+np.array([0., 0., 4.905*flight])
        keys = [32 if i == space else -1 for i in range(hold+42+more)]

        def frame():
            stamp = fixtures.START+h.index*period
            robot.advance(stamp+30_000_000)
            h.clock.now.return_value.nanoseconds = robot.now
            h.index += 1
            return stamp, np.zeros((size[1], size[0], 3), np.uint8), object(), (f, f, 424., 240.)

        def detect(s, bgr, depth, k):
            t = s-release
            point = hand if t <= 0 else hand+v*t+np.array([0., 0., -4.905*t*t])
            camera = h.tracker.base_color
            q = camera[:3, :3].T @ (point-camera[:3, 3])
            state = (dict(state="held", at_hand=True, pose_checked=True) if t <= 0 else
                     dict(state="held", at_hand=False, hand_pending=True, pose_checked=False) if t < .17 else
                     dict(state="separated", at_hand=False))
            uv, r = f*q[:2]/q[2]+[424., 240.], f*.04/max(q[2], .05)
            if q[2] < .2 or not np.all((uv > r) & (uv < np.array(size)-r)):
                return dict(fixtures.HELD, state="track_lost", track_id=None, apple=None, xyz=None, source=None,
                            at_hand=None, in_view=None)
            if lose is not None and h.index-1 == lose:
                state["track_id"] = 99
            return dict(fixtures.HELD, apple=(*(uv-r), *(uv+r), .9), xyz=point.tolist()) | state

        h.inputs.take.side_effect = frame
        h.tracker.update.side_effect = detect
        h.cv.waitKey.side_effect = [*keys, ord("q")]
        self.assertEqual(live.observe_live(h.model, h.geometry, h.out, robot, block=True, tcp_only=True,
                                           auto_arm_once=True, async_pose=True, track_contact=(450., 5000., 30.)), 0)
        self.assertEqual(driver.call_args.args[1], h.data / "rt_commands.csv")
        with (h.data / "decisions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertTrue(all(None not in row and None not in row.values() for row in rows))
        summary = json.loads((h.data / "summary.json").read_text())
        statuses = [row["live_status"] for row in rows]
        self.assertGreater(statuses.count("tracking"), 10, statuses)
        self.assertEqual(statuses[statuses.index("finished")+1:], ["disarmed"]*(len(rows)-statuses.index("finished")-1))
        self.assertGreater(len(robot.goals), 10)
        self.assertEqual((summary["dispatch_count"], robot.stops, robot.moves), (1, 1, []))
        self.assertEqual(summary["track_contact"], dict(speed_mm_s=450., accel_mm_s2=5000., delay_ms=30., depth_bend=0.))
        self.assertTrue(any(row["estimate_x_m"] for row in rows))
        np.testing.assert_allclose(1000*robot.q[:3], [60., 0., 30.], atol=10.)

    def test_contact_tracking_requires_asynchronous_pose(self):
        with self.assertRaisesRegex(ValueError, "asynchronous"):
            live.observe_live(self.h.model, self.h.geometry, self.h.out, self.robot, block=True,
                              tcp_only=True, auto_arm_once=True, track_contact=(50., 250., 80.))
        self.h.ros.create_node.assert_not_called()
