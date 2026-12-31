"""Centering interlocks and reprojection tests with no ROS or physical hardware."""

from pathlib import Path
import sys
from threading import Event
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from calibrate import tcp_pose
from center_follow import CenterFollow, MAX_ANGLE_DEG, STEP_DEG
from follow_demo import geometry
from prepare import rotation_error


BASE = np.array([380., 230., 550., 90., 90., 90.])
K = np.array([480., 510., 301., 229.])   # Principal point deliberately off-centre.
MID = np.array([320., 240.])


class Fixture:
    """Three translational coordinates in metres and ZYZ differences in radians."""
    lower = np.full(6, -3.)
    upper = np.full(6, 3.)

    def __init__(self):
        self.q = np.zeros(6)
        self.moves = []
        self.stops = 0
        self.moving = False

    def snapshot(self):
        return self.q.copy(), BASE+np.r_[self.q[:3]*1000., np.rad2deg(self.q[3:])], 1

    def fk(self, q):
        return tcp_pose(BASE+np.r_[q[:3]*1000., np.rad2deg(q[3:])])

    def ik(self, pos, branch):
        assert branch == 1
        return np.r_[(pos[:3]-BASE[:3])*.001, np.deg2rad(pos[3:]-BASE[3:])]

    def latest_joints(self):
        return 0, self.q.copy()

    def at(self, stamp):
        return self.q.copy()

    def move(self, pos, *, block):
        assert not self.moving and not block
        self.moves.append(pos.copy())
        self.moving = True

    def finish(self):
        self.q = self.ik(self.moves[-1], 1)
        self.moving = False

    def idle(self):
        return not self.moving

    def ready(self):
        return self.idle()

    def stop(self):
        self.stops += 1
        self.moving = False


class TestCenter(unittest.TestCase):
    def setUp(self):
        self.now = 1_000_000_000
        self.robot = r = Fixture()
        self.g = dict(geometry(), joint_reference=r.q.copy())
        self.c = CenterFollow(self.g, r, r, r, lambda: self.now, checker=r)
        self.addCleanup(self.c.close)
        self.point = self.at_pixel(-46, 23)

    def at_pixel(self, du, dv):
        cam = self.g["T_base_color"]
        ray = np.r_[(MID+[du, dv]-K[2:])/K[:2], 1.]
        return cam[:3, 3]+cam[:3, :3] @ ray * 1.35

    def frame(self, enable=False, age=30, **override):
        self.now += 33_333_333
        stamp = self.now-round(age*1_000_000)
        cam = self.c.camera(stamp)
        local = cam[:3, :3].T @ (self.point-cam[:3, 3])
        u, v = local[:2]*K[:2]/local[2]+K[2:]
        row = dict(state="held", track_id=1, source="YOLO", pose_checked=True,
                   at_hand=True, in_view=True, xyz=self.point.copy(), k=K, image_size=MID*2,
                   apple=[u-12, v-12, u+12, v+12, .92])
        row.update(override)
        return self.c.update(stamp, row, dict(status="confirmed", ballistic=True), enable=enable)

    def acquire(self):
        for i in range(5):
            state = self.frame(enable=i == 0)
            self.assertEqual(state["status"], "acquiring")
            self.assertIsNone(self.c.pending)
        return self.frame()

    def start(self):
        self.assertEqual(self.acquire()["status"], "preparing")
        self.c.pending.result(timeout=2.)
        self.assertFalse(self.robot.moving)
        state = self.frame()
        self.assertEqual(state["status"], "centering")
        self.assertTrue(self.robot.moving)
        self.assertAlmostEqual(state["dispatch_age_ms"], 30.)
        self.assertFalse(state["block"])

    def finish(self):
        self.robot.finish()
        self.c.started -= .55
        self.frame()

    def test_static_off_axis_and_retarget_both_horizontal_and_vertical(self):
        state = self.acquire()
        np.testing.assert_allclose(state["error_px"], [-46, 23])
        for du, dv in [(-46, 23), (54, -42), (2, 1)]:
            dest = self.at_pixel(du, dv)
            for remaining in range(10, 0, -1):
                self.point += (dest-self.point)/remaining
                if self.c.pending:
                    self.c.pending.result(timeout=2.)
                self.frame()
                if self.robot.moving:
                    self.finish()
            for _ in range(50):
                if self.c.pending:
                    self.c.pending.result(timeout=2.)
                state = self.frame()
                self.assertTrue(state["armed"])
                if state["status"] == "centered":
                    break
                if self.robot.moving:
                    self.finish()
            self.assertEqual(state["status"], "centered")
            self.assertLessEqual(np.linalg.norm(state["error_px"]), state["band_px"])
            self.assertEqual(self.robot.stops, 0)
        previous = tcp_pose(BASE)
        for pos in self.robot.moves:
            np.testing.assert_allclose(pos[:3], BASE[:3], atol=1e-6)
            pose = tcp_pose(pos)
            self.assertLessEqual(rotation_error(pose, previous), STEP_DEG+1e-8)
            previous = pose
        self.assertGreater(len(self.robot.moves), 6)

    def test_true_image_center_tolerates_jitter(self):
        self.point = self.at_pixel(0, 0)
        state = self.acquire()
        self.assertEqual(state["status"], "centered")
        for x in [-5., 4., 6., -3.]:
            self.point = self.at_pixel(x, 1)
            self.assertEqual(self.frame()["status"], "centered")
        self.assertIsNone(self.c.pending)
        self.assertEqual(self.robot.moves, [])

    def test_stops_once_on_release_loss_bad_id_depth_or_delay(self):
        for bad in (dict(state="flight", at_hand=False), dict(at_hand=False),
                    dict(track_id=3), dict(pose_checked=False), dict(xyz=None),
                    dict(apple=None), dict(k=[0, 1, 1, 1]), dict(source="template"),
                    dict(in_view=False), dict(age=101)):
            with self.subTest(bad=bad):
                self.start()
                moves, stops = len(self.robot.moves), self.robot.stops
                self.assertFalse(self.frame(**bad)["armed"])
                self.assertEqual(self.robot.stops, stops+1)
                self.assertFalse(self.frame()["armed"])
                self.assertEqual(len(self.robot.moves), moves)

    def test_busy_checker_cannot_command_on_release_or_operator_stop(self):
        entered, resume = Event(), Event()
        snapshot = self.robot.snapshot

        def slow():
            entered.set()
            self.assertTrue(resume.wait(timeout=2.))
            return snapshot()

        with patch.object(self.robot, "snapshot", side_effect=slow):
            try:
                self.acquire()
                future = self.c.pending
                self.assertTrue(entered.wait(timeout=2.))
                self.assertEqual(self.frame()["status"], "preparing")
                self.c.disarm()
            finally:
                resume.set()
            future.result(timeout=2.)
        self.assertIsNone(self.c.pending)
        for _ in range(10):
            self.assertFalse(self.frame()["armed"])
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.assertFalse(self.frame(at_hand=False)["armed"])
        self.assertEqual(self.robot.moves, [])

    def test_center_or_reversal_during_planning_discards_plan(self):
        self.point = self.at_pixel(9., 0.)
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.point = self.at_pixel(-9., 0.)
        self.assertEqual(self.frame()["status"], "preparing")
        self.c.pending.result(timeout=2.)
        self.point = self.at_pixel(0., 0.)
        self.assertEqual(self.frame()["status"], "centered")
        self.assertIsNone(self.c.pending)
        self.assertEqual(self.robot.moves, [])

    def test_late_final_check_retries_without_moving(self):
        self.acquire()
        self.c.pending.result(timeout=2.)

        def slow_ready():
            self.now += 80_000_000
            return True

        with patch.object(self.robot, "ready", side_effect=slow_ready):
            state = self.frame()
        self.assert_retry(state, "ready", 110.)
        self.assertEqual(self.fresh_exposure(30.)["decision_stage"], "plan")
        self.c.pending.result(timeout=2.)
        self.assertEqual(self.fresh_exposure(30.)["status"], "centering")
        self.assertEqual(len(self.robot.moves), 1)

    def assert_retry(self, state, stage, age):
        self.assertEqual(state["status"], "preparing")
        self.assertEqual(state["decision_stage"], stage)
        self.assertAlmostEqual(state["decision_age_ms"], age)
        self.assertTrue(state["late_retry"])
        self.assertTrue(state["armed"])
        self.assertIsNone(state["dispatch_age_ms"])
        self.assertIsNone(state["goal_zyz"])
        self.assertEqual(self.robot.moves, [])
        self.assertEqual(self.robot.stops, 0)

    def fresh_exposure(self, age, skipped=0, **overrides):
        # Drive exposures at 30 Hz even when processing time varies sharply.
        self.now = self.c.last_stamp+round(age*1_000_000)+skipped*33_333_333
        return self.frame(age=age, **overrides)

    def test_recorded_latency_sequence_waits_for_a_fresh_frame(self):
        self.acquire()
        plan = self.c.pending
        plan.result(timeout=2.)

        def delayed_ready():
            self.now += 25_000_000
            return True

        with patch.object(self.robot, "ready", side_effect=delayed_ready) as ready:
            with patch.object(self.c, "_measured_pose", wraps=self.c._measured_pose) as feedback:
                for age in [86.326, 96.256, 84.371, 74.292]:
                    state = self.fresh_exposure(age)
                    self.assertEqual(state["status"], "preparing")
                    self.assertEqual(state["decision_stage"], "wait_frame")
                    self.assertAlmostEqual(state["decision_age_ms"], age)
                    self.assertIsNone(state["dispatch_age_ms"])
                    self.assertIsNone(state["goal_zyz"])
                    self.assertIs(self.c.pending, plan)
                    self.assertTrue(state["armed"])
                feedback.assert_not_called()
                ready.assert_not_called()
                self.assertEqual(self.robot.moves, [])
                state = self.fresh_exposure(64.361)
                feedback.assert_called_once_with()
            ready.assert_called_once_with()
        self.assertEqual(state["status"], "centering")
        self.assertEqual(state["decision_stage"], "dispatch")
        self.assertAlmostEqual(state["dispatch_age_ms"], 89.361)
        self.assertAlmostEqual(state["decision_age_ms"], 89.361)
        self.assertEqual(len(self.robot.moves), 1)

    def test_wait_does_not_mask_loss_staleness_or_stop(self):
        for lost in (dict(at_hand=False), dict(pose_checked=False), dict(track_id=4),
                     dict(xyz=None), dict(in_view=False), dict(stop=True)):
            with self.subTest(lost=lost):
                self.acquire()
                self.c.pending.result(timeout=2.)
                self.assertEqual(self.fresh_exposure(86)["decision_stage"], "wait_frame")
                if lost.get("stop"):
                    state = self.c.disarm()
                else:
                    state = self.fresh_exposure(**{"age": 85, **lost})
                self.assertFalse(state["armed"])
                self.assertIsNone(self.c.pending)
                self.assertFalse(self.fresh_exposure(60)["armed"])
                self.assertEqual(self.robot.moves, [])

    def test_wait_confirms_stationary_joints_and_plan_lifetime(self):
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.robot.q[4] = np.deg2rad(.02)
        with self.assertRaisesRegex(RuntimeError, "Joints changed"):
            self.fresh_exposure(86.)
        self.robot.q[4] = 0.
        self.c.submitted -= .26
        state = self.fresh_exposure(65.)
        self.assert_retry(state, "plan_expired", 65.)
        self.assertIsNone(self.c.pending)
        self.assertEqual(self.fresh_exposure(65.)["decision_stage"], "plan")
        self.assertEqual(self.robot.moves, [])

    def test_feedback_can_consume_the_remaining_ready_budget(self):
        self.acquire()
        self.c.pending.result(timeout=2.)
        feedback = self.c._measured_pose

        def delayed_feedback():
            self.now += 15_000_000
            return feedback()

        with patch.object(self.c, "_measured_pose", side_effect=delayed_feedback):
            state = self.fresh_exposure(65.)
        self.assertEqual(state["decision_stage"], "wait_frame")
        self.assertAlmostEqual(state["decision_age_ms"], 80.)
        self.assertEqual(self.robot.moves, [])
        self.assertEqual(self.fresh_exposure(65.)["status"], "centering")

    def test_feedback_timeout_retries_before_first_turn(self):
        self.acquire()
        self.c.pending.result(timeout=2.)
        feedback = self.c._measured_pose

        def expired_feedback():
            self.now += 40_000_000
            return feedback()

        with patch.object(self.c, "_measured_pose", side_effect=expired_feedback):
            state = self.fresh_exposure(65.)
        self.assert_retry(state, "feedback", 105.)
        self.assertEqual(self.fresh_exposure(60.)["status"], "centering")
        self.assertEqual(len(self.robot.moves), 1)

    def test_recorded_102_ms_frame_retries_then_turns_once(self):
        # Frames 90-93 of step123-ht0y4w7v. Frame 91 previously latched off.
        for i in range(5):
            self.frame(enable=i == 0)
        self.assertEqual(self.fresh_exposure(71.885)["decision_stage"], "plan")
        self.c.pending.result(timeout=2.)
        self.assert_retry(self.fresh_exposure(102.049), "input", 102.049)
        state = self.fresh_exposure(82.841, skipped=1)
        self.assertEqual(state["decision_stage"], "wait_frame")
        self.assertFalse(state["late_retry"])
        self.assertEqual(self.robot.moves, [])
        state = self.fresh_exposure(69.68)
        self.assertEqual(state["status"], "centering")
        self.assertAlmostEqual(state["dispatch_age_ms"], 69.68)
        self.assertEqual(len(self.robot.moves), 1)
        self.assertLessEqual(rotation_error(tcp_pose(self.robot.moves[0]), tcp_pose(BASE)),
                             STEP_DEG+1e-8)

    def test_late_frame_never_hides_loss_or_operator_stop(self):
        for lost in (dict(at_hand=False), dict(state="separated"), dict(pose_checked=False),
                     dict(track_id=4), dict(xyz=None), dict(xyz=[np.nan]*3), dict(in_view=False),
                     dict(source="template"), dict(apple=None)):
            with self.subTest(lost=lost):
                self.acquire()
                self.c.pending.result(timeout=2.)
                self.assertFalse(self.fresh_exposure(102., **lost)["armed"])
                self.assertFalse(self.fresh_exposure(60.)["armed"])
        self.acquire()
        self.assertTrue(self.fresh_exposure(102.)["armed"])
        self.assertFalse(self.c.disarm()["armed"])
        self.assertFalse(self.fresh_exposure(60.)["armed"])
        self.assertEqual(self.robot.moves, [])

    def test_repeated_or_reversed_stamp_is_not_retried(self):
        for offset in (0, -1_000_000):
            with self.subTest(offset=offset):
                self.acquire()
                self.now = self.c.last_stamp+offset+60_000_000-33_333_333
                self.assertEqual(self.frame(age=60.)["status"], "stale")
                self.assertFalse(self.c.armed)
        self.assertEqual(self.robot.moves, [])

    def test_retry_window_is_bounded(self):
        self.acquire()
        states = [self.fresh_exposure(110.) for _ in range(8)]
        # 5*33.3+110 = 277 ms is held, 6*33.3+110 = 310 ms is not.
        self.assertEqual([s["armed"] for s in states], [True]*5 + [False]*3)
        self.assertEqual(states[5]["status"], "stale")
        self.assertFalse(self.fresh_exposure(60.)["armed"])
        self.assertEqual(self.robot.moves, [])

    def test_missing_frames_hold_then_disarm(self):
        self.acquire()
        self.now += 100_000_000
        self.assertTrue(self.c.late()["armed"])
        self.now += 250_000_000
        self.assertEqual(self.c.late()["status"], "stale")
        self.assertFalse(self.c.armed)

    def test_no_retry_between_steps_after_first_command(self):
        self.start()
        self.finish()
        self.assertFalse(self.robot.moving)
        self.assertTrue(self.c.armed)
        self.assertEqual(self.fresh_exposure(102.)["status"], "stale")
        self.assertFalse(self.fresh_exposure(60.)["armed"])
        self.assertEqual(len(self.robot.moves), 1)

    def test_no_old_command_after_recenter_while_waiting(self):
        self.point = self.at_pixel(15., 0.)
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.assertEqual(self.fresh_exposure(86.)["status"], "preparing")
        self.point = self.at_pixel(0., 0.)
        self.assertEqual(self.fresh_exposure(65.)["status"], "centered")
        self.assertIsNone(self.c.pending)
        self.assertEqual(self.robot.moves, [])

    def test_motion_always_checks_feedback_even_on_a_tight_frame(self):
        self.start()
        self.assertEqual(self.fresh_exposure(86.)["decision_stage"], "motion")
        self.assertEqual(self.fresh_exposure(101.)["status"], "stale")
        self.assertEqual(self.robot.stops, 1)
        self.assertFalse(self.fresh_exposure(60.)["armed"])

    def test_controller_changes_after_ik(self):
        self.acquire()
        self.c.pending.result(timeout=2.)
        self.robot.ready = lambda: False
        with self.assertRaisesRegex(RuntimeError, "Controller changed"):
            self.frame()
        self.assertEqual(self.robot.moves, [])

    def test_no_overlap_or_early_arrival_on_identical_xyz(self):
        self.start()
        self.c.started -= .06
        for _ in range(4):
            state = self.frame()
            self.assertIsNotNone(state["goal_zyz"])
        self.assertEqual(len(self.robot.moves), 1)
        self.robot.moving = False
        self.c.started -= .20
        self.assertEqual(self.frame()["status"], "cancelled")
        self.assertEqual(self.robot.stops, 1)

    def test_limits_and_motion_path(self):
        self.point = self.at_pixel(155., 0.)
        self.acquire()
        for _ in range(60):
            if self.c.pending:
                self.c.pending.result(timeout=2.)
            state = self.frame()
            if state["status"] == "angle_limit":
                break
            if self.robot.moving:
                self.finish()
        self.assertEqual(state["status"], "angle_limit")
        self.assertGreater(state["angle_deg"], 14.)
        for pos in self.robot.moves:
            self.assertLessEqual(rotation_error(tcp_pose(pos), tcp_pose(BASE)), MAX_ANGLE_DEG+1e-8)
        self.assertFalse(self.robot.moving)

    def test_uncommanded_rotation_and_tcp_drift(self):
        self.start()
        self.robot.q[-1] = np.deg2rad(.5)
        with self.assertRaisesRegex(RuntimeError, "left commanded rotation"):
            self.frame()
        self.robot.q[0] = .002
        with self.assertRaisesRegex(RuntimeError, "fixed TCP"):
            self.frame()
        self.doCleanups()
        self.assertEqual(self.robot.stops, 1)


if __name__ == "__main__":
    unittest.main()
