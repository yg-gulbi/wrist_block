"""Run the opt-in live GUI loop with fake services, sensors, keyboard and clock."""

import csv
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, call, patch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import live_observe as live
from follow_demo import geometry
from live_follow import LiveFollow
from prepare import tcp_pose


START = 1_790_000_000_000_000_001
HELD = dict(state="held", track_id=8, apple=(10, 20, 30, 40, .93), source="NanoTrack",
            people=[(1, 2, 60, 90, .98)], wrists=[(15, 27, .91)], roi=None,
            xyz=[.35, 1.25, .54], at_hand=True, in_view=True, pose_checked=True, predicted=None)
IDLE = dict(status="idle", samples=0, stable=0, ballistic=False, inside_tcp=None,
            target=None, remaining_ms=None, contact_s=None, rms_m=None, uncertainty_m=None,
            velocity=None, az_mps2=None)


class TestLiveObserve(unittest.TestCase):
    def setUp(self):
        self.out = Path(self.enterContext(TemporaryDirectory()))
        self.data = self.out / "data"
        self.geometry = {"joint_reference": [0.]*6}
        self.model, self.arm = object(), object()
        self.ros, self.service, self.node = Mock(), Mock(), Mock()
        self.ros.create_node.side_effect = [self.service, self.node]
        self.clock = self.node.get_clock.return_value
        self.clock.ros_time_is_active = False
        self.cv = Mock(EVENT_LBUTTONDOWN=1, EVENT_RBUTTONDOWN=2)
        self.cv.getWindowProperty.return_value = 1
        self.inputs = Mock(dropped=2)
        self.inputs.take.side_effect = self.frame
        self.driver, self.control = Mock(), Mock(armed=False)
        self.control.update.side_effect = self.command
        self.control.disarm.side_effect = self.disarm
        self.control.late.side_effect = lambda: self.disarm("stale")
        self.control.close.side_effect = self.disarm
        self.tracker, self.fit = Mock(), Mock()
        self.tracker.update.side_effect = lambda *args: dict(HELD)
        self.fit.update.return_value = IDLE
        self.fit.finish.side_effect = lambda estimate, stamp, age: estimate
        self.wall = 0.
        self.index = 0
        self.enterContext(patch.dict(sys.modules, {"rclpy": self.ros}))
        self.enterContext(patch.multiple(live, cv2=self.cv, draw=Mock(), signal=Mock(),
                                         monotonic=lambda: self.wall, Inputs=Mock(return_value=self.inputs),
                                         FollowDriver=Mock(return_value=self.driver),
                                         LiveFollow=Mock(return_value=self.control),
                                         CenterFollow=Mock(return_value=self.control),
                                         AppleTracker=Mock(return_value=self.tracker),
                                         FlightPredictor=Mock(return_value=self.fit)))
        self.printed = self.enterContext(patch("builtins.print"))
        self.teardown = Mock()
        self.teardown.attach_mock(self.driver.stop, "stop")
        self.teardown.attach_mock(self.driver.close, "close")
        self.teardown.attach_mock(self.node.destroy_node, "sensors")
        self.teardown.attach_mock(self.service.destroy_node, "services")
        self.teardown.attach_mock(self.cv.destroyWindow, "window")

    def frame(self):
        stamp = START + self.index*33_333_333
        self.clock.now.return_value.nanoseconds = stamp + 55_000_000
        self.index += 1
        return stamp, object(), object(), object()

    def status(self, status, blocking=False):
        return dict(status=status, armed=self.control.armed, block=self.block,
                    tcp=[.38, .23, .55], goal=[.384, .23, .55] if self.control.armed else None,
                    need_ms=300. if blocking else None, left_ms=335. if blocking else None)

    def command(self, stamp, result, fit, *, enable):
        self.control.armed |= enable
        if not self.control.armed:
            return self.status("disarmed")
        if self.block and fit["ballistic"]:
            return self.status("blocking", blocking=True)
        return self.status("following")

    def disarm(self, reason="stopped"):
        if self.control.armed:
            self.driver.stop()
        self.control.armed = False
        return self.status(reason)

    def loop(self, keys, *, block=False):
        self.block = block
        self.cv.waitKey.side_effect = keys
        rc = live.observe_live(self.model, self.geometry, self.out, self.arm, block=block)
        self.assertEqual(rc, 0)
        live.CenterFollow.assert_not_called()
        live.FollowDriver.assert_called_once_with(self.service)
        live.Inputs.assert_called_once_with(self.node, self.geometry["joint_reference"], moving=True)
        self.assertIs(live.LiveFollow.call_args.kwargs["block"], block)
        self.assertIs(self.tracker.base_color, self.control.camera.return_value)
        self.assertEqual({f.name for f in self.data.iterdir()}, {"summary.json", "decisions.csv"})
        with (self.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(None not in row and None not in row.values() for row in rows))
        summary = json.loads((self.data / "summary.json").read_text())
        self.assertEqual(summary["frames"], len(rows))
        self.assertFalse(summary["center_mode"])
        self.assertNotIn("dispatch_count", summary)
        for key in ("stale_by_stage", "retry_by_stage", "stage_ms"):
            self.assertNotIn(key, summary)
        self.assertTrue(all(row["late_retry"] == "0" for row in rows))
        self.assertTrue(all(float(row[key]) >= 0. for row in rows
                            for key in ("camera_ms", "vision_ms", "control_ms")))
        self.assertTrue(all(row["decision_age_ms"] == row["decision_stage"] == "" for row in rows))
        self.assertTrue(all(row["center_mode"] == "0" and not row["error_u_px"] for row in rows))
        return rows, summary

    def test_center_and_block_are_incompatible_before_ros_setup(self):
        with self.assertRaisesRegex(ValueError, "blocking"):
            live.observe_live(self.model, self.geometry, self.out, self.arm, block=True, center_mode=True)
        self.ros.create_node.assert_not_called()
        live.FollowDriver.assert_not_called()
        self.assertFalse(self.data.exists())

    def test_smooth_needs_centering_and_uses_one_driver(self):
        with self.assertRaisesRegex(ValueError, "centering"):
            live.observe_live(self.model, self.geometry, self.out, self.arm, block=False, smooth_speed=2.)
        import smooth_follow
        publish = object()
        with (patch.object(smooth_follow, "SmoothCenter", Mock(return_value=self.control)) as control,
              patch.object(smooth_follow, "speedl_publisher", Mock(return_value=publish)) as publisher):
            self.block = False
            self.cv.waitKey.side_effect = [ord("q")]
            live.observe_live(self.model, self.geometry, self.out, self.arm, block=False,
                              center_mode=True, smooth_speed=2.)
        publisher.assert_called_once_with(self.node)
        self.assertEqual(control.call_args.kwargs["speed"], 2.)
        self.assertIs(control.call_args.kwargs["publish"], publish)
        live.FollowDriver.assert_called_once_with(self.service)
        live.CenterFollow.assert_not_called()
        self.control.close.assert_called_once()

    def resume_run(self, keys, states, smooth_speed=2.):
        """Return the enable flag of every frame. Any state but held ends following."""
        import smooth_follow
        self.block = False
        self.ros.create_node.side_effect = [self.service, self.node, Mock()]
        self.cv.waitKey.side_effect = keys
        self.tracker.update.side_effect = [dict(HELD, state=s, at_hand=s == "held") for s in states]
        self.inputs.take.side_effect = lambda: (self.frame()[0], np.zeros((8, 8, 3), np.uint8), None, None)
        enabled = []

        def center(stamp, result, fit, *, enable):
            enabled.append(bool(enable))
            if self.control.armed and result["state"] != "held":
                return self.disarm("released")
            self.control.armed |= enable
            return self.status("centering" if self.control.armed else "disarmed")

        self.control.update.side_effect = center
        with (patch.object(smooth_follow, "SmoothCenter", Mock(return_value=self.control)),
              patch.object(smooth_follow, "speedl_publisher", Mock())):
            live.observe_live(self.model, self.geometry, self.out, self.arm, block=False,
                              center_mode=True, smooth_speed=smooth_speed)
        return enabled

    def test_smooth_resumes_after_loss_without_a_key(self):
        states = ["held", "held", "separated", "waiting_ball", "held", "held"]
        self.assertEqual(self.resume_run([-1]*6+[ord("q")], states), [True, False, False, False, True, False])
        self.assertEqual(self.driver.stop.call_count, 2)   # the loss and the exit

    def test_stepwise_centering_still_needs_restart_after_loss(self):
        states = ["held", "held", "separated", "held", "held"]
        self.assertEqual(self.resume_run([-1]*5+[ord("q")], states, None), [True]+[False]*4)

    def test_smooth_space_stays_stopped_until_restart(self):
        states = ["held"]*6
        self.assertEqual(self.resume_run([-1, 32, -1, -1, ord("r"), -1, ord("q")], states),
                         [True, False, False, False, True, False])

    def test_smooth_space_while_waiting_after_loss_cancels_resume(self):
        states = ["held", "separated", "waiting_ball", "held", "held"]
        self.assertEqual(self.resume_run([-1, -1, 32, -1, -1, ord("q")], states), [True]+[False]*4)

    def test_center_requires_independent_read_only_checker(self):
        checker_node = Mock()
        self.ros.create_node.side_effect = [self.service, self.node, checker_node]
        live.FollowDriver.side_effect = [self.driver, RuntimeError("checker unavailable")]
        with self.assertRaisesRegex(RuntimeError, "checker unavailable"):
            live.observe_live(self.model, self.geometry, self.out, self.arm, block=False, center_mode=True)
        self.assertEqual(live.FollowDriver.call_args_list,
                         [call(self.service), call(checker_node, read_only=True)])
        live.LiveFollow.assert_not_called()
        live.CenterFollow.assert_not_called()
        self.driver.move.assert_not_called()
        self.driver.close.assert_called_once()
        checker_node.destroy_node.assert_called_once()

    def test_held_center_camera_inputs_latched_stop_and_diagnostics(self):
        self.block = False
        checker_node, checker = Mock(), Mock()
        self.ros.create_node.side_effect = [self.service, self.node, checker_node]
        live.FollowDriver.side_effect = [self.driver, checker]
        self.teardown.attach_mock(checker.close, "checker")
        self.teardown.attach_mock(checker_node.destroy_node, "checker_node")
        image = np.zeros((480, 640, 3), np.uint8)
        k = (410., 411., 315., 244.)
        self.inputs.take.side_effect = lambda: (self.frame()[0], image, None, k)
        self.tracker.update.side_effect = ([dict(HELD) for _ in range(8)]
                                           + [dict(HELD, state="separated", at_hand=False), dict(HELD)])
        self.cv.waitKey.side_effect = [-1]*6 + [32, -1, -1, ord("r"), ord("q")]

        def center(stamp, result, fit, *, enable):
            self.assertIs(result["k"], k)
            self.assertEqual(result["image_size"], (640, 480))
            self.assertEqual(fit, IDLE)
            self.control.armed |= enable
            state = "centering" if self.index >= 6 else "acquiring"
            turning = self.control.armed and state == "centering"
            return dict(status=state if self.control.armed else "disarmed", center_mode=True,
                        armed=self.control.armed, block=False, tcp=[.38, .23, .55],
                        error_px=[-300., -210.] if self.control.armed else None, band_px=24.,
                        goal_zyz=[88.5, 90., 90.5] if turning else None, angle_deg=1.1,
                        dispatch_age_ms=61.5 if turning else None)

        self.control.update.side_effect = center
        rc = live.observe_live(self.model, self.geometry, self.out, self.arm, block=False, center_mode=True)
        self.assertEqual(rc, 0)
        live.LiveFollow.assert_not_called()
        live.FlightPredictor.assert_not_called()
        self.assertEqual(live.FollowDriver.call_args_list, [call(self.service), call(checker_node, read_only=True)])
        self.assertIs(live.CenterFollow.call_args.kwargs["checker"], checker)
        self.assertIs(live.CenterFollow.call_args.args[2], self.driver)
        self.assertEqual(self.teardown.mock_calls, [call.stop(), call.stop(), call.checker(),
                         call.checker_node(), call.window(live.WINDOW), call.sensors(), call.close(), call.services()])
        summary = json.loads((self.data / "summary.json").read_text())
        self.assertTrue(summary["center_mode"])
        self.assertFalse(summary["block_enabled"])
        self.assertEqual(summary["dispatch_count"], 2)
        self.assertEqual(summary["stale_by_stage"], {})
        self.assertEqual(summary["states"], {"held": 9, "separated": 1})
        with (self.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertTrue(all(None not in r and None not in r.values() for r in rows))
        self.assertTrue(all(r["prediction_status"] == "idle" and r["ballistic"] == "0"
                            and r["center_mode"] == "1" and r["block_enabled"] == "0" for r in rows))
        self.assertEqual([r["auto_wait"] for r in rows[:6]], ["1"]*5 + ["0"])
        self.assertEqual([r["live_armed"] for r in rows[6:]], ["0", "0", "0", "1"])
        self.assertEqual(rows[5]["live_status"], "centering")
        self.assertEqual([rows[5][key] for key in ("error_u_px", "error_v_px", "band_px",
                         "goal_a_deg", "goal_b_deg", "goal_c_deg", "angle_deg", "dispatch_age_ms")],
                         ["-300.0", "-210.0", "24.0", "88.5", "90.0", "90.5", "1.1", "61.5"])
        for field in ("error_u_px", "error_v_px", "goal_a_deg", "goal_b_deg", "goal_c_deg", "dispatch_age_ms"):
            self.assertEqual(rows[6][field], "")
        for notice in ("CENTER HELD", "1.25 deg", "5 deg/s", "15 deg", "No flight move"):
            self.assertIn(notice, str(self.printed.call_args_list))

    def test_center_decision_age_and_stale_stage_diagnostics(self):
        self.block = False
        self.ros.create_node.side_effect = [self.service, self.node, Mock()]
        live.FollowDriver.side_effect = [self.driver, Mock()]
        image = np.zeros((480, 640, 3), np.uint8)
        self.inputs.take.side_effect = lambda: (self.frame()[0], image, None, (410., 411., 315., 244.))
        self.cv.waitKey.side_effect = [-1]*5 + [ord("q")]
        state = dict(armed=False, center_mode=True, tcp=[.38, .23, .55])
        self.control.update.side_effect = [
            dict(state, armed=True, status="centering", dispatch_age_ms=62., decision_age_ms=61.2,
                 decision_stage="dispatch"),
            dict(state, status="stale", decision_age_ms=108.4, decision_stage="feedback"),
            dict(state, status="stale", decision_age_ms=119., decision_stage="feedback"),
            dict(state, status="stale", decision_age_ms=110.5, decision_stage="dispatch"),
            dict(state, status="stale"),
        ]
        live.observe_live(self.model, self.geometry, self.out, self.arm, block=False, center_mode=True)
        with (self.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        fields = ("age_ms", "dispatch_age_ms", "decision_age_ms", "decision_stage")
        self.assertEqual([[r[k] for k in fields] for r in rows],
                         [["55.0", "62.0", "61.2", "dispatch"], ["55.0", "", "108.4", "feedback"],
                          ["55.0", "", "119.0", "feedback"], ["55.0", "", "110.5", "dispatch"],
                          ["55.0", "", "", ""]])
        summary = json.loads((self.data / "summary.json").read_text())
        self.assertEqual(summary["dispatch_count"], 1)
        self.assertEqual(summary["stale_by_stage"], {"feedback": 2, "dispatch": 1, "unknown": 1})
        notices = str(self.printed.call_args_list)
        self.assertIn("stage dispatch | decision age 61.2 ms", notices)
        self.assertIn("stage feedback | decision age 108.4 ms", notices)
        self.assertNotIn("119.0 ms", notices)

    def test_automatic_held_then_space_and_quit(self):
        self.tracker.update.side_effect = [dict(HELD, state="acquiring"), dict(HELD), dict(HELD)]
        rows, summary = self.loop([-1, -1, 32, ord("q")])
        self.assertEqual([c.kwargs["enable"] for c in self.control.update.call_args_list],
                         [False, True, False])
        self.control.disarm.assert_called_once_with()
        self.tracker.reset.assert_not_called()
        self.control.close.assert_called_once_with()
        self.driver.stop.assert_called_once_with()
        self.assertEqual(self.control.camera.call_args_list,
                         [call(START + i*33_333_333) for i in range(3)])
        self.assertEqual(summary["live_statuses"], {"following": 1, "disarmed": 2})
        self.assertEqual(summary["dropped"], 2)
        self.assertFalse(summary["block_enabled"])
        self.assertEqual([r["live_armed"] for r in rows], ["0", "1", "0"])
        self.assertEqual(rows[0]["stamp_s"], "1790000000.000000001")
        self.assertEqual(rows[1]["state"], "held")
        self.assertEqual(rows[1]["age_ms"], "55.0")
        self.assertEqual(rows[1]["live_status"], "following")
        self.assertEqual(rows[1]["block_enabled"], "0")
        self.assertEqual(rows[1]["x_m"], "0.35")
        self.assertEqual(rows[1]["tcp_x_m"], "0.38")
        self.assertEqual(rows[1]["goal_x_m"], "0.384")
        self.assertEqual(rows[2]["goal_x_m"], "")
        self.assertFalse(any(key.startswith("sim_") for key in rows[1]))
        self.assertTrue(all("live" in c.args[1] and "motion" not in c.args[1]
                            for c in live.draw.call_args_list))

    def test_stop_stays_latched_until_explicit_restart(self):
        rows, _ = self.loop([-1, 32, -1, -1, ord("r"), ord("q")])
        self.assertEqual([r["live_armed"] for r in rows], ["1", "0", "0", "0", "1"])
        self.tracker.reset.assert_called_once()

    def test_no_key_real_state_machine_waits_then_follows_once_and_latches_loss(self):
        # Keep the real acquisition and motion guards. Only the plant and
        # camera are fakes. The stationary fake never completes its first step.
        self.geometry = dict(geometry(), joint_reference=np.zeros(6))
        pos = np.array([380., 230., 550., 90., 90., 90.])
        self.arm = Mock(lower=-np.ones(6), upper=np.ones(6))
        self.arm.fk.side_effect = self.driver.fk.side_effect = lambda q: tcp_pose(pos+1000*q)
        self.driver.ik.side_effect = lambda point, branch: (point-pos)*.001
        self.driver.snapshot.return_value = (np.zeros(6), pos, 1)
        self.driver.idle.return_value = True
        self.inputs.at.return_value = np.zeros(6)
        self.inputs.latest_joints.return_value = (START, np.zeros(6))
        self.inputs.joint_ns = START
        live.LiveFollow.side_effect = LiveFollow
        frames = ([dict(HELD) for _ in range(6)]
                  + [dict(HELD, xyz=[.38, 1.25, .54]) for _ in range(2)]
                  + [dict(HELD, state="track_lost", track_id=None)]
                  + [dict(HELD, track_id=9) for _ in range(9)])
        self.tracker.update.side_effect = frames
        self.cv.waitKey.side_effect = [-1]*len(frames) + [ord("q")]
        live.observe_live(self.model, self.geometry, self.out, self.arm, block=True)
        with (self.data / "decisions.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual([r["live_status"] for r in rows[:9]],
                         ["acquiring"]*5 + ["holding", "holding", "following", "lost"])
        self.assertTrue(all(r["live_armed"] == r["auto_wait"] == "0" for r in rows[8:]))
        self.driver.move.assert_called_once()
        self.driver.stop.assert_called_once()

    def test_block_transition_and_quit_stop_before_destroy(self):
        flight = dict(HELD, state="separated", at_hand=False)
        fit = dict(IDLE, status="confirmed", samples=6, stable=3, ballistic=True, inside_tcp=True,
                   target=[.384, .23, .55], remaining_ms=355., velocity=[0., -2.45, -.7])
        self.tracker.update.side_effect = [dict(HELD), dict(HELD), flight]
        self.fit.update.side_effect = [IDLE, IDLE, fit]
        rows, summary = self.loop([-1, -1, -1, ord("Q")], block=True)
        self.assertEqual(summary["states"], {"held": 2, "flight": 1})
        self.assertTrue(summary["block_enabled"])
        last = rows[-1]
        self.assertEqual(last["block_enabled"], "1")
        self.assertEqual(last["prediction_status"], "confirmed")
        self.assertEqual(last["live_status"], "blocking")
        self.assertEqual(last["target_x_m"], "0.384")
        self.assertEqual(last["need_ms"], "300.0")
        self.assertEqual(last["left_ms"], "335.0")
        self.assertEqual(last["remaining_ms"], "355.0")
        self.assertEqual(self.teardown.mock_calls,
                         [call.stop(), call.window(live.WINDOW), call.sensors(), call.close(), call.services()])

    def test_unconfirmed_hand_or_invalid_depth_cannot_start(self):
        self.tracker.update.side_effect = [dict(HELD, pose_checked=False), dict(HELD, at_hand=False),
                                           dict(HELD, xyz=None), dict(HELD, source="click")]
        rows, _ = self.loop([-1, -1, -1, -1, 27])
        self.assertTrue(all(r["live_armed"] == "0" for r in rows))
        self.assertTrue(all(r["auto_wait"] == "1" for r in rows))
        self.driver.stop.assert_not_called()

    def test_armed_click_reselection_ignored_and_right_click_resets(self):
        keys = iter([-1, -1, -1, -1, ord("q")])

        def keyboard(_):
            event = {0: self.cv.EVENT_LBUTTONDOWN, 2: self.cv.EVENT_LBUTTONDOWN,
                     3: self.cv.EVENT_RBUTTONDOWN}.get(self.index)
            if event is not None:
                mouse = self.cv.setMouseCallback.call_args.args[1]
                mouse(event, 10+self.index, 45, 0, None)
            return next(keys)

        rows, _ = self.loop(keyboard)
        self.tracker.select.assert_called_once_with(10, 45)
        self.tracker.reset.assert_called_once_with()
        self.driver.stop.assert_called_once_with()
        self.assertEqual([r["live_armed"] for r in rows], ["1", "1", "1", "0"])

    def test_interrupt_preserves_records_and_stops_before_ros_cleanup(self):
        rows, _ = self.loop([-1, -1, KeyboardInterrupt])
        self.assertEqual(len(rows), 2)
        self.assertEqual(self.teardown.mock_calls,
                         [call.stop(), call.window(live.WINDOW), call.sensors(), call.close(), call.services()])

    def test_missing_frame_stops_and_redraws_without_logging_a_fake_sample(self):
        def take():
            if self.index == 2:
                self.wall += .11
                return None
            return self.frame()

        self.inputs.take.side_effect = take
        rows, _ = self.loop([-1, -1, -1, ord("q")])
        self.control.late.assert_called_once_with()
        self.control.disarm.assert_not_called()
        self.driver.stop.assert_called_once_with()
        self.assertEqual(len(rows), 2)
        expired = live.draw.call_args.args[1]
        self.assertEqual(expired["state"], "track_lost")
        self.assertEqual(expired["live"]["status"], "stale")
        self.assertIsNone(expired["live"]["goal"])
        self.assertIsNone(expired["xyz"])

    def center_setup(self):
        self.block = False
        self.ros.create_node.side_effect = [self.service, self.node, Mock()]
        live.FollowDriver.side_effect = [self.driver, Mock()]

    def test_center_stage_times_and_retry_are_appended(self):
        self.assertEqual(live.FIELDS[-3:], ["rate_x_dps", "rate_y_dps", "rate_z_dps"])
        self.assertEqual(live.FIELDS[-8:-3], ["decision_stage", "late_retry", "camera_ms", "vision_ms", "control_ms"])
        self.center_setup()
        image, clock = np.zeros((480, 640, 3), np.uint8), [0.]
        self.inputs.take.side_effect = lambda: (self.frame()[0], image, None, (410., 411., 315., 244.))

        def spend(ms, value):
            clock[0] += ms*.001
            return value

        self.control.camera.side_effect = lambda stamp: spend(4., object())
        self.tracker.update.side_effect = lambda *args: spend(30., dict(HELD))
        state = dict(armed=True, center_mode=True, tcp=[.38, .23, .55], status="preparing")
        states = iter([dict(state, decision_stage="plan"),
                       dict(state, decision_stage="input", decision_age_ms=102.049, late_retry=True)])
        self.control.update.side_effect = lambda *args, **kw: spend(7., next(states))
        self.cv.waitKey.side_effect = [-1, -1, ord("q")]
        with patch.object(live, "perf_counter", lambda: clock[0]):
            live.observe_live(self.model, self.geometry, self.out, self.arm, block=False, center_mode=True)
        with (self.data / "decisions.csv").open() as f:
            rows = list(csv.DictReader(f))
        self.assertEqual([[r[k] for k in ("late_retry", "camera_ms", "vision_ms", "control_ms")] for r in rows],
                         [["0", "4.0", "30.0", "7.0"], ["1", "4.0", "30.0", "7.0"]])
        summary = json.loads((self.data / "summary.json").read_text())
        self.assertEqual(summary["retry_by_stage"], {"input": 1})
        self.assertEqual(summary["stale_by_stage"], {})
        self.assertEqual(summary["stage_ms"]["vision"], {"p50": 30., "p95": 30.})

    def test_center_retry_is_rechecked_while_camera_is_silent(self):
        self.center_setup()
        image = np.zeros((480, 640, 3), np.uint8)

        def take():
            if self.index == 1:
                self.wall += .11
                return None
            return self.frame()[0], image, None, (410., 411., 315., 244.)

        self.inputs.take.side_effect = take
        held = dict(armed=True, status="preparing", tcp=[.38, .23, .55], late_retry=True)
        self.control.late.side_effect = [dict(held), dict(held), dict(held, armed=False, status="stale")]
        self.cv.waitKey.side_effect = [-1]*6 + [ord("q")]
        live.observe_live(self.model, self.geometry, self.out, self.arm, block=False, center_mode=True)
        self.assertEqual(self.control.late.call_count, 3)
        self.assertEqual(live.draw.call_args.args[1]["live"]["status"], "stale")

    def test_failure_while_armed_stops_before_cleanup_and_preserves_summary(self):
        self.control.camera.side_effect = [object(), object(), RuntimeError("fk timeout")]
        with self.assertRaisesRegex(RuntimeError, "fk timeout"):
            self.loop([-1, -1, -1])
        self.control.close.assert_called_once_with()
        self.assertEqual(self.teardown.mock_calls,
                         [call.stop(), call.window(live.WINDOW), call.sensors(), call.close(), call.services()])
        summary = json.loads((self.data / "summary.json").read_text())
        self.assertEqual(summary["frames"], 2)
        self.assertEqual(summary["live_statuses"]["following"], 2)

    def test_ros_simulated_time_rejected_before_start(self):
        self.clock.ros_time_is_active = True
        with self.assertRaisesRegex(RuntimeError, "system clock"):
            self.loop([])
        live.LiveFollow.assert_not_called()
        self.assertEqual(self.teardown.mock_calls, [call.sensors(), call.close(), call.services()])


if __name__ == "__main__":
    unittest.main()
