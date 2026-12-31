"""Verify the low-speed service protocol without a ROS context or a robot."""

from pathlib import Path
import sys
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import follow_driver as driver
from calibrate import tcp_pose


Q = [-18.3, 4.2, 84.9, 90.3, 108.3, .9]
POS = [381., 228., 550., 90., 90., 0.]


class TestFollowDriver(unittest.TestCase):
    def setUp(self):
        srv = Record(**{k: Record(Request=Record) for k in driver.ENDPOINTS})
        self.node = Mock()
        self.executor = Mock()
        self.enterContext(patch.dict(sys.modules, {
            "dsr_msgs2": Record(srv=srv), "dsr_msgs2.srv": srv,
            "rclpy": Record(), "rclpy.executors": Record(
                SingleThreadedExecutor=Mock(return_value=self.executor))}))
        self.responses = {
            "CheckMotion": Record(success=True, status=0),
            "GetRobotState": Record(success=True, robot_state=1),
            "GetRobotMode": Record(success=True, robot_mode=1),
            "GetCurrentTcp": Record(success=True, info="GripperDA_v1"),
            "GetCurrentPosj": Record(success=True, pos=Q),
            "GetCurrentPosx": Record(success=True, task_pos_info=[Record(data=POS+[3.])]),
            "Fkin": Record(success=True, conv_posx=POS),
            "Ikin": Record(success=True, conv_posj=Q),
            "MoveStop": Record(success=True), "MoveLine": Record(success=True)}
        self.clients = {}
        for key, reply in self.responses.items():
            client = Mock()
            client.wait_for_service.return_value = client.service_is_ready.return_value = True
            future = client.call_async.return_value
            future.cancelled.return_value = False
            future.done.return_value = True
            future.result.return_value = reply
            self.clients[key] = client
        self.paths = {}

        def create(service, path):
            key = next(k for k, v in vars(srv).items() if v is service)
            self.paths[key] = path
            return self.clients[key]

        self.node.create_client.side_effect = create
        self.time = 0.
        self.enterContext(patch.object(driver, "monotonic", lambda: self.time))
        self.enterContext(patch.object(driver, "sleep", self.advance))
        self.robot = driver.FollowDriver(self.node)
        self.addCleanup(self.robot.close)

    def advance(self, dt):
        self.time += dt

    def request(self, name):
        return vars(self.clients[name].call_async.call_args.args[0])

    def test_settled_stream_confirms_rest_without_move_stop(self):
        np.testing.assert_allclose(self.robot.settled(), np.deg2rad(Q))
        self.clients["MoveStop"].call_async.assert_not_called()
        self.responses["GetRobotState"].robot_state = 2
        self.assertTrue(self.robot.streaming())
        with self.assertRaises(RuntimeError):
            self.robot.settled()
        self.clients["MoveStop"].call_async.assert_called_once()
        self.responses["GetRobotState"].robot_state = 3
        self.assertFalse(self.robot.streaming())

    def test_center_checker_has_no_motion_clients(self):
        self.paths.clear()
        checker = driver.FollowDriver(self.node, read_only=True)
        self.addCleanup(checker.close)
        self.assertNotIn("MoveLine", self.paths)
        self.assertNotIn("MoveStop", self.paths)
        self.assertTrue(checker.ready())
        np.testing.assert_allclose(checker.snapshot()[1], POS)
        with self.assertRaisesRegex(RuntimeError, "Read-only"):
            checker.move(POS)
        with self.assertRaisesRegex(RuntimeError, "Read-only"):
            checker.stop()
        self.clients["MoveLine"].call_async.assert_not_called()
        self.clients["MoveStop"].call_async.assert_not_called()

    def test_read_only_snapshot_and_kinematics_units(self):
        q, pos, solution = self.robot.snapshot()
        np.testing.assert_allclose(np.rad2deg(q), Q)
        np.testing.assert_allclose(pos, POS)
        self.assertIs(type(solution), int)
        self.assertEqual(solution, 3)
        np.testing.assert_allclose(self.robot.fk(q), tcp_pose(POS))
        np.testing.assert_allclose(self.request("Fkin")["pos"], Q)
        self.assertEqual(self.request("GetCurrentPosx"), dict(ref=0))
        np.testing.assert_allclose(self.robot.ik(pos, solution), q)
        self.assertEqual(self.request("Ikin"), dict(ref=0, sol_space=3, pos=POS))
        self.clients["MoveLine"].call_async.assert_not_called()
        self.clients["MoveStop"].call_async.assert_not_called()

    def test_snapshot_rejects_changed_or_invalid_feedback(self):
        for key, field, value in (
                ("CheckMotion", "status", 2), ("GetRobotMode", "robot_mode", 0),
                ("GetRobotState", "robot_state", 5), ("GetCurrentTcp", "info", "Other"),
                ("GetCurrentPosj", "pos", [np.nan]*6),
                ("GetCurrentPosx", "task_pos_info", []),
                ("GetCurrentPosx", "task_pos_info", [Record(data=POS+[3.2])]),
                ("Fkin", "conv_posx", [382.2]+POS[1:]),
                ("Fkin", "conv_posx", POS[:5]+[.11])):
            with self.subTest(key=key, field=field), patch.object(self.responses[key], field, value):
                with self.assertRaises((RuntimeError, ValueError)):
                    self.robot.snapshot()
        self.clients["CheckMotion"].call_async.return_value.result.side_effect = [
            self.responses["CheckMotion"], Record(success=True, status=2)]
        with self.assertRaisesRegex(RuntimeError, "moved during"):
            self.robot.snapshot()
        self.clients["MoveLine"].call_async.assert_not_called()

    def test_fixed_command_limits_and_endpoints(self):
        self.robot.move(POS)
        self.assertEqual(self.paths["MoveLine"], "/dsr01/dsr_controller2/motion/move_line")
        self.assertEqual(self.paths["MoveStop"], "/dsr01/dsr_controller2/motion/move_stop")
        self.assertEqual(self.request("MoveLine"), dict(
            pos=POS, vel=[20., 5.], acc=[100., 20.], time=0., radius=0.,
            ref=0, mode=0, blend_type=0, sync_type=1))
        self.clients["MoveLine"].call_async.assert_called_once()
        self.assertAlmostEqual(self.executor.spin_until_future_complete.call_args.kwargs["timeout_sec"], .06)
        self.robot.close()
        self.executor.remove_node.assert_called_once_with(self.node)
        self.executor.shutdown.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.robot.move(POS)
        self.clients["MoveLine"].call_async.assert_called_once()

    def test_block_uses_separate_limits_only_when_explicitly_selected(self):
        self.robot.move(POS, block=True)
        self.assertEqual(self.request("MoveLine"), dict(
            pos=POS, vel=[50., 5.], acc=[250., 20.], time=0., radius=0.,
            ref=0, mode=0, blend_type=0, sync_type=1))
        self.robot.move(POS)
        self.assertEqual(self.request("MoveLine")["vel"], [20., 5.])
        self.assertEqual(self.request("MoveLine")["acc"], [100., 20.])

    def test_unavailable_stop_prevents_move(self):
        self.clients["MoveStop"].wait_for_service.return_value = False
        with self.assertRaisesRegex(RuntimeError, "move_stop"):
            driver.FollowDriver(self.node)
        self.clients["MoveStop"].service_is_ready.return_value = False
        with self.assertRaisesRegex(RuntimeError, "move_stop"):
            self.robot.move(POS)
        self.clients["MoveLine"].call_async.assert_not_called()

    def test_malformed_values_and_controller_failure(self):
        for solution in (-1, 8, True, 2.5):
            with self.assertRaises(ValueError):
                self.robot.ik(POS, solution)
        self.clients["Ikin"].call_async.assert_not_called()
        with self.assertRaises(ValueError):
            self.robot.move([np.inf]*6)
        self.clients["MoveLine"].call_async.assert_not_called()
        self.responses["Ikin"].conv_posj = [np.nan]*6
        with self.assertRaises(ValueError):
            self.robot.ik(POS, 3)
        self.responses["CheckMotion"].status = -1
        with self.assertRaises(RuntimeError):
            self.robot.idle()
        for status in (1, 2):
            self.responses["CheckMotion"].status = status
            self.assertFalse(self.robot.idle())
        self.responses["MoveLine"].success = False
        with self.assertRaisesRegex(RuntimeError, "MoveLine failed"):
            self.robot.move(POS)
        self.clients["MoveLine"].call_async.assert_called_once()

    def test_timeout_or_late_reply_is_unknown_and_never_retried(self):
        client = self.clients["MoveLine"]
        for done, cancelled, latency in ((False, False, .06), (True, True, 0.), (True, False, .061)):
            with self.subTest(done=done, cancelled=cancelled):
                client.reset_mock()
                client.call_async.return_value.done.return_value = done
                client.call_async.return_value.cancelled.return_value = cancelled
                self.executor.spin_until_future_complete.side_effect = lambda *a, **kw: self.advance(latency)
                with self.assertRaisesRegex(RuntimeError, "state unknown"):
                    self.robot.move(POS)
                client.call_async.assert_called_once()
                client.remove_pending_request.assert_called_once_with(client.call_async.return_value)

    def test_stop_waits_for_idle_and_stable_feedback(self):
        self.clients["CheckMotion"].call_async.return_value.result.side_effect = [
            Record(success=True, status=k) for k in [2, 0, 0, 0]]
        self.clients["GetCurrentPosj"].call_async.return_value.result.side_effect = [
            Record(success=True, pos=[1.]*6), Record(success=True, pos=Q), Record(success=True, pos=Q)]
        self.robot.stop()
        self.assertEqual(self.request("MoveStop"), dict(stop_mode=1))
        self.clients["MoveStop"].call_async.assert_called_once()
        self.assertEqual(self.clients["GetCurrentPosj"].call_async.call_count, 3)
        self.assertAlmostEqual(self.time, .12)

    def test_stop_failure_and_failure_to_settle_are_explicit(self):
        for success in (False, True):
            self.clients["MoveStop"].reset_mock()
            self.responses["MoveStop"].success = success
            self.responses["CheckMotion"].status = 2
            with self.assertRaisesRegex(RuntimeError, "STOP UNCONFIRMED"):
                self.robot.stop()
            self.clients["MoveStop"].call_async.assert_called_once()
            self.assertLess(self.time, 1.)

    def test_goal_stream_is_optional_and_needs_a_listening_driver(self):
        self.node.create_publisher.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "not enabled"):
            self.robot.stream(POS, 50., 250.)
        messages = Record(ServolStream=Record)
        with patch.dict(sys.modules, {"dsr_msgs2.msg": messages}):
            publisher = self.node.create_publisher.return_value
            publisher.get_subscription_count.return_value = 0
            with self.assertRaisesRegex(RuntimeError, "servol_stream"):
                driver.FollowDriver(self.node, stream=True)
            publisher.get_subscription_count.return_value = 1
            robot = driver.FollowDriver(self.node, stream=True)
            self.addCleanup(robot.close)
        self.assertEqual(self.node.create_publisher.call_args.args[1], "/dsr01/dsr_controller2/servol_stream")
        robot.stream(POS, 50., 250.)
        self.assertEqual(vars(publisher.publish.call_args.args[0]),
                         dict(pos=POS, vel=[50., 5.], acc=[250., 20.], time=driver.NO_TIME))
        with self.assertRaises(ValueError):
            robot.stream([float("nan")]*6, 50., 250.)
        publisher.publish.assert_called_once()

if __name__ == "__main__":
    unittest.main()
