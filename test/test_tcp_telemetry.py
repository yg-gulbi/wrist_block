"""L0/L2. Read-only telemetry on mocked ROS services and joint states."""

from concurrent.futures import Future
import csv
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace as Record
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tcp_telemetry import Telemetry


class TestTelemetry(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.node, self.executor = Mock(), Mock()
        self.node.context.ok.return_value = False
        self.clients = {"jts": Mock(), "ext_torque": Mock()}
        self.node.create_client.side_effect = list(self.clients.values())
        self.enterContext(patch.dict(sys.modules, {
            "rclpy": Record(create_node=Mock(return_value=self.node)),
            "rclpy.executors": Record(SingleThreadedExecutor=Mock(return_value=self.executor)),
            "rclpy.qos": Record(QoSProfile=Record, ReliabilityPolicy=Record(BEST_EFFORT=1)),
            "sensor_msgs.msg": Record(JointState=Record),
            "dsr_msgs2.srv": Record(GetExternalTorque=Record(Request=Record),
                                    GetJointTorque=Record(Request=Record)),
        }))
        self.logger = Telemetry(self.folder)
        self.logger.start()
        self.addCleanup(self.logger.close)
        self.logger.worker.join(timeout=1.)
        self.assertFalse(self.logger.worker.is_alive())

    def rows(self):
        with (self.folder/"torque.csv").open() as f:
            return list(csv.DictReader(f))

    def test_six_axes_reordered_and_only_read_only_services(self):
        self.assertEqual([c.args[1] for c in self.node.create_client.call_args_list],
                         ["/dsr01/dsr_controller2/aux_control/get_joint_torque",
                          "/dsr01/dsr_controller2/aux_control/get_external_torque"])
        self.node.create_publisher.assert_not_called()
        _, topic, joint, _ = self.node.create_subscription.call_args.args
        self.assertEqual(topic, "/dsr01/joint_states")
        msg = Record(header=Record(stamp=Record(sec=20, nanosec=55)),
                     name=[f"joint_{i}" for i in range(6, 0, -1)],
                     effort=[float("nan")]*6, position=[6,5,4,3,2,1], velocity=[1,2,3,4,5,6])
        joint(msg)
        msg.name[0] = "joint_1"
        joint(msg)
        good, bad = self.rows()
        self.assertEqual((good["stamp_ns"], good["success"]), ("20000000055", "1"))
        self.assertEqual(good["torque_1"], "nan")
        self.assertEqual((good["position_rad_1"], good["velocity_rad_s_6"]), ("1", "1"))
        self.assertEqual(bad["success"], "0")
        self.assertTrue(bad["error"])

    def test_stalled_service_never_grows_backlog_or_blocks_other_readings(self):
        pending = Future()
        self.clients["jts"].call_async.return_value = pending
        complete = Future()
        complete.set_result(Record(success=True, ext_torque=list(range(6))))
        self.clients["ext_torque"].call_async.return_value = complete
        for i in range(5):
            self.logger._poll(.2*i, True)
        self.clients["jts"].call_async.assert_called_once()
        self.assertEqual(self.clients["ext_torque"].call_async.call_count, 5)
        rows = self.rows()
        self.assertEqual(sum(r["success"] == "0" for r in rows), 1)
        self.assertEqual(rows[0]["torque_6"], "5")
        self.assertEqual(rows[0]["stamp_ns"], "")
        self.assertTrue(rows[0]["request_ns"])
        pending.set_result(Record(success=True, jts=[1]*6))
        self.logger._poll(.81, False)
        self.assertEqual(self.logger.counts["jts"], 1)

    def test_unavailable_and_invalid_service_readings_are_not_zero_torques(self):
        self.clients["jts"].service_is_ready.return_value = False
        reply = Future()
        reply.set_result(Record(success=True, ext_torque=[float("nan")]*6))
        self.clients["ext_torque"].call_async.return_value = reply
        self.logger._poll(0., True)
        self.logger._poll(.01, False)
        rows = self.rows()
        self.assertEqual(len(rows), 2)
        self.assertTrue(all(r["error"] and not r["torque_2"] and r["success"] == "0" for r in rows))
        self.logger.close()
        self.logger.close()
        self.node.destroy_node.assert_called_once()
        self.executor.shutdown.assert_called_once()
        with self.assertRaises(FileExistsError):
            Telemetry(self.folder).start()
