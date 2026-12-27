"""B1. Real RGB-D pairing in a receiver thread, fake ROS callbacks only."""

from pathlib import Path
from queue import Empty, Queue
import sys
from threading import Event, get_ident
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from test_rgb_input import MS, T0, header, image, joint
from tcp_input import Inputs, LatestInputs, StreamPause


class TestLatestInputs(unittest.TestCase):
    def setUp(self):
        self.callbacks = Queue()
        self.executor = Mock()
        self.executor.spin_once.side_effect = self.spin
        self.now = SimpleNamespace(nanoseconds=T0+22*MS)
        self.node = SimpleNamespace(context=object(), get_clock=lambda: SimpleNamespace(now=lambda: self.now))
        executor = SimpleNamespace(SingleThreadedExecutor=Mock(return_value=self.executor))
        self.enterContext(patch.dict(sys.modules, {"rclpy.executors": executor}))
        self.enterContext(patch.object(Inputs, "_subscribe"))
        self.wall_ns = 999*MS
        self.enterContext(patch("tcp_input.monotonic_ns", side_effect=lambda: self.wall_ns))
        self.source = LatestInputs(self.node, np.arange(1., 7.))
        self.info = SimpleNamespace(header=header(), width=2, height=2,
                                    p=[900., 0., 1., 0., 0., 902., 1., 0., 0., 0., 1., 0.])

    def spin(self, timeout_sec):
        try:
            callback = self.callbacks.get(timeout=timeout_sec)
        except Empty:
            return
        self.worker_id = get_ident()
        callback(self.source._inputs)

    def deliver(self, callback):
        done = Event()
        self.callbacks.put(callback)
        # The next callback proves the previous pair was published.
        self.callbacks.put(lambda _: done.set())
        self.assertTrue(done.wait(timeout=1.))

    def pair(self, t):
        def callback(raw):
            raw.camera(self.info)
            raw.joint(joint(t))
            raw.color(image(t))
            raw.depth(image(t, True))
        self.deliver(callback)

    def test_worker_replaces_unconsumed_pairs_and_keeps_exposure_snapshot(self):
        with self.source as sensor:
            self.assertIsNone(sensor.take())
            self.deliver(lambda raw: raw.camera(self.info))
            self.deliver(lambda raw: raw.joint(joint(0)))
            self.deliver(lambda raw: raw.color(image(10*MS)))
            self.deliver(lambda raw: raw.depth(image(10*MS, True)))
            self.assertIsNone(sensor.take())  # no joint after the exposure yet
            after = joint(20*MS)
            after.position[0] += .002
            self.deliver(lambda raw: raw.joint(after))
            self.assertNotEqual(get_ident(), self.worker_id)
            self.wall_ns += 3*MS
            self.now.nanoseconds += 3*MS
            stamp, _, depth, _ = sensor.take()
            self.assertEqual(stamp, T0+10*MS)
            self.assertEqual(depth[0, 1], 1000)
            self.assertAlmostEqual(sensor.queue_ms, 3.)
            self.assertAlmostEqual(sensor.pair_age_ms, 12.)
            for t in (30, 40, 50):
                self.now.nanoseconds = T0+(t+1)*MS
                self.pair(t*MS)
            # Evict the first sample from Inputs' rolling joint history.
            self.now.nanoseconds = T0+90*MS
            self.deliver(lambda raw: [raw.joint(joint(t*MS)) for t in range(51, 91)])
            self.assertEqual(sensor.joint_ns, T0+90*MS)
            self.assertEqual(sensor.overwritten, 2)
            self.assertEqual(sensor.dropped, 0)
            self.assertAlmostEqual(sensor.at(stamp)[5], 6.001)
            sensor.at(stamp)[:] = 0.
            self.assertAlmostEqual(sensor.at(stamp)[5], 6.001)
            sensor.latest_joints()[1][:] = 0.
            self.assertAlmostEqual(sensor.latest_joints()[1][5], 6.)
            self.assertEqual(sensor.take()[0], T0+50*MS)
            with self.assertRaisesRegex(RuntimeError, "no_joint_bracket"):
                sensor.at(stamp)
            self.assertIsNone(sensor.take())
        self.assertFalse(sensor._thread.is_alive())
        self.executor.remove_node.assert_called_once_with(self.node)
        self.executor.shutdown.assert_called_once()
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            sensor.take()

    def test_consumer_rechecks_frame_and_joint_dates(self):
        with self.source as sensor:
            self.pair(20*MS)
            self.now.nanoseconds = T0+71*MS
            with self.assertRaisesRegex(RuntimeError, "stale_joints"):
                sensor.latest_joints()
            self.assertIsNone(sensor.take())
            self.pair(70*MS)
            self.now.nanoseconds = T0+60*MS
            self.assertIsNone(sensor.take())
            with self.assertRaisesRegex(RuntimeError, "stale_joints"):
                sensor.latest_joints()
            self.now.nanoseconds = T0+82*MS
            self.pair(80*MS)
            self.now.nanoseconds = T0+181*MS
            self.deliver(lambda raw: raw.joint(joint(180*MS)))
            self.assertIsNone(sensor.take())
            self.assertEqual(sensor.dropped, 3)

    def test_invalid_joint_message_blocks_even_a_previously_valid_frame(self):
        with self.source as sensor:
            self.pair(20*MS)
            self.callbacks.put(lambda raw: raw.joint(joint(25*MS)))
            sensor._thread.join(timeout=1.)
            for read in (sensor.take, sensor.latest_joints, lambda: sensor.at(T0+20*MS)):
                with self.assertRaisesRegex(RuntimeError, "bad_joint_stamp"):
                    read()

    def test_worker_starvation_and_pair_timeout(self):
        with self.source as sensor:
            self.pair(20*MS)
            entered, release = Event(), Event()
            self.callbacks.put(lambda raw: (entered.set(), release.wait(1.)))
            try:
                self.assertTrue(entered.wait(1.))
                self.wall_ns += 101*MS
                with self.assertRaisesRegex(RuntimeError, "receiver stalled"):
                    sensor.take()
            finally:
                release.set()
            self.deliver(lambda raw: setattr(raw, "deadline", 0.))
            with self.assertRaisesRegex(StreamPause, "last color"):
                sensor.take()
            self.assertIsNone(sensor.take())
            self.wall_ns += 4_001*MS
            sensor._thread.join(timeout=1.)
            with self.assertRaisesRegex(RuntimeError, "timestamp-matched"):
                sensor.take()

    def test_pause_before_first_frame_is_fatal(self):
        with self.source as sensor:
            self.deliver(lambda raw: raw.joint(joint(20*MS)))
            self.callbacks.put(lambda raw: setattr(raw, "deadline", 0.))
            sensor._thread.join(timeout=1.)
            with self.assertRaisesRegex(RuntimeError, "receiver failed: No fresh"):
                sensor.take()

    def test_recovered_pair_still_requires_disarm_notification(self):
        with self.source as sensor:
            self.pair(20*MS)
            self.deliver(lambda raw: setattr(raw, "deadline", 0.))
            self.now.nanoseconds = T0+31*MS
            self.pair(30*MS)
            with self.assertRaises(StreamPause):
                sensor.take()
            self.assertEqual(sensor.take()[0], T0+30*MS)
            self.assertIsNone(sensor.take())

    def test_bad_joint_is_fatal_even_during_recovery(self):
        with self.source as sensor:
            self.pair(20*MS)
            self.deliver(lambda raw: setattr(raw, "deadline", 0.))
            self.now.nanoseconds = T0+90*MS
            sensor._thread.join(timeout=1.)
            with self.assertRaisesRegex(RuntimeError, "receiver failed: stale_joints"):
                sensor.take()
