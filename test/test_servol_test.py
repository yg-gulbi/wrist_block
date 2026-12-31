"""The response test against a simulated servo with a known delay. No ROS or robot."""

import csv
import io
from pathlib import Path
import unittest
from unittest.mock import Mock, patch

import numpy as np

from test_contact_track import Servo
from check_workspace import Table
from follow_demo import geometry
import servol_test as bench


class TestServolTest(unittest.TestCase):
    def create(self, delay):
        self.robot = Servo(delay)
        self.robot.now = self.now = 1_798_354_919_000_000_000
        self.given = 0

        def joints():
            new = [x for x in self.robot.history[self.given:] if x[0] % 10_000_000 == 0]   # 100 Hz states.
            self.given = len(self.robot.history)
            return new

        def pause(seconds):
            self.now += int(seconds*1e9)
            self.robot.advance(self.now)

        stop = self.robot.stop

        def slow_stop():
            pause(.05)
            stop()
        self.robot.stop = slow_stop
        self.text = io.StringIO()
        self.bench = bench.Bench(self.robot, self.robot, Table(**geometry()["tcp_workspace"]), joints,
                                 lambda: self.now, csv.writer(self.text), pause=pause)

    def test_known_delay_is_recovered_at_every_level(self):
        for delay in (.03, .12):
            for n, (v, a, size) in enumerate(bench.LEVELS, 1):
                with self.subTest(delay=delay, level=n):
                    self.create(delay)
                    result = self.bench.level(n, v, a, size)
                    for row in result["repeat"]:
                        self.assertAlmostEqual(row["half_ms"], 1000*delay, delta=8.)
                        self.assertAlmostEqual(row["arrive_ms"], 1000*delay, delta=12.)
                        self.assertLess(row["error_mm"], .5)
                    self.assertAlmostEqual(result["redirect_ms"], 1000*delay, delta=10.)
                    self.assertAlmostEqual(result["stop_ms"], 50., delta=15.)
                    self.assertFalse(self.bench.moving)
                    self.assertLess(1000*np.linalg.norm(self.robot.q[:3]), 1.)
                    with patch("builtins.print"):
                        self.assertAlmostEqual(bench.report(v, a, size, result), 1000*delay, delta=15.)
                    # Only towards the base and up.
                    goals = np.array([g[1][:3] for g in self.robot.goals])/1000-self.bench.home
                    self.assertLessEqual(goals[:, 0].max(), 1e-9)
                    self.assertGreaterEqual(goals[:, 2].min(), -1e-9)
                    self.assertLessEqual(np.abs(goals).max(), size+1e-9)

    def test_no_goal_is_sent_after_the_stop_request(self):
        self.create(.03)
        out = self.bench.home+[-.02, 0., 0.]
        counts, stop = [], self.robot.stop

        def counted():
            counts.append(len(self.robot.goals))
            stop()
        self.robot.stop = counted
        self.bench.run((2, 100., 1000., "stop"), [(.05, out)], 100., 1000., 1., repeat=True, stop_at=.2)
        self.assertGreater(counts[0], 5)
        self.assertEqual((counts, self.bench.moving), ([len(self.robot.goals)], False))

    def test_no_motion_before_a_level_starts(self):
        self.create(.03)
        self.assertEqual((self.robot.goals, self.bench.moving), ([], False))

    def test_arm_that_does_not_follow_or_runs_away_ends_the_test(self):
        self.create(.03)
        self.robot.stream = lambda *args: None
        with self.assertRaisesRegex(RuntimeError, "did not follow"):
            self.bench.level(1, *bench.LEVELS[0])
        self.create(.03)
        self.robot.stream = lambda pos, v, a: Servo.stream(self.robot, pos, 900., 9000.)
        with self.assertRaisesRegex(RuntimeError, "faster"):
            self.bench.level(2, *bench.LEVELS[1])
        self.assertTrue(self.bench.moving)   # The caller still owes a stop.
        self.create(.03)
        self.robot.stream = lambda pos, v, a: Servo.stream(self.robot, pos+[0., 30., 0., 0., 0., 0.], v, a)
        with self.assertRaisesRegex(RuntimeError, "region"):
            self.bench.level(2, *bench.LEVELS[1])

    def test_start_turn_needs_home_and_a_confirmation(self):
        target, say = np.array([-18.3, 4.2, 84.9, 90.3, 108.3, .9]), Mock()
        for q, answer, turns in ((target, "y", 0), (bench.HOME, "n", 0), (bench.HOME, "", 0), (bench.HOME, "y", 1)):
            with self.subTest(answer=answer, turns=turns), patch.object(bench, "Controller") as robot, \
                    patch.object(bench, "turn_from_home") as turn, patch("builtins.input", return_value=answer):
                robot.return_value.stationary.return_value = q
                self.assertEqual(bench.go_start(None, None, None, target, Path("out"), say), 0)
                self.assertEqual(turn.call_count, turns)
        with patch.object(bench, "Controller") as robot, patch.object(bench, "turn_from_home") as turn:
            robot.return_value.stationary.return_value = bench.HOME+5.
            with self.assertRaisesRegex(RuntimeError, "check-home"):
                bench.go_start(None, None, None, target, Path("out"), say)
            turn.assert_not_called()

    def test_missing_joint_states_end_the_test(self):
        self.create(.03)
        self.bench.joints = lambda: []
        with self.assertRaisesRegex(RuntimeError, "stopped"):
            self.bench.level(1, *bench.LEVELS[0])

    def test_samples_waiting_behind_empty_spins_are_all_received(self):
        """The states that arrive during the operator's confirmation. rclpy returns every second spin empty."""
        waiting, queue, spins = list(range(450)), [], [0]

        def spin():
            spins[0] += 1
            if spins[0] % 2 == 0 and waiting:
                queue.append(waiting.pop(0))
        bench.drain(spin, queue)
        self.assertEqual((waiting, queue), ([], list(range(450))))
        spins[0] = 0
        bench.drain(spin, queue)   # Nothing waiting: ends at once.
        self.assertEqual((spins[0], len(queue)), (bench.EMPTY_SPINS, 450))

    def test_unreachable_goals_are_rejected_before_motion(self):
        with patch.object(Servo, "ik", lambda self, pos, branch: np.full(6, 1.)):
            with self.assertRaisesRegex(RuntimeError, "outside"):
                self.create(.03)


if __name__ == "__main__":
    unittest.main()
