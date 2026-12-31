"""The servol_rt response test against a simulated arm that interpolates each message. No ROS or robot."""

from time import perf_counter
import unittest
from unittest.mock import Mock, patch

import numpy as np

import rt_test as rt
from servol_test import RT_LEVELS as LEVELS, SIDES, SQUARES, choose
from test_contact_track import POS, Servo
from test_servol_test import TestServolTest


class RtServo(Servo):
    def __init__(self, delay):
        super().__init__(delay)
        self.path, self.sent, self.a = None, [], np.zeros(3)

    def stream(self, *args):
        raise AssertionError("No servol goals in the rt test")

    def limits(self, v, a):
        self.limit = v, a

    def send(self, posx, v, a, *, dry=False):
        if not dry:
            self.sent.append((self.now, posx.copy(), np.array(v), np.array(a)))
            self.queue.append((self.now+int(self.delay*1e9), posx[:3].copy(), np.array(v), np.array(a)))

    def advance(self, to):
        while self.now < to:
            self.now += 1_000_000
            while self.queue and self.queue[0][0] <= self.now:
                _, p, v, a = self.queue.pop(0)
                self.path = self.now, p, v, a
            x = POS[:3]+1000*self.q[:3]
            if self.path is not None:
                begin, p, v, a = self.path
                left = max(.001, rt.HORIZON_S-(self.now-begin)*1e-9)
                # First-order interpolation towards the requested state.
                want = p-v*left+a*left*left/2
                self.v = v-a*left+(want-x)/rt.HORIZON_S
                self.q[:3] += self.v*1e-6
            self.history.append((self.now, self.q.copy()))

    def stop(self):
        super().stop()
        self.path = None


class TestRt(unittest.TestCase):
    def create(self, delay):
        with patch("test_servol_test.Servo", RtServo), patch("test_servol_test.bench.Bench", rt.RtBench):
            TestServolTest.create(self, delay)

    def test_path_is_smooth_and_within_limits(self):
        for v, a, size in LEVELS:
            v, a = v/1000, a/1000
            first = rt.Path((np.zeros(3), np.zeros(3), np.zeros(3)), np.array([-size, 0., 0.]), v, a)
            state = first.at(first.duration/2)
            for path in (first, rt.Path(state, np.array([0., 0., size]), v, a), rt.Path(state, None, v, a)):
                t = np.linspace(0., path.duration, 2000)
                p, u, w = (np.array(x) for x in zip(*(path.at(x) for x in t)))
                self.assertLessEqual(np.linalg.norm(u, axis=1).max(), v*1.01)
                self.assertLessEqual(np.linalg.norm(w, axis=1).max(), a*1.01)
                np.testing.assert_allclose(np.gradient(p, t, axis=0)[5:-5], u[5:-5], atol=v*.01)
                np.testing.assert_allclose(u[-1], 0., atol=1e-9)
                np.testing.assert_allclose(path._at(path.duration)[1], 0., atol=1e-9)
                np.testing.assert_allclose(path._at(path.duration)[2], 0., atol=1e-7)
            np.testing.assert_allclose(rt.Path(state, None, v, a).at(0.)[1], state[1], atol=1e-12)

    def test_planning_fits_between_two_messages(self):
        """79 ms of planning stopped the first real run. The simulated clock cannot show this."""
        rest = np.zeros(3), np.zeros(3), np.zeros(3)
        times = []
        for v, a, size in LEVELS*5:
            begin = perf_counter()
            rt.Path(rest, np.array([-size, 0., 0.]), v/1000, a/1000)
            times.append(perf_counter()-begin)
        self.assertLess(np.median(times), rt.PERIOD_S)

    def test_levels_measure_the_delay_and_send_no_jump(self):
        for delay in (.01, .05):
            for n, (v, a, size) in enumerate(LEVELS, 1):
                with self.subTest(delay=delay, level=n):
                    self.create(delay)
                    r = self.bench.level(n, v, a, size)
                    self.assertAlmostEqual(np.median(r["path_ms"]), 1000*delay, delta=12.)
                    self.assertFalse(self.bench.moving)
                    self.assertLess(r["gap_max_ms"], 10.)
                    self.assertLess(1000*np.linalg.norm(self.bench.current()-self.bench.home), 1.)
                    p = np.array([x[1][:3] for x in self.robot.sent])
                    stamps = np.array([x[0] for x in self.robot.sent])*1e-9
                    near = np.diff(stamps) < .02
                    # Only the HORIZON_S lead at the start is larger than one period of travel.
                    self.assertLess(np.linalg.norm(np.diff(p, axis=0), axis=1)[near].max(),
                                    1.05*max(v*.011, .5*a*(rt.HORIZON_S+.01)**2))
                    self.assertLessEqual(np.ptp(np.array([x[1][3:] for x in self.robot.sent]), axis=0).max(), 1e-9)
                    self.assertEqual(self.bench.notes, {})

    def test_square_visits_every_corner_and_returns(self):
        for n, (v, a) in SQUARES.items():
            with self.subTest(square=n):
                self.create(.01)
                lines = self.bench.square(n, v, a)
                self.assertEqual(len(lines), len(rt.ROUTE)+1)
                self.assertFalse(any("never" in x for x in lines))
                self.assertTrue(all(float(x.split("|")[-1].split()[0]) < 1. for x in lines[1:-1]))
                self.assertEqual((self.bench.notes, self.bench.moving), ({}, False))
                self.assertLess(1000*np.linalg.norm(self.bench.current()-self.bench.home), 1.)
                sent = np.array([x[1][:3] for x in self.robot.sent])/1000-self.bench.home
                self.assertLess(np.abs(sent[:, 1]).max(), 1e-6)
                corner = np.array(list(rt.CORNERS[SIDES[n]].values()))
                self.assertEqual(np.ptp(corner, axis=0).round(9).tolist(), [SIDES[n]/1000]*2)
                np.testing.assert_allclose(sent[:, [0, 2]].min(0), corner.min(0), atol=.001)
                np.testing.assert_allclose(sent[:, [0, 2]].max(0), corner.max(0), atol=.001)

    def test_timing_check_never_reaches_the_robot(self):
        self.create(.01)
        self.bench.timing()
        self.assertEqual((self.robot.sent, self.bench.moving), ([], False))

    def test_late_message_does_not_slow_the_path(self):
        """32 ms gaps dropped the real arm from 607 to 212 mm/s, because the path advanced only 10 ms."""
        self.create(.01)
        pause, count = self.bench.pause, [0]

        def stall(seconds):
            count[0] += 1
            pause(.03 if count[0] in (300, 420) else .001)
        self.bench.pause = stall
        rows = []
        self.bench.commands = Mock(writerow=rows.append)
        out = self.bench.home+[-.1, 0., 0.]
        self.bench.run((5, 800., 3500., "rt"), [(.1, out)], 800., 3500., 0.)
        sent, clock = np.array([(r[2]*1e-9, r[3]) for r in rows]).T
        moving = clock[1:] > clock[:-1]
        self.assertGreater(np.diff(sent)[moving].max(), .025)
        late = np.diff(clock)[moving]-np.diff(sent)[moving]
        self.assertLess(np.abs(late[np.diff(sent)[moving] > .02]).max(), .001)
        self.assertGreater(len(self.text.getvalue().splitlines()), 20)

    def test_typed_numbers_choose_the_levels(self):
        with patch("builtins.input", side_effect=["5", "12", "x", "7", "2", ""]), patch("builtins.print"):
            self.assertEqual(list(choose(11)), [(5, *LEVELS[4]), (7, *SQUARES[7], None), (2, *LEVELS[1])])

    def test_gap_is_noted_and_missing_response_ends_the_test(self):
        self.create(.01)
        pause, count = self.bench.pause, [0]

        def stall(seconds):
            count[0] += 1
            pause(.06 if count[0] == 200 else .001)
        self.bench.pause = stall
        self.bench.level(1, *LEVELS[0])
        self.assertEqual(self.bench.notes, {"More than 40 ms between two commands": 1})
        self.assertFalse(self.bench.moving)
        self.create(.01)
        self.robot.send = lambda *args, **kwargs: None
        with self.assertRaisesRegex(RuntimeError, "did not follow"):
            self.bench.level(1, *LEVELS[0])


if __name__ == "__main__":
    unittest.main()
