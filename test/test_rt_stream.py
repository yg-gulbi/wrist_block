"""The process that sends servol_rt messages for the contact move. No ROS or robot."""

import unittest

import numpy as np

from rt_path import HORIZON_S, Path
from rt_stream import SILENCE_S, Follower, serve

START = [381.5, 227.5, 549.9, 90., -90., 90.]
HOME = .001*np.array(START[:3])


class TestRtStream(unittest.TestCase):
    def serve(self, script, seconds=3.):
        """script: [(time, requests or None at the end of the parent)]."""
        t, sent, replies, logs, script = [0.], [], [], [], list(script)

        class Over(Exception):
            pass

        def read():
            if script and script[0][0] <= t[0]:
                found = script.pop(0)[1]
                return found and [dict(r, rest_by=t[0]+r["left"]) if r["do"] == "go" else r for r in found]
            return []

        def wait(s):
            t[0] += s
            if t[0] > seconds:
                raise Over
        try:
            serve(lambda p, u, w: sent.append((t[0], *p[:3], *u)), read, lambda text: replies.append((t[0], text)),
                  logs.extend, lambda: t[0], wait)
            ended = True
        except Over:
            ended = False
        return np.array(sent), replies, logs, ended

    @staticmethod
    def go(x=.08, left=.4):
        return dict(do="go", start=START, goal=(HOME+[-x, 0., 0.]).tolist(), left=left, v=.8, a=5.)

    def smooth(self, sent):
        gaps = np.diff(sent[:, 0])
        self.assertLess(gaps.max(), .007)
        self.assertLess(np.linalg.norm(np.diff(sent[:, 1:4], axis=0), axis=1).max(), 800*.0065)
        self.assertLess(np.linalg.norm(np.diff(sent[:, 4:], axis=0), axis=1).max(), 5000*.0065*1.1)

    def test_target_then_stop(self):
        alive = [(k, [dict(do="alive")]) for k in np.arange(.1, .6, .05)]
        sent, replies, logs, _ = self.serve([(.01, [self.go()]), *alive, (.6, [dict(do="stop")])])
        self.smooth(sent)
        np.testing.assert_allclose(sent[-1, 1:4], 1000*HOME-[80., 0., 0.], atol=1e-6)
        self.assertEqual([r[1] for r in replies], ["rest"])
        self.assertLess(replies[0][0], .75)
        self.assertEqual(len(logs), len(sent))

    def test_stop_during_the_move_brakes_smoothly(self):
        sent, replies, _, _ = self.serve([(.01, [self.go()]), (.13, [dict(do="stop")])])
        self.smooth(sent)
        np.testing.assert_allclose(sent[-1, 4:], 0., atol=1e-9)
        self.assertLess(replies[0][0], .5)

    def test_silence_brakes_and_blocks_new_targets_until_a_stop(self):
        sent, replies, _, _ = self.serve([(.01, [self.go(left=2.)]), (1., [self.go()]), (1.5, [dict(do="stop")]), (2., [self.go()])])
        self.assertFalse(np.any((sent[:, 0] > SILENCE_S+.5) & (sent[:, 0] < 2.)))
        self.assertTrue(np.any(sent[:, 0] > 2.))
        self.assertEqual([round(r[0], 1) for r in replies], [1.5])

    def test_end_of_the_parent_brakes_and_ends(self):
        sent, _, logs, ended = self.serve([(.01, [self.go()]), (.12, None)])
        self.assertTrue(ended)
        self.smooth(sent)
        np.testing.assert_allclose(sent[-1, 4:], 0., atol=1e-9)
        self.assertEqual(len(logs), len(sent))
        self.assertEqual(self.serve([(.1, None)])[0].size, 0)

    def test_stop_at_rest_sends_nothing(self):
        sent, replies, _, _ = self.serve([(.01, [dict(do="stop")])])
        self.assertEqual((sent.size, [r[1] for r in replies]), (0, ["rest"]))

    def test_random_targets_stay_smooth_and_rest_in_time(self):
        random = np.random.default_rng(2)
        for _ in range(60):
            f = Follower(np.zeros(3), .8, 5.)
            before, t, end = None, 0., random.uniform(.25, .5)
            while t < end+.1:
                if t < end and round(t/.005) % 3 == 0:
                    f.target(np.r_[random.normal(0, .06), 0., random.normal(0, .06)], end-t)
                _, u, w = f.step(.005)
                if before is not None:   # The first message starts HORIZON_S ahead, and the arm has that long.
                    self.assertLess(np.linalg.norm(u-before), 5.*.0051+.001)
                self.assertLess(np.linalg.norm(u), .81)
                before, t = u, t+.005
            np.testing.assert_allclose(before, 0., atol=1e-9)

    def test_late_target_only_brakes(self):
        state = np.zeros(3), np.array([.4, 0., 0.]), np.zeros(3)
        path = Path.within(state, np.array([.1, 0., 0.]), -.05, .8, 5.)
        np.testing.assert_allclose(path.end, Path(state, None, .8, 5.).end)
        self.assertGreater(HORIZON_S, 0.)


if __name__ == "__main__":
    unittest.main()
