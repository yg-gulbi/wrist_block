"""B1. Keep the foreground in control of window events during a slow render."""

import sys
from pathlib import Path
from threading import Event, get_ident
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from tcp_display import LatestOverlay


class Display(unittest.TestCase):
    def test_stop_invalidates_in_flight_image_and_no_backlog(self):
        entered, resume = Event(), Event()
        calls = []

        def draw(frame, *_):
            calls.append((frame, get_ident()))
            entered.set()
            resume.wait(1.)
            return frame

        d = LatestOverlay(draw)
        self.addCleanup(d.close)
        d.submit("armed", {}, 1, 1)
        self.assertTrue(entered.wait(1))
        self.assertIsNone(d.poll())
        d.submit("another", {}, 1, 1)
        self.assertEqual(d.skipped, 1)
        d.invalidate()
        resume.set()
        d._pending.result(timeout=1.)
        self.assertIsNone(d.poll())
        self.assertEqual(len(calls), 1)
        self.assertNotEqual(calls[0][1], get_ident())
        d.submit("stopped", {}, 1, 1)
        d._pending.result(timeout=1.)
        self.assertEqual(d.poll(), "stopped")

    def test_failure_is_not_silent(self):
        def failure(*_):
            raise RuntimeError("render failed")
        overlay = LatestOverlay(failure)
        overlay.submit(1, {}, 1, 1)
        with self.assertRaisesRegex(RuntimeError, "render failed"):
            overlay.close()
