"""Recorded color and depth can be read back. No ROS or camera."""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from rgbd_record import MAX_WAITING, Reader, Writer, encode


class TestRgbdRecord(unittest.TestCase):
    def test_pairs_come_back_with_exact_depth(self):
        random = np.random.default_rng(1)
        depth = random.integers(0, 65535, (48, 64), np.uint16)
        color = np.zeros((48, 64, 3), np.uint8)
        color[:, :, 0] = 200                       # Red in rgb8.
        padded = np.zeros((48, 140), np.uint8)
        padded[:, :128] = depth.view(np.uint8).reshape(48, 128)
        with TemporaryDirectory() as folder:
            writer = Writer(Path(folder))
            for stamp in (30, 10, 20):
                writer.add("color", stamp, 0, color.tobytes(), "rgb8", 48, 64, 192)
                if stamp != 20:
                    writer.add("depth", stamp, 0, padded.tobytes(), "16UC1", 48, 64, 140)
            writer.close()
            found = list(Reader(folder))
        self.assertEqual([f[0] for f in found], [10, 30])      # 20 has no depth.
        np.testing.assert_array_equal(found[0][2], depth)
        self.assertLess(np.abs(found[0][1].astype(int)-[0, 0, 200]).max(), 6)

    def test_too_many_waiting_images_are_dropped_and_counted(self):
        with TemporaryDirectory() as folder:
            writer = Writer(Path(folder))
            for stamp in range(MAX_WAITING+3):
                writer.add("depth", stamp, 0, bytes(8), "16UC1", 2, 2, 4)
            writer.close()
            self.assertEqual((writer.saved["depth"], writer.dropped["depth"]), (MAX_WAITING, 3))

    def test_unknown_encoding_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "encoding"):
            encode("depth", bytes(16), "32FC1", 2, 2, 8)


if __name__ == "__main__":
    unittest.main()
