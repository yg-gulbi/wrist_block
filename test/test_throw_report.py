"""Replay step times in milliseconds, using only synthetic observations."""

from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
from throw_report import milestones


class TestMilestones(unittest.TestCase):
    def setUp(self):
        self.frames = [
            dict(t=20, s="waiting_ball"), dict(t=100, s="acquiring"),
            dict(t=200, s="held"), dict(t=400, s="held"),
            dict(t=433, s="observing"), dict(t=522, s="confirming"),
            dict(t=533, s="confirming"),
        ]
        self.preview = dict(t=544.444444, s="preview", timing=[455.2, 372.527, 83.2])
        self.plan = [[544.444, 0, 400], [999.644, -66, 429]]

    def test_first_observations_and_arrival_before_contact(self):
        frames = self.frames + [self.preview, dict(t=600, s="tracking")]
        self.assertEqual(milestones(frames, self.plan, 1000),
                         [20, 100, 200, 433, 522, 544.444444, 916.971444, 1000])

    def test_missing_person_or_hand_skips_later_steps(self):
        for state in ("waiting_person", "waiting_ball"):
            with self.subTest(state=state):
                self.assertEqual(milestones([dict(t=0, s=state)], [], 900),
                                 [0, None, None, None, None, None, None, 900])

    def test_loss_during_flight_does_not_imply_a_decision(self):
        frames = self.frames[:5] + [dict(t=456, s="track_lost"), dict(t=467, s="waiting_ball")]
        self.assertEqual(milestones(frames, [], 1000),
                         [20, 100, 200, 433, None, None, None, 1000])

    def test_first_rejection_is_a_decision_without_arrival(self):
        for state in ("late", "outside_tcp", "workspace_unset", "outside"):
            with self.subTest(state=state):
                frames = self.frames + [dict(t=544, s=state), dict(t=566, s="late")]
                self.assertEqual(milestones(frames, [], 1000),
                                 [20, 100, 200, 433, 522, 544, None, 1000])

    def test_preview_supersedes_rejection_and_arrival_must_be_in_clip(self):
        frames = self.frames + [dict(t=540, s="outside_tcp"), self.preview]
        self.assertEqual(milestones(frames, self.plan, 900)[5:], [544.444444, None, 900])
        self.assertEqual(milestones(frames, self.plan, 916.971444)[6], 916.971444)

    def test_preview_and_plan_must_appear_together(self):
        with self.assertRaisesRegex(ValueError, "Inconsistent plan and preview"):
            milestones(self.frames + [self.preview], [], 1000)
        with self.assertRaisesRegex(ValueError, "Inconsistent plan and preview"):
            milestones(self.frames + [dict(t=544, s="late")], self.plan, 1000)


if __name__ == "__main__":
    unittest.main()
