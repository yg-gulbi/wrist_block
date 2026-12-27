"""S1/S2. Multi-person acquisition with synthetic frames and mock detectors."""

import unittest
from unittest.mock import Mock

import numpy as np

import test_rgb_track
from rgb_models import Models
from rgb_track import AppleTracker


def result(rows):
    prediction = Mock()
    prediction.boxes.data.cpu.return_value = np.asarray(rows)
    return prediction


class TestBatchModel(unittest.TestCase):
    def setUp(self):
        self.models = object.__new__(Models)  # never load weights
        self.models._wide, self.models._wide_id = Mock(), 47
        self.models._fruit, self.models._apple_id = Mock(), 3
        self.models._options = dict(device="cpu", save=False)
        self.images = [np.zeros((100, 150, 3), np.uint8)[:, :90], np.ones((65, 50, 3), np.uint8)]

    def test_order_contiguous_images_class_and_rounding_for_both_models(self):
        for zoom, model, cls in ((False, self.models._wide, 47), (True, self.models._fruit, 3)):
            with self.subTest(zoom=zoom):
                model.predict.return_value = [result([[1, 2, 20, 25, .9, 0], [5, 5, 4, 8, .99, cls]]),
                                              result([[7.2, 2.8, 17.5, 20.1, .75, cls]])]
                boxes = self.models.apples_batch(self.images, zoom=zoom)
                self.assertEqual(boxes, [[], [(7, 2, 18, 21, .75)]])
                model.predict.assert_called_once()
                args = model.predict.call_args.kwargs.copy()
                images = args.pop("source")
                self.assertIsInstance(images, list)
                for actual, expected in zip(images, self.images, strict=True):
                    self.assertTrue(actual.flags.c_contiguous)
                    np.testing.assert_array_equal(actual, expected)
                self.assertEqual(args, dict(device="cpu", save=False, classes=[cls], imgsz=416, conf=.20))

    def test_rejects_bad_crops_and_missing_predictions(self):
        self.assertEqual(self.models.apples_batch([]), [])
        image = self.images[0]
        for bad in (image[:0], image[:, :, 0], image.astype(float), image.tolist()):
            with self.assertRaises(ValueError):
                self.models.apples_batch([image, bad])
        self.models._wide.predict.assert_not_called()
        self.models._wide.predict.return_value = [result([])]
        with self.assertRaises(RuntimeError):
            self.models.apples_batch(self.images)


class People(test_rgb_track.Detectors):
    def __init__(self):
        super().__init__()
        self.hands = (110, 320, 520)
        self.people = [(x-60, 100, x+60, 340, .97) for x in self.hands]
        self.wrists = [(x, 190, .95, 9, i) for i, x in enumerate(self.hands)]
        self.calls = []
        self.zoom_only = False

    def _find(self, crop, zoom):
        boxes = super().apples(crop)
        return [] if self.zoom_only and not zoom else boxes * 2  # duplicate detections

    def apples(self, crop):
        self.calls.append(("wide", 1))
        return self._find(crop, False)

    def zoom_apples(self, crop):
        self.calls.append(("zoom", 1))
        return self._find(crop, True)

    def apples_batch(self, crops, *, zoom):
        self.calls.append(("zoom" if zoom else "wide", len(crops)))
        return [self._find(crop, zoom) for crop in crops]


class TestBatchAcquisition(unittest.TestCase):
    def setUp(self):
        self.models = People()
        self.geometry = dict(T_base_color=np.array([[1., 0., 0., .30], [0., 0., 1., .10],
                                                     [0., -1., 0., .35], [0., 0., 0., 1.]]),
                             object=dict(radius_m=.04), face=np.array([.30, .10, .35]),
                             normal=np.array([0., 1., 0.]),
                             observation=dict(near_m=.3, far_m=1.4, half_width_m=.9,
                                              min_height_m=0., max_height_m=.60))
        self.tracker = AppleTracker(self.models, self.geometry, batch_search=True)
        self.image = np.zeros((480, 640, 3), np.uint8)
        self.depth = np.full((480, 640), 960, np.uint16)

    def frame(self, *xs, t=0., tracker=None):
        for x in xs:
            self.image[174:206, x-16:x+16] = test_rgb_track.RED
        return (tracker or self.tracker).update(t, self.image, self.depth, test_rgb_track.K)

    def test_batch_matches_serial_coordinates_duplicates_and_wrist_gates(self):
        # Two red distractors inside their crops but outside the wrist gates.
        legacy = AppleTracker(self.models, self.geometry)
        before = self.frame(162, 320, 572, tracker=legacy)
        self.assertEqual(self.models.calls, [("wide", 1)]*3)
        self.models.calls.clear()
        after = self.frame()
        self.assertEqual(self.models.calls, [("wide", 3)])
        self.assertEqual((before.pop("search_batches"), after.pop("search_batches")), (3, 1))
        self.assertEqual(before, after)
        self.assertEqual(after["apple"][:4], (304, 174, 336, 206))
        self.assertTrue(after["in_view"])
        self.assertEqual(after["state"], "acquiring")

    def test_zoom_and_ambiguity_are_per_person(self):
        self.models.zoom_only = True
        both = self.frame(110, 520)
        self.assertEqual(self.models.calls, [("wide", 2), ("zoom", 2)])
        self.assertEqual((both["state"], both["search_batches"]), ("ambiguous", 2))
        self.assertIsNone(both["apple"])
        self.image.fill(0)
        self.depth.fill(0)
        one = self.frame(520, t=.033)
        self.assertEqual(one["apple"][:4], (504, 174, 536, 206))
        self.assertEqual(one["detector"], "best.pt")
        self.assertIsNone(one["xyz"])

    def test_same_apple_near_two_owners_is_ambiguous(self):
        self.models.wrists[1] = (120, 190, .9, 10, 1)
        self.assertEqual(self.frame(110)["state"], "ambiguous")

    def test_one_wide_hit_still_checks_other_person_for_zoom_hit(self):
        self.models.apples_batch = Mock(return_value=[[], [(54, 54, 86, 86, .91)]])
        row = self.frame(110, 520)
        self.models.apples_batch.assert_called_once()
        self.assertEqual(self.models.calls, [("zoom", 1)])
        self.assertEqual((row["state"], row["detector"], row["zoom_count"]), ("ambiguous", "YOLO26s", 1))
        self.assertEqual(row["search_batches"], 2)
        self.assertIsNone(row["track_id"])

    def test_serial_detector_without_batch_support(self):
        self.models.apples_batch = None
        row = self.frame(520)
        self.assertEqual((row["state"], row["search_batches"]), ("acquiring", 3))
        self.assertEqual(row["apple"][:4], (504, 174, 536, 206))

    def test_click_skips_detection_and_missed_class_can_use_seeded_tracker(self):
        self.tracker.select(320, 190)
        clicked = self.frame(320)
        self.assertEqual((clicked["source"], clicked["search_batches"]), ("click", 0))
        self.assertFalse(self.models.calls)
        self.tracker.reset()
        self.tracker.target = Mock()
        first = self.frame(t=.1)
        self.models.miss = True
        self.tracker.target.locate.return_value = first["apple"]
        for i in range(1, 6):
            row = self.frame(t=.1+i*.033)
        self.assertEqual((row["state"], row["source"], row["track_id"]), ("held", "NanoTrack", 2))
        following = self.frame(t=.3)
        self.assertEqual((following["track_id"], following["search_batches"]), (2, 0))

    def test_red_threshold_keeps_smallest_possible_box_and_preserves_legacy(self):
        self.image[184, 320:327] = test_rgb_track.RED
        self.assertEqual(self.frame()["search_batches"], 0)
        self.assertFalse(self.models.calls)
        self.models.apples = Mock(return_value=[(70, 64, 77, 71, .9)])
        self.image[185, 320] = test_rgb_track.RED
        hit = self.frame(t=.033)
        self.assertEqual(hit["apple"][:4], (320, 184, 327, 191))
        self.assertEqual(hit["search_batches"], 1)
        self.image.fill(0)
        manual = self.frame(tracker=AppleTracker(self.models, self.geometry))
        self.assertEqual((manual["state"], manual["search_batches"]), ("waiting_ball", 3))
