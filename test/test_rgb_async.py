"""AS-01..03. Hand evidence that arrives late, with synthetic frames. No models, camera or ROS."""

from threading import Event
from time import monotonic, sleep
import unittest
from unittest.mock import Mock

import cv2
import numpy as np

import test_rgb_track
from rgb_async import AsyncAppleTracker, HAND_TTL_S, Worker
from rgb_track import AppleTracker, center, red_mask


PERSON, WRIST = test_rgb_track.PERSON, test_rgb_track.WRIST
SAME = "state apple xyz track_id at_hand in_view source trail predicted".split()


class Exemplar:
    """Red patch nearest to the prediction. Stands in for NanoTrack."""

    def start(self, bgr, box):
        pass

    def locate(self, bgr, predicted, previous):
        found = cv2.connectedComponentsWithStats(red_mask(bgr))[2][1:]
        boxes = [(x, y, x+w, y+h, .97) for x, y, w, h, area in found.tolist() if area > 40]
        near = [b for b in boxes if np.linalg.norm(center(b)-predicted) < 130]
        return min(near, key=lambda b: np.linalg.norm(center(b)-predicted), default=None)


class Late:
    """Deterministic worker. Hand each result over a fixed number of frames later."""

    def __init__(self, work, delay=0):
        self.work, self.delay = work, delay
        self.frame, self.waiting = 0, []

    def offer(self, *job):
        self.waiting.append((self.frame+self.delay, self.work(*job)))

    def poll(self):
        done = [result for due, result in self.waiting if due <= self.frame]
        self.waiting = [item for item in self.waiting if item[0] > self.frame]
        self.frame += 1
        return done

    def close(self):
        pass


class Scene(unittest.TestCase):
    def setUp(self):
        self.models = test_rgb_track.Detectors()
        self.models.target = Exemplar()
        self.models.apples_batch = lambda crops, zoom: [self.models.apples(crop) for crop in crops]
        self.geometry = dict(T_base_color=np.array([[1., 0., 0., .30], [0., 0., 1., .10],
                                                    [0., -1., 0., .35], [0., 0., 0., 1.]]),
                             object=dict(radius_m=.04), face=np.array([.30, .10, .35]),
                             normal=np.array([0., 1., 0.]),
                             observation=dict(near_m=.30, far_m=1.4, half_width_m=.50,
                                              min_height_m=0., max_height_m=.60))
        self.stamp = 0.

    def create(self, delay=0):
        return AsyncAppleTracker(self.models, self.geometry, worker=lambda work: Late(work, delay))

    def image(self, xs=(220,), *, depth_mm=960, wrist_mm=0):
        bgr = np.zeros((480, 640, 3), np.uint8)
        depth = np.zeros(bgr.shape[:2], np.uint16)
        if wrist_mm:
            x, y = map(round, self.models.wrists[0][:2])
            depth[y-6:y+7, x-6:x+7] = wrist_mm
        for x in xs:
            patch = np.s_[174:206, x-16:x+16]
            bgr[patch], depth[patch] = test_rgb_track.RED, depth_mm
        return bgr, depth

    def step(self, tracker, *args, dt=.033, **kwargs):
        self.stamp += dt
        return tracker.update(self.stamp, *self.image(*args, **kwargs), test_rgb_track.K)

    def hold(self, tracker, frames=9):
        rows = [self.step(tracker) for _ in range(frames)]
        self.assertEqual(rows[-1]["state"], "held")
        self.assertTrue(rows[-1]["at_hand"])
        return rows


class TestSameExposure(Scene):
    """Without a delay the decisions equal those of the synchronous tracker."""

    def both(self, frames):
        trackers = AppleTracker(self.models, self.geometry, batch_search=True), self.create()
        rows = []
        for frame in frames:
            args = dict(frame)
            self.models.wrists = args.pop("wrists", [WRIST])
            self.models.people = args.pop("people", [PERSON])
            self.stamp += args.pop("dt", .033)
            image = self.image(**args)
            old, new = (t.update(self.stamp, *image, test_rgb_track.K) for t in trackers)
            # Between two checks the new tracker keeps showing the last people it saw.
            for key in SAME + ["people", "wrists"]*old["pose_checked"]:
                self.assertEqual(old[key], new[key], (len(rows), key))
            rows.append(new)
        return [row["state"] for row in rows]

    def test_sideways_throw_gap_loss_and_new_identity(self):
        still = [{}]*7
        throw = [dict(xs=(x,)) for x in (272, 306, 340)]
        states = self.both([*still, *throw, dict(xs=()), dict(xs=(408,)), *[dict(xs=())]*5, *still])
        self.assertEqual(states[:12], ["acquiring"]*5+["held"]*3+["separated"]*2+["coasting", "separated"])
        self.assertIn("track_lost", states[12:17])
        self.assertEqual(states[-1], "held")

    def test_throw_towards_the_lens_and_motion_with_the_hand(self):
        towards = [dict(xs=(250,), depth_mm=z, wrist_mm=1150) for z in (840, 720)]
        self.assertEqual(self.both([{}]*6 + towards)[-1], "separated")
        together = [dict(xs=(250,), depth_mm=z, wrist_mm=z+100) for z in (840, 720, 650)]
        self.assertEqual(self.both([{}]*6 + together)[-3:], ["held"]*3)

    def test_wrist_missing_replaced_or_withdrawn_is_not_a_release(self):
        for wrists, state in (([], "tracking"), ([(380, 190, .9, 10, 0)], "tracking"),
                              ([(150, 190, .95, 9, 0)], "held")):
            with self.subTest(wrists=wrists):
                self.assertEqual(self.both([{}]*6 + [dict(wrists=wrists)]*4)[-4:], [state]*4)

    def test_apparent_separation_returns_to_held_at_the_periodic_check(self):
        moved = [(380, 190, .95, 9, 0)]
        frames = [{}]*6 + [dict(xs=(x,)) for x in (272, 306)]
        frames += [dict(xs=(x,), wrists=moved) for x in (340, 360, 375, 380, 380, 380, 380, 380)]
        states = self.both(frames)
        self.assertEqual(states[7], "separated")
        self.assertEqual(states[-1], "held")

    def test_two_apples_and_reordered_people(self):
        other = (425, 100, 530, 330, .9)
        pair = dict(people=[PERSON, other], wrists=[WRIST, (445, 190, .9, 10, 1)])
        swapped = dict(people=[other, PERSON], wrists=[(445, 190, .9, 10, 0), (*WRIST[:4], 1)])
        states = self.both([dict(pair, xs=(220, 445))] + [pair]*6 + [swapped]*2
                           + [dict(swapped, xs=(x,)) for x in (272, 306)])
        self.assertEqual((states[0], states[6], states[-1]), ("ambiguous", "held", "separated"))


class TestLateEvidence(Scene):
    def test_one_exposure_is_never_counted_twice_towards_a_new_target(self):
        for delay in (0, 1, 2, 4):
            with self.subTest(delay=delay):
                self.stamp = 0.
                tracker = self.create(delay)
                rows = [self.step(tracker) for _ in range(12)]
                states = [row["state"] for row in rows]
                # Six different exposures, the first one with a detection that arrives late.
                self.assertEqual(states.index("held"), 5 if delay == 0 else delay+4)
                self.assertTrue(rows[-1]["at_hand"])
                self.assertEqual(rows[-1]["track_id"], 1)

    def test_moving_hand_is_compared_at_its_own_exposure(self):
        tracker = self.create(delay=2)
        self.hold(tracker)
        for i in range(1, 9):
            # 28 px per frame. Two frames later the wrist appears 56 px away, outside its 48 px gate.
            x = 220+28*i
            self.models.wrists = [(x, 190, .95, 9, 0)]
            self.models.people = [(PERSON[0]+28*i, PERSON[1], PERSON[2]+28*i, PERSON[3], .98)]
            row = self.step(tracker, (x,))
            self.assertEqual(row["state"], "held")
            self.assertEqual(tracker.separated, 0)
        self.assertAlmostEqual(row["hand_age_ms"], 66., places=3)
        self.assertTrue(row["hand_pending"])

    def test_release_needs_two_exposures_with_evidence(self):
        tracker = self.create(delay=2)
        self.hold(tracker)
        rows = [self.step(tracker, (220+40*i,)) for i in range(1, 7)]
        # 40 px is still at the hand. The exposures at 80 and 120 px arrive two frames later.
        self.assertEqual([r["state"] for r in rows], ["held"]*4+["separated"]*2)
        self.assertEqual([r["at_hand"] for r in rows], [True]+[False]*5)
        self.assertEqual([r["hand_pending"] for r in rows], [False]+[True]*3+[False]*2)
        self.assertEqual({r["track_id"] for r in rows}, {1})
        self.assertFalse(any(r["pose_checked"] for r in rows[1:]))

    def test_expired_evidence_is_pending_and_never_a_release(self):
        tracker = self.create(delay=0)
        self.hold(tracker)
        tracker.worker.delay = 10_000
        for _ in range(12):
            row = self.step(tracker)
            fresh = row["hand_age_ms"] <= HAND_TTL_S*1000
            self.assertEqual((row["state"], row["at_hand"], row["pose_checked"], row["hand_pending"]),
                             ("held", fresh, fresh, not fresh))
        self.assertFalse(fresh)
        self.assertEqual((row["people"], row["wrists"]), ([], []))

    def test_lost_target_before_confirmation_starts_again(self):
        tracker = self.create(delay=1)
        for _ in range(3):
            row = self.step(tracker)
        self.assertEqual(row["state"], "acquiring")
        self.assertEqual(self.step(tracker, ())["state"], "waiting_ball")
        self.assertIsNone(tracker.box)
        rows = [self.step(tracker) for _ in range(8)]
        self.assertEqual(rows[-1]["state"], "held")
        self.assertNotIn("held", [r["state"] for r in rows[:5]])

    def test_waiting_state_survives_a_successful_search(self):
        tracker = self.create(delay=1)
        self.step(tracker)
        self.assertEqual(self.step(tracker)["state"], "acquiring")
        tracker.worker.delay = 10_000
        self.assertEqual([self.step(tracker, ())["state"] for _ in range(2)], ["waiting_ball"]*2)

    def test_fruit_search_stops_once_a_target_is_locked(self):
        tracker = self.create(delay=1)
        rows = self.hold(tracker)
        self.assertGreater(sum(r["search_batches"] for r in rows), 0)
        calls = len(self.models.crops)
        for _ in range(5):
            self.assertEqual(self.step(tracker)["search_batches"], 0)
        self.assertEqual(len(self.models.crops), calls)

    def test_click_is_evaluated_on_an_exposure_with_a_wrist(self):
        self.models.miss = True
        tracker = self.create(delay=2)
        for _ in range(3):
            self.step(tracker)
        tracker.select(221, 191)
        row = self.step(tracker, (224,))
        self.assertEqual((row["state"], row["selection"], row["source"]), ("held", "captured", "NanoTrack"))
        self.assertTrue(row["at_hand"])
        self.assertEqual(row["apple"][:4], (208, 174, 240, 206))
        tracker.select(410, 190)
        self.assertEqual(self.step(tracker, (410,))["selection"], "no_wrist")
        self.assertFalse(tracker.locked)

    def test_reset_forgets_earlier_evidence(self):
        tracker = self.create()
        self.hold(tracker)
        tracker.reset()
        self.assertEqual((len(tracker.past), tracker.hand, tracker.offered), (0, None, None))
        self.assertEqual(self.step(tracker)["state"], "acquiring")

    def test_requires_the_visual_target(self):
        del self.models.target
        worker = Mock()
        with self.assertRaisesRegex(ValueError, "visual target"):
            AsyncAppleTracker(self.models, self.geometry, worker=worker)
        worker.assert_not_called()


class TestWorker(Scene):
    def wait(self, test):
        end = monotonic()+2.
        while not test():
            self.assertLess(monotonic(), end)
            sleep(.001)

    def test_newer_job_replaces_a_waiting_one(self):
        started, release = Event(), Event()

        def work(n):
            started.set()
            self.assertTrue(release.wait(2.))
            return n

        worker = Worker(work)
        self.addCleanup(worker.close)
        worker.offer(1)
        self.assertTrue(started.wait(2.))
        self.assertEqual(worker.poll(), [])  # never blocks the camera loop
        worker.offer(2)
        worker.offer(3)
        release.set()
        done = []
        self.wait(lambda: done.extend(worker.poll()) or len(done) == 2)
        self.assertEqual(done, [1, 3])
        self.assertEqual(worker.poll(), [])
        worker.close()
        self.assertFalse(worker._thread.is_alive())

    def test_model_failure_reaches_the_camera_loop(self):
        started = Event()

        def fail(bgr):
            self.assertTrue(started.wait(2.))
            raise RuntimeError("no GPU memory")

        self.models.pose = fail
        tracker = AsyncAppleTracker(self.models, self.geometry)
        self.addCleanup(tracker.close)
        self.assertEqual(self.step(tracker, dt=.01)["state"], "waiting_person")
        started.set()
        self.wait(lambda: tracker.worker._failure is not None)
        with self.assertRaisesRegex(RuntimeError, "Pose worker failed: no GPU memory"):
            self.step(tracker, dt=.01)

    def test_real_thread_acquires_and_releases(self):
        tracker = AsyncAppleTracker(self.models, self.geometry)
        self.addCleanup(tracker.close)
        rows = []
        for x in [220]*9 + [220+40*i for i in range(1, 8)]:
            rows.append(self.step(tracker, (x,)))
            # Finish this exposure before the next one arrives.
            self.wait(lambda: tracker.worker._done or tracker.detached)
        self.assertEqual([r["state"] for r in rows][8:], ["held"]*4+["separated"]*4)
        self.assertTrue(tracker.pose_ms and min(tracker.pose_ms) > 0)


if __name__ == "__main__":
    unittest.main()
