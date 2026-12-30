"""Follow the apple at camera rate while pose and fruit detection run on one other thread.

A detection describes its own exposure and arrives a few frames later. Compare each
wrist only with the apple measured at that same exposure. The hand relation of newer
frames stays pending until their evidence arrives. No ROS or motion outputs.
"""

from collections import deque, namedtuple
from threading import Condition, Lock, Thread
from time import perf_counter

import numpy as np

from rgb_track import AppleTracker, center, diameter, wrist_groups, wrist_range


HAND_TTL_S = .200  # Same interval as the wrist recheck after separation.
HISTORY_S = .500

Frame = namedtuple("Frame", "stamp bgr depth k")
Seen = namedtuple("Seen", "frame people wrists groups candidates counts ms")
Past = namedtuple("Past", "stamp pos z size source")
Hand = namedtuple("Hand", "stamp wrist reach range near")


class Worker:
    """Run one job at a time. A newer waiting job replaces an older one."""

    def __init__(self, work):
        self._work = work
        self._wake = Condition()
        self._job = self._failure = None
        self._done = []
        self._closed = False
        self._thread = Thread(target=self._run, name="apple-pose", daemon=True)
        self._thread.start()

    def _run(self):
        while True:
            with self._wake:
                self._wake.wait_for(lambda: self._closed or self._job is not None)
                if self._closed:
                    return
                job, self._job = self._job, None
            try:
                done = self._work(*job)
            except BaseException as exc:
                with self._wake:
                    self._failure = exc
                return
            with self._wake:
                self._done.append(done)

    def offer(self, *job):
        with self._wake:
            self._job = job
            self._wake.notify()

    def poll(self):
        """Finished results in exposure order. A model failure ends the session."""
        with self._wake:
            if self._failure is not None:
                raise RuntimeError(f"Pose worker failed: {self._failure}") from self._failure
            done, self._done = self._done, []
            return done

    def close(self):
        with self._wake:
            self._closed = True
            self._wake.notify()
        self._thread.join()


def approaching(before, now, distance):
    """AppleTracker.approaching() for two stored exposures and a measured wrist range."""
    return (before is not None and distance is not None and before.z is not None and now.z is not None
            and before.z-now.z >= .35*(now.stamp-before.stamp) and distance-now.z > .20)


class AsyncAppleTracker(AppleTracker):
    """Same association rules as AppleTracker, applied to detections that arrive late."""

    def __init__(self, models, geometry, *, search=None, worker=Worker):
        super().__init__(models, geometry, search=search, batch_search=True)
        if self.target is None:
            raise ValueError("Asynchronous detection requires the visual target tracker")
        # The worker shares no tracking state. Its own finder never locks a target.
        self.finder = AppleTracker(models, geometry)
        self.detectors = Lock()
        self.scene = None
        self.pose_ms = []
        self.worker = worker(self._examine)

    def close(self):
        self.worker.close()

    def reset(self):
        super().reset()
        self.past = deque()
        self.hand = self.offered = None

    def _examine(self, frame, search):
        """Worker thread. Look for people and, without a target yet, for fruit at their hands."""
        start = perf_counter()
        people, wrists = self.models.pose(frame.bgr)
        groups = list(wrist_groups(people, wrists))
        counts = dict(detector="", zoom_count=0, raw_apple_count=0, red_apple_count=0, search_batches=0)
        candidates = None
        if search:
            with self.detectors:
                candidates = self.finder._detect_regions(
                    frame.bgr, self.finder.searches(groups, frame.bgr.shape), counts,
                    batch=getattr(self.models, "apples_batch", None))
        return Seen(frame, people, wrists, groups, candidates, counts, (perf_counter()-start)*1000)

    def detect(self, *args):
        # A search submitted before the lock may still be using the fruit models.
        with self.detectors:
            return super().detect(*args)

    def _acquire(self, seen, stamp, bgr, k, result):
        """Choose from the newest search, then count later exposures with the exemplar."""
        for s in seen:
            at = s.frame.stamp
            if stamp-at > HAND_TTL_S or (s.candidates is None and self.click is None):
                continue
            result.update(s.counts)
            if self.box is not None and at <= self.stamp:
                self.hits -= 1  # Already counted by the exemplar. Never count one exposure twice.
            match = self.acquire(at, *s.frame[1:], s.groups, result,
                                 candidates=s.candidates or [[] for _ in s.groups])
            self.scene["rois"] = result["rois"]
            if match is None:
                self.scene["state"] = result["state"]
                continue
            box, _, wrist, reach = match
            self.hand = Hand(at, wrist, reach, wrist_range(wrist, s.frame.depth), True)
            if at == stamp:
                return match
            if self.box is None or at > self.stamp:
                self.stamp = self.last_seen = at
                self.box = box
        if self.locked:
            return self.follow(stamp, bgr, [], result, k)
        if self.box is None:
            result["state"] = self.scene["state"]
            return None
        hand = self.hand
        box = self.locate(bgr, center(self.box), max(6., .375*diameter(self.box)))
        # The first later exposure follows after one inference, the rest at camera rate.
        if (box is None or stamp-hand.stamp > HAND_TTL_S
                or stamp-self.stamp > (HAND_TTL_S if self.hits == 1 else .080)
                or np.linalg.norm(center(box)-hand.wrist[:2]) > hand.reach
                or np.linalg.norm(center(box)-self.first[1]) > max(5., .375*diameter(box))):
            self.reset()
            result["state"] = "waiting_ball"
            return None
        self.hits += 1
        self.confirm(stamp)
        return box, "NanoTrack", hand.wrist, hand.reach

    def _judge(self, seen):
        """Update the hand relation from a wrist and an apple of the same exposure."""
        wrist, reach = self.same_hand(seen.groups)
        i = next((i for i, p in enumerate(self.past) if p.stamp == seen.frame.stamp), None)
        if i is None:
            return
        then = self.past[i]
        distance = None if wrist is None else wrist_range(wrist, seen.frame.depth)
        near = bool(wrist is not None and np.linalg.norm(then.pos-wrist[:2]) <= reach
                    and not approaching(self.past[i-1] if i else None, then, distance))
        self.hand = Hand(then.stamp, wrist, reach, distance, near)
        if near:
            self.detached, self.separated, self.held_point = False, 0, (then.pos, then.z)
        elif not self.detached:
            moved = self.moved(then.pos, then.z, then.size)
            self.separated = self.separated+1 if wrist is not None and moved else 0
            self.detached = self.separated >= 2 and then.source != "template"

    def update(self, stamp, bgr, depth, k):
        result, expired = self.begin(stamp)
        if expired:
            return result
        if not self.detached or self.offered is None or stamp-self.offered >= .20:
            self.offered = stamp
            self.worker.offer(Frame(stamp, bgr, depth, k), not self.locked)
        seen = self.worker.poll()
        if seen:
            self.pose_ms.extend(s.ms for s in seen)
            self.scene = dict(stamp=seen[-1].frame.stamp, people=seen[-1].people, wrists=seen[-1].wrists,
                              rois=[], state="waiting_ball" if seen[-1].people else "waiting_person")
        if self.scene is None or stamp-self.scene["stamp"] > HAND_TTL_S:
            self.scene = dict(stamp=stamp, people=[], wrists=[], rois=[], state="waiting_person")
        # For display only. These people and wrists belong to an earlier exposure.
        result.update((key, self.scene[key]) for key in ("people", "wrists", "rois"))

        following = self.locked
        match = (self.follow(stamp, bgr, [], result, k) if following else
                 self._acquire(seen, stamp, bgr, k, result))
        if match is not None:
            box, source = match[:2]
            pos = center(box)
            xyz, z = self.measure_at(stamp, box, bgr, depth, k)
            if xyz is not None:
                result.update(xyz=xyz.tolist(), in_view=self.in_view(xyz))
            if following:
                self.speed = .65*(pos-center(self.box))/(stamp-self.stamp) + .35*self.speed
            if source != "template":
                self.last_seen = stamp
                self.template = bgr[box[1]:box[3], box[0]:box[2]].copy()
            self.stamp, self.box, self.last_depth = stamp, box, z
            self.trail.append(tuple(pos))
            self.past.append(Past(stamp, pos, z, diameter(box), source))
            while stamp-self.past[0].stamp > HISTORY_S:
                self.past.popleft()
        if self.locked:
            for s in seen:
                self._judge(s)
        if match is None:
            return result

        hand, now = self.hand, self.past[-1]
        fresh = hand is not None and stamp-hand.stamp <= HAND_TTL_S
        near = bool(fresh and hand.near and np.linalg.norm(now.pos-hand.wrist[:2]) <= hand.reach
                    and not approaching(self.past[-2] if len(self.past) > 1 else None, now, hand.range))
        state = "separated" if self.detached else "held" if self.locked else "acquiring"
        if state == "held" and fresh and hand.wrist is None:
            state = "tracking"
        pending = state == "held" and not near
        result.update(state=state, apple=box, source=source, at_hand=near and state != "separated",
                      hand_pending=pending, trail=list(self.trail),
                      pose_checked=near if state == "held" else hand is not None and hand.stamp == stamp,
                      hand_age_ms=None if hand is None else (stamp-hand.stamp)*1000,
                      track_id=self.serial if self.locked else None)
        return result
