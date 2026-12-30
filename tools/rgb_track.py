"""RGB-first person, wrist and apple association. No ROS or motion outputs."""

from collections import deque
import math

import cv2
import numpy as np


def center(box):
    return np.array([(box[0]+box[2])*.5, (box[1]+box[3])*.5])


def diameter(box):
    return math.sqrt((box[2]-box[0])*(box[3]-box[1]))


def region(points, radius, shape):
    """Clip a search area in full colour pixel coordinates."""
    h, w = shape[:2]
    xs, ys = zip(*(p[:2] for p in points))
    return (min(w, max(0, int(min(xs)-radius))), min(h, max(0, int(min(ys)-radius))),
            max(0, min(w, math.ceil(max(xs)+radius))), max(0, min(h, math.ceil(max(ys)+radius))))


def red_mask(bgr):
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return cv2.inRange(hsv, (0, 85, 48), (11, 255, 255)) | cv2.inRange(hsv, (168, 85, 48), (179, 255, 255))


def measure(box, bgr, depth, k, base_color, radius):
    """Estimate the centre from red surface pixels in aligned depth, independently of identity."""
    x1, y1, x2, y2 = box[:4]
    u, v = center(box)
    step = max(2, round(diameter(box)*.20))
    x, y = round(u), round(v)
    patch = np.s_[max(y1, y-step):min(y2, y+step+1), max(x1, x-step):min(x2, x+step+1)]
    z = depth[patch]
    good = (z > 0) & (red_mask(bgr[patch]) != 0)
    if good.sum() < max(5, z.size*.20):
        return None
    # Median of the central surface, then one effective radius along the view ray.
    front = np.median(z[good]) * .001
    fx, fy, cx, cy = k
    apparent = diameter(box) * (front+radius) / math.sqrt(fx*fy)
    if not .9*radius <= apparent <= 3.6*radius:
        return None  # e.g. a return from a wall behind a hole
    ray = np.array([(u-cx)/fx, (v-cy)/fy, 1.])
    point = ray * (front + radius/np.linalg.norm(ray))
    return base_color[:3, :3] @ point + base_color[:3, 3]


def overlap(a, b):
    area = max(0, min(a[2], b[2])-max(a[0], b[0])) * max(0, min(a[3], b[3])-max(a[1], b[1]))
    return area / (diameter(a)**2 + diameter(b)**2 - area)


def zoom_regions(crop, near):
    """Propose tighter crops for the fruit model. Red alone never starts a track."""
    stats = cv2.connectedComponentsWithStats(red_mask(crop))[2][1:]
    proposals = []
    for x, y, w, h, area in stats.tolist():
        if (min(w, h) < 6 or area < 40 or area < .22*w*h or not .48 <= w/h <= 2.1):
            continue
        point = np.array([x+w/2, y+h/2])
        if not near(point):
            continue
        radius = max(20., 1.65*max(w, h))
        if 2*radius > .9*max(crop.shape[:2]):
            continue
        proposals.append((area, region([point], radius, crop.shape)))
    return [rect for _, rect in sorted(proposals, reverse=True)[:2]]


def wrist_groups(people, wrists):
    """Group keypoints by detection within a frame. Detector order may change."""
    for index, person in enumerate(people):
        hands = [w for w in wrists if w[4] == index]
        if hands:
            reach = max(45., .20*max(person[2]-person[0], person[3]-person[1]))
            yield person, hands, reach


def wrist_range(wrist, depth):
    """Median depth in metres on the wrist, or None without enough valid pixels."""
    x, y = (round(v) for v in wrist[:2])
    sample = depth[max(0, y-5):y+6, max(0, x-5):x+6]
    valid = sample[sample > 0]
    return np.median(valid)*.001 if valid.size >= 30 else None


def in_observation(point, origin, normal, limits):
    """RGB volume in plane coordinates. Points and origin use base metres."""
    delta = np.asarray(point) - origin
    side = np.cross([0., 0., 1.], normal)
    side /= np.linalg.norm(side)
    return bool(limits["near_m"] <= delta @ normal <= limits["far_m"] and
                abs(delta @ side) <= limits["half_width_m"] and
                limits["min_height_m"] <= delta @ np.cross(normal, side) <= limits["max_height_m"])


class AppleTracker:
    """Acquire near a visible wrist. Follow a fixed visual exemplar independently."""
    max_gap = .120
    max_range_m = None  # Optional limit for new candidates, along the plane normal.

    def __init__(self, models, geometry, *, wrist_camera=None, search=None, batch_search=False):
        self.models = models
        self.target = getattr(models, "target", None)
        self.base_color = geometry["T_base_color"]
        # Only moving-camera simulations supply time-indexed poses. The live
        # observer has a stationary wrist and never feeds back a virtual pose.
        self.wrist_camera = wrist_camera
        self.search = search
        self.batch_search = batch_search
        self.radius = geometry["object"]["radius_m"]
        self.origin = geometry["face"].ravel()
        self.normal = geometry["normal"].ravel()
        self.limits = geometry["observation"]
        self.serial = 0
        self.reset()

    def measure_at(self, stamp, box, bgr, depth, k):
        """Return a base-frame centre and its optical depth at this exposure."""
        camera = self.base_color if self.wrist_camera is None else self.wrist_camera.at(stamp)
        xyz = measure(box, bgr, depth, k, camera, self.radius)
        z = None if xyz is None else (xyz-camera[:3, 3]) @ camera[:3, 2]
        return xyz, z

    def reset(self):
        if self.search is not None:
            self.search.reset()
        self.box = self.stamp = self.first = self.template = self.last_seen = None
        self.click = None
        self.votes = 0
        self.person = self.side = self.last_depth = self.held_point = None
        self.trail = deque(maxlen=45)
        self.speed = np.zeros(2)
        self.hits = self.separated = 0
        self.locked = self.detached = False
        self.last_pose = None

    def beyond_range(self, box, bgr, depth, k):
        """A measured candidate far behind the throwing area. Missing depth never rejects."""
        if self.max_range_m is None:
            return False
        xyz = measure(box, bgr, depth, k, self.base_color, self.radius)
        return xyz is not None and (xyz-self.origin) @ self.normal > self.max_range_m

    def in_view(self, point):
        return in_observation(point, self.origin, self.normal, self.limits)

    def match(self, crop, origin, prediction, gate):
        """Bridge a brief missed detection using the most recent verified crop."""
        if self.template is None:
            return None
        h, w = self.template.shape[:2]
        if h > crop.shape[0] or w > crop.shape[1]:
            return None
        # Normalised squared difference is defined even for an almost solid red patch.
        error, _, (x, y), _ = cv2.minMaxLoc(cv2.matchTemplate(crop, self.template, cv2.TM_SQDIFF_NORMED))
        if error > .18 or cv2.countNonZero(red_mask(crop[y:y+h, x:x+w])) < w*h*.20:
            return None
        x, y = x+origin[0], y+origin[1]
        box = (x, y, x+w, y+h, 1.-error)
        return box if np.linalg.norm(center(box)-prediction) <= gate else None

    def approaching(self, stamp, z, wrist, depth):
        """A throw towards the lens can stay close to the wrist in the image."""
        if z is None or self.last_depth is None or wrist is None:
            return False
        # Use depth only to compare ranges of objects already localized by RGB.
        if self.last_depth - z < .35 * (stamp - self.stamp):
            return False
        distance = wrist_range(wrist, depth)
        return distance is not None and distance - z > .20

    def detect(self, bgr, roi, near, result):
        """Evaluate one bounded ROI, retrying small red regions at a larger scale."""
        return self._detect_regions(bgr, [(roi, near)], result)[0]

    def _detect_regions(self, bgr, searches, result, *, batch=None):
        """Keep wrist gates and duplicate suppression local to each person."""
        found = [[] for _ in searches]
        detectors = [None] * len(searches)

        def check(index, image, x0, y0, boxes, zoom):
            matches = found[index]
            near = searches[index][1]
            for x, y, r, b, score in boxes:
                result["raw_apple_count"] += 1
                x, y = max(x, 0), max(y, 0)
                r, b = min(r, image.shape[1]), min(b, image.shape[0])
                if min(r-x, b-y) < 7 or not .45 <= (r-x)/(b-y) <= 2.2:
                    continue
                if cv2.countNonZero(red_mask(image[y:b, x:r])) < .15*(r-x)*(b-y):
                    continue
                result["red_apple_count"] += 1
                box = (x+x0, y+y0, r+x0, b+y0, score)
                if not near(center(box)):
                    continue
                if self.locked and not .55 <= diameter(box)/diameter(self.box) <= 1.9:
                    continue
                if not any(overlap(box, prev) > .45 for prev in matches):
                    detectors[index] = "best.pt" if zoom else "YOLO26s"
                    matches.append(box)

        def run(jobs, zoom=False):
            if not jobs:
                return
            if batch is not None and len(jobs) > 1:
                detections = batch([image for _, image, _, _ in jobs], zoom=zoom)
                calls = 1
            else:
                detector = getattr(self.models, "zoom_apples", self.models.apples) if zoom else self.models.apples
                detections = (detector(image) for _, image, _, _ in jobs)
                calls = len(jobs)
            if not self.locked:
                result["search_batches"] += calls
            for job, boxes in zip(jobs, detections, strict=True):
                check(*job, boxes, zoom)

        wide = [(i, bgr[top:bottom, left:right], left, top)
                for i, ((left, top, right, bottom), _) in enumerate(searches)]
        if batch is not None:
            # A valid 7x7 box needs at least eight red pixels (15%).
            # A zoom proposal needs forty. Skip only provably empty searches.
            wide = [job for job in wide if cv2.countNonZero(red_mask(job[1])) >= 8]
        run(wide)
        zooms = []
        for i, crop, left, top in wide:
            if found[i]:
                continue
            near = searches[i][1]
            offset = np.array([left, top])
            for x, y, r, b in zoom_regions(crop, lambda p: near(p+offset)):
                zooms.append((i, crop[y:b, x:r], left+x, top+y))
        result["zoom_count"] += len(zooms)
        run(zooms, zoom=True)
        # Preserve the original per-person order even on an ambiguous frame.
        result["detector"] = next((name for name in reversed(detectors) if name), result["detector"])
        return found

    def select(self, x, y):
        """User identification is local to this run, with no disk image or model updates."""
        self.reset()
        self.click = (int(x), int(y))

    def clicked_box(self, bgr, depth, k, point, reach):
        x, y = point
        if not (0 <= x < bgr.shape[1] and 0 <= y < bgr.shape[0]):
            return None
        patch = np.s_[max(0, y-4):y+5, max(0, x-4):x+5]
        red = red_mask(bgr[patch]) > 0
        if red.mean() < .25:
            return None
        depths = depth[patch][red]
        valid = depths[depths > 0]
        radius = .25*reach
        if len(valid) >= 5:
            radius = self.radius*math.sqrt(k[0]*k[1]) / (.001*np.median(valid) + self.radius)
        rect = region([point], max(7., min(radius, reach)), bgr.shape)
        x1, y1, x2, y2 = rect
        if cv2.countNonZero(red_mask(bgr[y1:y2, x1:x2])) < .15*(x2-x1)*(y2-y1):
            return None
        return (*rect, None)

    def locate(self, bgr, prediction, gate):
        """Correlate with the first target, rejecting incompatible size, motion and colour."""
        if self.target is None or self.box is None:
            return None
        box = self.target.locate(bgr, prediction, self.box)
        if box is None or np.linalg.norm(center(box)-prediction) > gate:
            return None
        x, y, r, b = box[:4]
        if (min(r-x, b-y) < 7 or not .5 <= (r-x)/(b-y) <= 2.0 or
                not .60 <= diameter(box)/diameter(self.box) <= 1.7 or
                cv2.countNonZero(red_mask(bgr[y:b, x:r])) < .18*(r-x)*(b-y)):
            return None
        return box

    def same_hand(self, groups):
        # Keep the same side of the same person even if YOLO changes detection order.
        if self.person is not None and groups:
            person, hands, reach = max(groups, key=lambda g: overlap(g[0], self.person))
            if overlap(person, self.person) > .25:
                hand = next((w for w in hands if w[3] == self.side), None)
                self.person = person
                return hand, reach
        return None, 0.

    def searches(self, groups, shape):
        """One bounded area per person, with the wrist gate for its detections."""
        def search(hands, reach):
            roi = region(hands, 1.45*reach, shape)
            return roi, lambda p: any(np.linalg.norm(p-w[:2]) <= reach for w in hands)

        return [search(hands, reach) for _, hands, reach in groups]

    def acquire(self, stamp, bgr, depth, k, groups, result, *, candidates=None):
        choices = []
        point, self.click = self.click, None
        source = "click" if point is not None else "YOLO"

        searches = self.searches(groups, bgr.shape)
        result["rois"] = [roi for roi, _ in searches]
        if len(groups) == 1:
            result["roi"] = result["rois"][0]
        batch = getattr(self.models, "apples_batch", None) if self.batch_search and point is None else None
        if batch is not None and candidates is None:
            candidates = self._detect_regions(bgr, searches, result, batch=batch)
        for i, (owner, hands, reach) in enumerate(groups):
            roi, near = searches[i]
            if point is not None:
                if not near(np.asarray(point)):
                    continue
                box = self.clicked_box(bgr, depth, k, point, reach)
                if box is None:
                    result["selection"] = "no_red"
                    continue
                boxes = [box]
            elif candidates is not None:
                boxes = candidates[i]
            else:
                boxes = self.detect(bgr, roi, near, result)
            for box in boxes:
                if self.beyond_range(box, bgr, depth, k):
                    continue
                hand = min(hands, key=lambda w: np.linalg.norm(center(box)-w[:2]))
                choices.append((box, owner, hand, reach, roi))

        if not choices and point is None and self.box is not None:
            hand, reach = self.same_hand(groups)
            if hand is not None and stamp-self.first[0] <= .30:
                box = self.locate(bgr, center(self.box), max(6., .375*diameter(self.box)))
                if box is not None and np.linalg.norm(center(box)-hand[:2]) <= reach:
                    choices.append((box, self.person, hand, reach, result["roi"]))
                    source = "NanoTrack"

        if len(choices) != 1:
            if point is not None and not result.get("selection"):
                result["selection"] = "no_wrist"
            result["state"] = "ambiguous" if choices else "waiting_ball" if result["people"] else "waiting_person"
            self.reset()
            return None
        box, person, hand, reach, result["roi"] = choices[0]
        pos = center(box)
        if (self.first is None or hand[3] != self.side or overlap(person, self.person) < .25 or
                stamp-self.stamp > .080 or np.linalg.norm(pos-self.first[1]) > max(5., .375*diameter(box))):
            self.reset()
            if source == "NanoTrack":
                result["state"] = "waiting_ball"
                return None
            self.side = hand[3]
            self.first = (stamp, pos)
            if self.target is not None:
                self.target.start(bgr, box)
        self.person = person
        self.hits += 1
        if source == "YOLO":
            # One confident class detection or two independent weaker detections.
            self.votes += 2 if box[4] >= .45 else 1
        if source == "click":
            result["selection"] = "captured"
        self.confirm(stamp, clicked=source == "click")
        return box, source, hand, reach

    def confirm(self, stamp, *, clicked=False):
        if clicked or (self.hits >= 6 and self.votes >= 2 and stamp-self.first[0] >= .100):
            self.locked = True
            self.serial += 1

    def follow(self, stamp, bgr, groups, result, k):
        dt = stamp-self.stamp
        prediction = None
        if self.detached and self.search is not None:
            prediction = self.search.project(stamp, self.serial, self.base_color, k, bgr.shape)
            result["search_model"] = "ballistic" if prediction is not None else "linear"
        if prediction is None:
            prediction = center(self.box) + self.speed*dt
        gate = max(38., 1.25*diameter(self.box)) + min(95., 600*dt + .6*np.linalg.norm(self.speed)*dt)
        roi = region([prediction], max(110., gate + diameter(self.box)), bgr.shape)
        result.update(predicted=tuple(prediction), track_id=self.serial, trail=list(self.trail),
                      roi=roi, rois=[roi])
        x0, y0, right, bottom = roi
        if right-x0 < 12 or bottom-y0 < 12:
            self.reset()
            result.update(state="track_lost", track_id=None)
            return None

        source = "NanoTrack"
        box = self.locate(bgr, prediction, gate)
        if box is None:
            candidates = self.detect(bgr, roi, lambda p: np.linalg.norm(p-prediction) <= gate, result)
            if len(candidates) == 1:
                box, source = candidates[0], "YOLO"
            elif not candidates and stamp-self.last_seen <= .075:
                box = self.match(bgr[y0:bottom, x0:right], (x0, y0), prediction, gate)
                source = "template"
        if box is None:
            self.separated = 0
            result["state"] = "coasting"
            return None
        hand, reach = self.same_hand(groups)
        return box, source, hand, reach

    def moved(self, pos, z, size):
        """Moving the wrist away from a stationary apple is not a throw."""
        if self.held_point is None:
            return False
        previous, previous_z = self.held_point
        return (np.linalg.norm(pos-previous) > .25*size or
                (z is not None and previous_z is not None and previous_z-z > .02))

    def begin(self, stamp):
        """Empty result for this exposure, and whether the preceding track has expired."""
        result = dict(state="waiting_person", people=[], wrists=[], roi=None, rois=[], apple=None,
                      source="", detector="", xyz=None, trail=[], predicted=None, track_id=None,
                      at_hand=False, in_view=None, pose_checked=False, zoom_count=0,
                      raw_apple_count=0, red_apple_count=0, search_batches=0)
        expired = self.stamp is not None and (not 0 < stamp-self.stamp <= self.max_gap or
                                              stamp-self.last_seen > self.max_gap)
        if expired:
            result["state"] = "track_lost" if self.locked else "waiting_ball"
            self.reset()
        return result, expired

    def update(self, stamp, bgr, depth, k, *, pose=None):
        result, expired = self.begin(stamp)
        if expired:
            return result
        groups = []
        # A separation cue used to disable the pose detector until track loss.
        # Look for the original wrist again even if the object stays in view.
        if not self.detached or self.last_pose is None or stamp-self.last_pose >= .20:
            people, wrists = self.models.pose(bgr) if pose is None else pose
            self.last_pose = stamp
            result.update(people=people, wrists=wrists, pose_checked=True)
            groups = list(wrist_groups(people, wrists))

        following = self.locked
        match = (self.follow(stamp, bgr, groups, result, k) if following else
                 self.acquire(stamp, bgr, depth, k, groups, result))
        if match is None:
            return result
        box, source, hand, reach = match
        pos = center(box)
        xyz, z = self.measure_at(stamp, box, bgr, depth, k)
        if xyz is not None:
            result.update(xyz=xyz.tolist(), in_view=self.in_view(xyz))
        at_hand = hand is not None and np.linalg.norm(pos-hand[:2]) <= reach
        if following:
            self.speed = .65*(pos-center(self.box))/(stamp-self.stamp) + .35*self.speed
            if at_hand and self.approaching(stamp, z, hand, depth):
                at_hand = False
            if at_hand:
                self.detached = False
            if not self.detached:
                moved = self.moved(pos, z, diameter(box))
                self.separated = self.separated + 1 if hand is not None and not at_hand and moved else 0
                if self.separated >= 2 and source != "template":
                    self.detached = True
        if at_hand:
            self.held_point = (pos, z)

        if source != "template":
            self.last_seen = stamp
            self.template = bgr[box[1]:box[3], box[0]:box[2]].copy()
        self.stamp, self.box = stamp, box
        self.last_depth = z
        self.trail.append(tuple(pos))
        state = "separated" if self.detached else "held" if self.locked else "acquiring"
        if self.locked and not self.detached and hand is None:
            state = "tracking"
        result.update(state=state, apple=box, source=source, at_hand=bool(at_hand),
                      trail=list(self.trail), track_id=self.serial if self.locked else None)
        return result
