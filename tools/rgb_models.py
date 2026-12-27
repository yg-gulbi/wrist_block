"""Offline BGR person and apple detection using trusted local Ultralytics weights."""

import argparse
import os
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np


DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models/fruit"
POSE_MODEL = Path(__file__).resolve().parents[1] / "models/yolov8n-pose.pt"
APPLE_MODEL = POSE_MODEL.with_name("yolo26s.pt")


def model_paths(directory):
    fruit = Path(directory).expanduser().resolve() / "best.pt"
    return POSE_MODEL, APPLE_MODEL, fruit


def _class_id(model, name, task):
    if model.task == task:
        for index, label in model.names.items():
            if label.casefold() == name.casefold():
                return index
    raise ValueError(f"Expected a local {task} model with class {name!r}")


class Models:
    """Return (x1, y1, x2, y2, confidence) in the input image's pixel coordinates."""

    def __init__(self, directory=DEFAULT_DIR, device="auto"):
        # Check absolute paths before invoking a library that can fetch missing weights.
        pose, wide, fruit = model_paths(directory)
        for path in (pose, wide, fruit):
            if not path.is_file():
                raise FileNotFoundError(f"Missing local model: {path}")
        os.environ.update(YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false", ULTRALYTICS_SAFE_LOAD="true")
        import torch
        from ultralytics import YOLO
        from ultralytics.utils import DEFAULT_CFG_DICT

        if device == "auto":
            device = "cuda:0" if torch.cuda.is_available() else "cpu"
        self.device = str(device)
        self._options = dict(device=self.device, verbose=False, save=False)
        if self.device != "cpu":
            if "quantize" in DEFAULT_CFG_DICT:
                self._options["quantize"] = "fp16"
            else:
                self._options["half"] = True
        self._person = YOLO(str(pose), task="pose")
        self._wide = YOLO(str(wide), task="detect")
        self._fruit = YOLO(str(fruit), task="detect")
        self._person_id = _class_id(self._person, "person", "pose")
        self._wide_id = _class_id(self._wide, "apple", "detect")
        self._apple_id = _class_id(self._fruit, "Apple", "detect")
        self.pose(np.zeros((720, 1280, 3), dtype=np.uint8))
        self.apples(np.zeros((416, 416, 3), dtype=np.uint8))
        self.zoom_apples(np.zeros((416, 416, 3), dtype=np.uint8))
        if self.device == "cpu":
            # Ultralytics resets the thread pool during predictor initialization.
            # Avoid starving the observation loop when the workstation is loaded.
            torch.set_num_threads(1)

    @staticmethod
    def _image(bgr):
        if (not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3
                or bgr.dtype != np.uint8 or bgr.size == 0):
            raise ValueError("Expected a non-empty uint8 BGR image")
        return np.ascontiguousarray(bgr)

    @staticmethod
    def _boxes(result, index):
        return [(int(x1), int(y1), int(np.ceil(x2)), int(np.ceil(y2)), score)
                for x1, y1, x2, y2, score, cls in result.boxes.data.cpu().tolist()
                if int(cls) == index and x1 < x2 and y1 < y2]

    def _predict(self, model, bgr, index, size, confidence):
        result = model.predict(source=self._image(bgr), classes=[index],
                               imgsz=size, conf=confidence, **self._options)[0]
        return self._boxes(result, index), result

    def pose(self, bgr):
        """Keep COCO wrist side and the current frame's person index together."""
        people, result = self._predict(self._person, bgr, self._person_id, 640, .45)
        wrists = []
        if people and result.keypoints is not None and len(result.keypoints) == len(people):
            h, w = bgr.shape[:2]
            wrists = [(x, y, score, side, index)
                      for index, points in enumerate(result.keypoints.data[:, 9:11].cpu().tolist())
                      for side, (x, y, score) in enumerate(points, start=9)
                      if score >= .25 and 0 < x < w and 0 < y < h]
        return people, wrists

    def people(self, bgr):
        return self.pose(bgr)[0]

    def apples(self, bgr):
        """Pass the person crop. Returned boxes are relative to its upper left."""
        return self._predict(self._wide, bgr, self._wide_id, 416, .20)[0]

    def zoom_apples(self, bgr):
        """The local fruit model was trained on close-up fruit."""
        return self._predict(self._fruit, bgr, self._apple_id, 416, .20)[0]

    def apples_batch(self, crops, *, zoom=False):
        """One result per input crop, in order and in its own pixel coordinates."""
        images = [self._image(crop) for crop in crops]
        if not images:
            return []
        model, index = (self._fruit, self._apple_id) if zoom else (self._wide, self._wide_id)
        results = model.predict(source=images, classes=[index], imgsz=416, conf=.20, **self._options)
        if len(results) != len(images):
            raise RuntimeError("Expected one detection result per crop")
        return [self._boxes(result, index) for result in results]


def _red_apple(directory, apple_id):
    """Select the first test image containing a red, labelled apple."""
    test = directory / "test"
    for label in sorted((test / "labels").glob("*.txt")):
        for line in label.read_text(encoding="utf-8").splitlines():
            fields = line.split()
            if len(fields) != 5 or int(fields[0]) != apple_id:
                continue
            path = test / "images" / (label.stem + ".jpg")
            if not path.is_file():
                continue
            bgr = cv2.imread(str(path))
            if bgr is None:
                continue
            h, w = bgr.shape[:2]
            x, y, bw, bh = map(float, fields[1:])
            box = bgr[max(0, int((y-bh/2)*h)):int((y+bh/2)*h),
                      max(0, int((x-bw/2)*w)):int((x+bw/2)*w)]
            if box.size:
                hue, sat, val = cv2.split(cv2.cvtColor(box, cv2.COLOR_BGR2HSV))
                if np.mean(((hue < 12) | (hue > 168)) & (sat > 60) & (val > 40)) > .35:
                    return path, bgr
    raise FileNotFoundError(f"No labelled red apple test image in {test}")


def benchmark(directory, device, repeats):
    models = Models(directory, device)
    from ultralytics import ASSETS

    person_file = ASSETS / "zidane.jpg"
    scene = cv2.imread(str(person_file))
    if scene is None:
        raise FileNotFoundError(person_file)
    scene = cv2.resize(scene, (1280, 720))
    apple_file, fruit = _red_apple(Path(directory).expanduser(), models._apple_id)
    print(f"Offline benchmark on {models.device}, {repeats} pairs including host transfers.")
    for detect, path, image in ((models.pose, person_file, scene), (models.apples, apple_file, fruit)):
        print(f"{detect.__name__} {path.name} {image.shape[1]}x{image.shape[0]} {detect(image)}")
    samples = []
    for _ in range(repeats):
        t0 = perf_counter()
        models.pose(scene)
        t1 = perf_counter()
        models.apples(fruit)
        t2 = perf_counter()
        samples.append((t1 - t0, t2 - t1, t2 - t0))
    for name, times in zip(("pose", "apples", "pair"), np.array(samples).T * 1000):
        p50, p95 = np.percentile(times, [50, 95])
        print(f"{name} p50 {p50:.2f} ms, p95 {p95:.2f} ms")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--benchmark", action="store_true", required=True)
    parser.add_argument("--directory", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--repeats", type=int, default=30)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    benchmark(args.directory, args.device, args.repeats)
