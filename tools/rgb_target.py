"""Local NanoTrack v2 inference. Keep the first exemplar, never update the motion state."""

from math import isfinite, sqrt
from pathlib import Path

import cv2
import numpy as np


MODELS = Path(__file__).resolve().parents[1] / "models"
BACKBONE = MODELS / "nanotrack_backbone_sim.onnx"
HEAD = MODELS / "nanotrack_head_sim.onnx"


def _scale(box):
    """Image pixels per network pixel including the NanoTrack context margin."""
    left, top, right, bottom = box[:4]
    w, h = right - left, bottom - top
    if not (w > 0 and h > 0 and isfinite(w + h)):
        raise ValueError("Expected a finite box with positive width and height")
    context = (w + h) * .5
    return sqrt((w + context) * (h + context)) / 127


def _blob(bgr, cx, cy, scale, size):
    # Subpixel sampling with edge padding. The model expects RGB values on [0, 255].
    offset = (size // 2) * scale
    inverse = np.array(((scale, 0, cx - offset), (0, scale, cy - offset)), dtype=np.float32)
    crop = cv2.warpAffine(bgr, inverse, (size, size), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderMode=cv2.BORDER_REPLICATE)
    return cv2.dnn.blobFromImage(crop, swapRB=True)


class Target:
    """Match a fixed target around caller-supplied predictions in full-frame coordinates."""

    def __init__(self):
        import onnxruntime as ort

        for path in (BACKBONE, HEAD):
            if not path.is_file():
                raise FileNotFoundError(f"Missing local model: {path}")
        options = ort.SessionOptions()
        options.intra_op_num_threads = options.inter_op_num_threads = 1
        self.backbone = ort.InferenceSession(str(BACKBONE), options, providers=["CPUExecutionProvider"])
        self.head = ort.InferenceSession(str(HEAD), options, providers=["CPUExecutionProvider"])
        # The exported backbone declares a fixed 255-pixel input. OpenCV can use the
        # same convolution weights for the one-time 127-pixel exemplar pass.
        self.encoder = cv2.dnn.readNetFromONNX(str(BACKBONE))
        self.exemplar = None

    def start(self, bgr, box):
        """Replace the exemplar only on an explicit new selection."""
        self.exemplar = None
        x1, y1, x2, y2 = box[:4]
        self.encoder.setInput(_blob(bgr, (x1 + x2) / 2, (y1 + y2) / 2, _scale(box), 127))
        self.exemplar = self.encoder.forward()

    def locate(self, bgr, predicted_center, previous_box):
        """Return a clipped (left, top, right, bottom, probability) or None."""
        if self.exemplar is None:
            return None
        height, width = bgr.shape[:2]
        cx, cy = predicted_center
        if not (0 <= cx < width and 0 <= cy < height):
            return None
        scale = _scale(previous_box)
        search, = self.backbone.run(None, {"input": _blob(bgr, cx, cy, scale, 255)})
        logits, offsets = self.head.run(None, {"input1": self.exemplar, "input2": search})
        # Foreground softmax for each cell in the 16x16 response map.
        margin = logits[0, 1] - logits[0, 0]
        row, col = np.unravel_index(margin.argmax(), margin.shape)
        score = float(1 / (1 + np.exp(-np.clip(margin[row, col], -50., 50.))))
        # Blank search regions can still produce weak foreground peaks.
        if not isfinite(score) or score < .90:
            return None

        # The central cell (8, 8) is the predicted centre. The head regresses
        # distances to four edges in search-image pixels at stride 16.
        x, y = cx + (col - 8) * 16 * scale, cy + (row - 8) * 16 * scale
        edges = offsets[0, :, row, col] * scale
        if not np.isfinite(edges).all():
            return None
        left, top, right, bottom = edges
        x1, y1 = max(0, round(x - left)), max(0, round(y - top))
        x2, y2 = min(width, round(x + right)), min(height, round(y + bottom))
        if x1 < x2 and y1 < y2:
            return x1, y1, x2, y2, score
        return None
