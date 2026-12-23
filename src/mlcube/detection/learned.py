"""Learned cube box detector running on Core ML.

Wraps the .mlpackage produced by ``scripts/train_detector.py`` and returns the same
``CubeDetection`` type as the classical detector, so the two are interchangeable.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from mlcube.detection.cube import CubeDetection

DEFAULT_MODEL = Path("models/cube_det_v1.mlpackage")


class LearnedCubeDetector:
    def __init__(
        self,
        model: str | Path = DEFAULT_MODEL,
        confidence: float = 0.35,
        iou: float = 0.5,
    ):
        import coremltools as ct  # imported lazily: only needed with the ml extras

        # The Neural Engine: 2 to 4 times faster than the GPU here, which stays free.
        self.model = ct.models.MLModel(str(model), compute_units=ct.ComputeUnit.CPU_AND_NE)
        self.confidence, self.iou = confidence, iou
        size = self.model.get_spec().description.input[0].type.imageType
        self.in_w, self.in_h = int(size.width), int(size.height)

    def _letterbox(self, frame: np.ndarray) -> tuple[np.ndarray, float, int, int]:
        """Scale to fit the model input, pad with grey. Returns image, scale, x/y padding."""
        h, w = frame.shape[:2]
        scale = min(self.in_w / w, self.in_h / h)
        nw, nh = int(round(w * scale)), int(round(h * scale))
        px, py = (self.in_w - nw) // 2, (self.in_h - nh) // 2
        canvas = np.full((self.in_h, self.in_w, 3), 114, np.uint8)
        canvas[py : py + nh, px : px + nw] = cv2.resize(
            frame, (nw, nh), interpolation=cv2.INTER_AREA
        )
        return canvas, scale, px, py

    def detect_all(self, frame: np.ndarray) -> list[CubeDetection]:
        """Every cube found, most confident first."""
        from PIL import Image

        canvas, scale, px, py = self._letterbox(frame)
        out = self.model.predict(
            {
                "image": Image.fromarray(cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)),
                "iouThreshold": self.iou,
                "confidenceThreshold": self.confidence,
            }
        )
        boxes = np.asarray(out["coordinates"]).reshape(-1, 4)  # cx, cy, w, h in 0..1
        if len(boxes) == 0:
            return []
        # One row per box, one column per class slot; only the cube class is ever used.
        scores = np.asarray(out["confidence"]).reshape(len(boxes), -1).max(1)
        h, w = frame.shape[:2]
        found = []
        for i in np.argsort(-scores):
            cx, cy, bw, bh = boxes[i] * [self.in_w, self.in_h, self.in_w, self.in_h]
            x1 = int(np.clip((cx - bw / 2 - px) / scale, 0, w))
            y1 = int(np.clip((cy - bh / 2 - py) / scale, 0, h))
            x2 = int(np.clip((cx + bw / 2 - px) / scale, 0, w))
            y2 = int(np.clip((cy + bh / 2 - py) / scale, 0, h))
            if x2 - x1 < 2 or y2 - y1 < 2:
                continue
            hull = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.int32)
            found.append(CubeDetection((x1, y1, x2, y2), hull, float(scores[i])))
        return found

    def detect(self, frame: np.ndarray) -> CubeDetection | None:
        """Most confident cube in the frame, or None."""
        found = self.detect_all(frame)
        return found[0] if found else None
