"""Guided six-face scan: buffers detections, captures stable faces, then infers the state.

UI-free so it can be driven by the webcam script or by tests.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from mlcube.detection.face import FaceDetection
from mlcube.state.cube import FACES
from mlcube.state.inference import infer_state

FACE_ORDER = FACES  # URFDLB
SCAN_HINTS = {
    "U": "TOP face to camera, FRONT face at bottom of frame",
    "R": "RIGHT face to camera, TOP face up",
    "F": "FRONT face to camera, TOP face up",
    "D": "BOTTOM face to camera, FRONT face at top of frame",
    "L": "LEFT face to camera, TOP face up",
    "B": "BACK face to camera, TOP face up",
}


@dataclass
class FaceScanner:
    buffer: int = 8  # frames remembered
    stable_min: int = 6  # detections within the buffer needed to capture
    history: deque = field(init=False)
    lab: dict[str, np.ndarray] = field(default_factory=dict)
    seen: dict[str, np.ndarray] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.history = deque(maxlen=self.buffer)

    # ---- per-frame ----
    def update(self, det: FaceDetection | None) -> None:
        self.history.append(None if det is None else (det.sample.lab, det.sample.good))

    @property
    def hits(self) -> list[tuple[np.ndarray, np.ndarray]]:
        return [h for h in self.history if h is not None]

    @property
    def stable(self) -> bool:
        return len(self.hits) >= self.stable_min

    # ---- scan progress ----
    @property
    def next_face(self) -> str | None:
        return next((f for f in FACE_ORDER if f not in self.lab), None)

    @property
    def done(self) -> bool:
        return self.next_face is None

    @property
    def hint(self) -> str:
        nxt = self.next_face
        return f"Scan {nxt}: {SCAN_HINTS[nxt]}" if nxt else "Done - r to rescan"

    def capture(self) -> bool:
        """Store the current face from the buffered frames. False if not stable yet."""
        face = self.next_face
        if face is None or not self.stable:
            return False
        hits = self.hits
        labs_all = np.array([h[0] for h in hits])  # (n, 9, 3)
        good_all = np.array([h[1] for h in hits])  # (n, 9)
        seen = good_all.mean(0) >= 0.5  # visible in most frames
        lab = np.array(
            [
                np.median(labs_all[good_all[:, i], i], 0) if seen[i] else np.zeros(3)
                for i in range(9)
            ]
        )
        self._store(face, lab, seen)
        return True

    def skip(self) -> bool:
        """Mark the next face as unseen – it will be inferred from piece constraints."""
        face = self.next_face
        if face is None:
            return False
        self._store(face, np.zeros((9, 3)), np.zeros(9, bool))
        return True

    def reset(self) -> None:
        self.lab.clear()
        self.seen.clear()
        self.history.clear()

    def _store(self, face: str, lab: np.ndarray, seen: np.ndarray) -> None:
        self.lab[face], self.seen[face] = lab, seen
        self.history.clear()

    # ---- result ----
    def result(self) -> dict:
        """Most likely legal state; see ``mlcube.state.inference.infer_state``."""
        if not self.done:
            raise RuntimeError("Scan all six faces (or skip them) first")
        lab = np.vstack([self.lab[f] for f in FACE_ORDER])
        seen = np.concatenate([self.seen[f] for f in FACE_ORDER])
        return infer_state(lab, seen)
