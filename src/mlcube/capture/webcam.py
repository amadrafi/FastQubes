"""Webcam frame streaming via OpenCV."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Frame:
    image: np.ndarray  # BGR, HxWx3
    timestamp: float  # seconds, monotonic clock
    index: int


class Webcam:
    """Context-managed webcam. Requests HD resolution by default."""

    def __init__(self, camera: int = 0, width: int = 1920, height: int = 1080, fps: int = 60):
        self.camera = camera
        self.width, self.height, self.fps = width, height, fps
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> Webcam:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> None:
        # AVFoundation backend on macOS
        self._cap = cv2.VideoCapture(self.camera, cv2.CAP_AVFOUNDATION)
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open camera {self.camera}")
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        self._cap.set(cv2.CAP_PROP_FPS, self.fps)

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def actual_resolution(self) -> tuple[int, int]:
        assert self._cap is not None
        return (
            int(self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            int(self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
        )

    def frames(self) -> Iterator[Frame]:
        assert self._cap is not None, "Call open() first"
        index = 0
        while True:
            ok, image = self._cap.read()
            if not ok:
                break
            yield Frame(image=image, timestamp=time.monotonic(), index=index)
            index += 1
