"""Webcam frame streaming via OpenCV."""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass

import cv2
import numpy as np


def camera_names() -> dict[int, str]:
    """Camera names by the index ``cv2.VideoCapture`` uses, or {} if OpenCV cannot list them.

    OpenCV sorts cameras by device ID, so other tools (ffmpeg, System Settings) may number
    them differently."""
    lister = getattr(cv2.videoio_registry, "enumerateDevices", None)
    if lister is None:  # OpenCV before 5.1
        return {}
    return {d.cam_idx: d.cam_name for d in lister(cv2.CAP_AVFOUNDATION)}


def camera_arg(text: str) -> int | str:
    """``--camera`` value: an index, or part of a camera's name."""
    return int(text) if text.isdigit() else text


def find_camera(camera: int | str) -> int:
    """Index of the camera given by index or by part of its name (any case)."""
    if isinstance(camera, int):
        return camera
    names = camera_names()
    hits = [i for i, name in names.items() if camera.lower() in name.lower()]
    if len(hits) != 1:
        listing = ", ".join(f"{i}: {n}" for i, n in names.items()) or "none listed"
        problem = "matches several cameras" if hits else "matches no camera"
        raise RuntimeError(f"--camera {camera!r} {problem} ({listing})")
    return hits[0]


@dataclass
class Frame:
    image: np.ndarray  # BGR, HxWx3
    timestamp: float  # seconds, monotonic clock
    index: int


class Webcam:
    """Context-managed webcam. Requests HD resolution by default."""

    def __init__(self, camera: int | str = 0, width: int = 1920, height: int = 1080, fps: int = 60):
        self.camera = find_camera(camera)
        self.width, self.height, self.fps = width, height, fps
        self.read_timeout = 3.0  # seconds without a frame before the stream is considered dead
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
        failed_since: float | None = None
        while True:
            ok, image = self._cap.read()
            if not ok:
                # Cameras often return nothing while warming up, and can drop a read
                # mid-stream. Only give up after a sustained outage.
                now = time.monotonic()
                failed_since = failed_since or now
                if now - failed_since > self.read_timeout:
                    if index == 0:
                        raise RuntimeError(
                            f"Camera {self.camera} opened but delivered no frames. "
                            "Run scripts/camera_probe.py to find a working index."
                        )
                    break
                time.sleep(0.01)
                continue
            failed_since = None
            yield Frame(image=image, timestamp=time.monotonic(), index=index)
            index += 1
