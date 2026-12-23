"""Webcam frame streaming via OpenCV."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Iterator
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
    exact = [i for i in hits if names[i].lower() == camera.lower()]
    hits = exact or hits  # "Link 2C" itself, not also "Link 2C Virtual Camera"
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


class CameraSwitch:
    """A webcam that can be changed while it runs, and waited for: ``frames()`` never ends by
    itself. A camera that is missing, taken by another app or unplugged is tried again every
    ``retry`` seconds; ``error`` says what is wrong meanwhile, for the person at the timer.

    ``want``: an index or a name (``Webcam``). ``open`` tries once now: macOS asks for the
    camera permission only on the main thread. ``frames`` then runs on the capture thread, the
    only one that touches the camera; ``select`` and ``stop`` may come from any."""

    def __init__(
        self,
        want: int | str = 0,
        width: int = 1920,
        height: int = 1080,
        fps: int = 60,
        opener: Callable = Webcam,
        names: Callable[[], dict[int, str]] = camera_names,
        retry: float = 2.0,
    ):
        self._size, self._retry = (width, height, fps), retry
        self._opener, self._names = opener, names
        self._lock = threading.Lock()
        self._changed, self._stopped = threading.Event(), threading.Event()
        self._want, self._camera = want, None
        self.name: str | None = None  # of the camera that is open
        self.error: str | None = None

    def names(self) -> list[str]:
        """The cameras connected now."""
        return list(self._names().values())

    def open(self) -> bool:
        with self._lock:
            want = self._want
            self._changed.clear()
        camera = None
        try:
            camera = self._opener(want, *self._size)
            camera.open()
        except RuntimeError as err:
            if camera is not None:
                camera.close()
            self.name, self.error = None, self._why(want, camera is None, err)
            return False
        self._camera, self.error = camera, None
        self.name = self._names().get(camera.camera, f"camera {camera.camera}")
        return True

    @staticmethod
    def _why(want: int | str, missing: bool, err: Exception) -> str:
        if missing and "several" in str(err):
            return str(err)
        if missing:
            return f"{want} is not connected. Plug it in, or choose another camera in Settings."
        return (
            "The camera did not open. Close other apps that use it, and allow your terminal app "
            "in System Settings > Privacy & Security > Camera, then start the timer again."
        )

    def select(self, want: int | str) -> None:
        with self._lock:
            self._want = want
            self._changed.set()

    def stop(self) -> None:
        self._stopped.set()
        self._changed.set()

    def frames(self) -> Iterator[Frame]:
        index = 0
        try:
            while not self._stopped.is_set():
                if self._changed.is_set():
                    self._close()
                if self._camera is None and not self.open():
                    self._changed.wait(self._retry)
                    continue
                try:
                    for frame in self._camera.frames():
                        yield Frame(frame.image, frame.timestamp, index)
                        index += 1
                        if self._changed.is_set():
                            break
                    else:
                        self.error = f"{self.name} stopped sending pictures. Trying again ..."
                except RuntimeError:  # opened, but no frame ever came
                    self.error = f"{self.name} sends no pictures. Another app may be using it."
                self._close()
                if self.error:
                    self._changed.wait(self._retry)
        finally:
            self._close()

    def _close(self) -> None:
        if self._camera is not None:
            self._camera.close()
            self._camera = None
