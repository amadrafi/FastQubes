"""Recorded clips: write them from a live camera and read them back like a camera.

A clip is ``<name>.mp4`` plus a sidecar ``<name>.json`` holding the capture timestamp of
every frame (video containers only store a nominal frame rate) and free-form metadata.
``VideoFile`` has the same ``frames()`` interface as ``Webcam``, so any pipeline runs
unchanged on live or recorded footage.
"""

from __future__ import annotations

import json
import queue
import threading
from collections.abc import Iterator
from pathlib import Path

import cv2
import numpy as np

from mlcube.capture.webcam import Frame


def sidecar_path(video: Path) -> Path:
    return Path(video).with_suffix(".json")


class VideoFile:
    """Context-managed clip reader yielding ``Frame`` objects with capture timestamps."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.meta: dict = {}
        self._timestamps: list[float] | None = None
        self._cap: cv2.VideoCapture | None = None

    def __enter__(self) -> VideoFile:
        self.open()
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def open(self) -> None:
        self._cap = cv2.VideoCapture(str(self.path))
        if not self._cap.isOpened():
            raise RuntimeError(f"Could not open video {self.path}")
        side = sidecar_path(self.path)
        if side.exists():
            data = json.loads(side.read_text())
            self._timestamps = data.get("timestamps")
            self.meta = data.get("meta", {})

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    @property
    def fps(self) -> float:
        """Measured capture rate if timestamps were recorded, else the container's rate."""
        ts = self._timestamps
        if ts and len(ts) > 1:
            return (len(ts) - 1) / max(ts[-1] - ts[0], 1e-9)
        assert self._cap is not None
        return float(self._cap.get(cv2.CAP_PROP_FPS)) or 30.0

    @property
    def frame_count(self) -> int:
        """Frames in the file, as its container says (0 when it does not say)."""
        assert self._cap is not None, "Call open() first"
        n = self._cap.get(cv2.CAP_PROP_FRAME_COUNT)
        return int(n) if 0 < n < 1e9 else 0  # NaN or nonsense: unknown

    def frames(self) -> Iterator[Frame]:
        assert self._cap is not None, "Call open() first"
        ts, nominal = self._timestamps, self.fps
        index = 0
        while True:
            ok, image = self._cap.read()
            if not ok:
                break
            if ts and index < len(ts):
                stamp = ts[index] - ts[0]
            else:
                stamp = index / nominal
            yield Frame(image=image, timestamp=stamp, index=index)
            index += 1


class ClipWriter:
    """Writes frames to disk on a background thread so encoding never stalls capture."""

    def __init__(self, path: str | Path, fps: float, meta: dict | None = None):
        self.path = Path(path)
        self.fps = fps
        self.meta = dict(meta or {})
        self.timestamps: list[float] = []
        self.dropped = 0
        self._queue: queue.Queue = queue.Queue(maxsize=240)
        self._writer: cv2.VideoWriter | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def write(self, image: np.ndarray, timestamp: float, block: bool = False) -> None:
        """Queue a frame. A live camera never waits (``block=False``: frames are dropped if
        the disk falls behind); offline writers such as the synthetic renderer must not
        lose frames and pass ``block=True``."""
        if block:
            self._queue.put((image, timestamp))
            return
        try:
            self._queue.put_nowait((image, timestamp))
        except queue.Full:
            self.dropped += 1  # disk too slow; never block the camera loop

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            if item is None:
                break
            image, timestamp = item
            if self._writer is None:
                h, w = image.shape[:2]
                self.path.parent.mkdir(parents=True, exist_ok=True)
                fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                self._writer = cv2.VideoWriter(str(self.path), fourcc, self.fps, (w, h))
                if not self._writer.isOpened():
                    raise RuntimeError(f"Could not open video writer for {self.path}")
            self._writer.write(image)
            self.timestamps.append(timestamp)

    def close(self) -> Path:
        """Flush, finalise the file and write the sidecar. Returns the video path."""
        self._queue.put(None)
        self._thread.join()
        if self._writer is not None:
            self._writer.release()
        ts = self.timestamps
        measured = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-9) if len(ts) > 1 else 0.0
        meta = {**self.meta, "frames": len(ts), "measured_fps": round(measured, 2),
                "dropped_by_writer": self.dropped}  # fmt: skip
        sidecar_path(self.path).write_text(json.dumps({"meta": meta, "timestamps": ts}))
        return self.path
