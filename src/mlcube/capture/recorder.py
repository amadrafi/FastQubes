"""Live clip recording shared by the recorder scripts (record_session, record_drills)."""

from __future__ import annotations

import re
import threading
from collections import deque
from pathlib import Path

from mlcube.capture.video import ClipWriter
from mlcube.capture.webcam import Frame


def next_clip_path(folder: Path, tag: str) -> Path:
    """``<tag>_<n>.mp4`` with n one past the highest existing, so a clip is never overwritten
    (counting files would reuse a number after a deletion)."""
    pattern = re.compile(rf"{re.escape(tag)}_(\d+)")
    matches = (pattern.fullmatch(p.stem) for p in Path(folder).glob(f"{tag}_*.mp4"))
    taken = [int(m[1]) for m in matches if m]
    return Path(folder) / f"{tag}_{max(taken, default=-1) + 1:02d}.mp4"


class CaptureThread(threading.Thread):
    """Reads the camera as fast as it delivers and feeds the clip writer.

    Capture runs apart from the preview window, so drawing and key polling can never
    delay a frame. ``cam`` is anything with a ``frames()`` iterator of ``Frame``.
    """

    def __init__(self, cam):
        super().__init__(daemon=True)
        self.cam = cam
        self.latest: Frame | None = None
        self.writer: ClipWriter | None = None
        self.error: Exception | None = None
        self._lock = threading.Lock()
        self._stamps: deque[float] = deque(maxlen=600)
        self._halt = threading.Event()

    def run(self) -> None:
        try:
            for frame in self.cam.frames():
                if self._halt.is_set():
                    break
                with self._lock:
                    self.latest = frame
                    self._stamps.append(frame.timestamp)
                    if self.writer is not None:
                        self.writer.write(frame.image, frame.timestamp)
        except Exception as err:  # surfaced to the main loop
            self.error = err

    @property
    def fps(self) -> float:
        """Frames delivered during the last second."""
        with self._lock:
            now = self._stamps[-1] if self._stamps else 0.0
            return float(sum(1 for t in self._stamps if now - t <= 1.0))

    def start_clip(self, writer: ClipWriter) -> None:
        with self._lock:
            self.writer = writer

    def stop_clip(self) -> ClipWriter | None:
        with self._lock:
            writer, self.writer = self.writer, None
        return writer

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=5)


def finish(writer: ClipWriter | None) -> str | None:
    """Finalise a clip (an unfinalised .mp4 is unreadable). Returns a one-line summary."""
    if writer is None:
        return None
    path = writer.close()
    ts = writer.timestamps
    rate = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-9) if len(ts) > 1 else 0.0
    return f"saved {path}  ({len(ts)} frames, {rate:.1f} fps, {writer.dropped} dropped by writer)"
