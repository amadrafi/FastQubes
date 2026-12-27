"""One attempt's video: full camera frames to H.264 on a thread of its own.

``write`` only queues the frame, so the analysis never waits for the encoder (5.2 ms a 1080p
frame on the Mac's hardware encoder). H.264 is what browsers play; OpenCV's default mp4v is not.
Left to itself OpenCV asks for 1 bit per pixel and frame: 63 Mbit/s at 1080p60, 157 MB for a 20 s
solve. ``BITRATE`` asks for a third of that, 50 MB per 20 s (on a drill clip 16 Mbit/s cost 1.2 dB
of PSNR: 43.9 -> 42.7 dB). Keyframes come every 0.5 s, so seeking is quick. A full queue drops
frames and counts them rather than holding up the camera; the queue is short because each 1080p
frame is 6 MB.

A video container keeps only a nominal frame rate, and a frame dropped here or before the
analysis would shift every later frame's time. So the capture time of every frame written is
kept (``times``) and saved beside the video as ``<stem>.frames.npy`` (float64, one per frame
of the file, in order; ``save_times``): gaps in it are the frames dropped, whoever dropped them.

    rec = Recorder(path, fps=60)
    rec.write(frame.image, frame.timestamp)    # from the inspection or hold start ...
    rec.close()                                # ... to the stop: the file is complete
    rec.save_times(final_path)                 # <stem>.frames.npy beside the video
    rec.cancel()                               # or: the attempt was given up, no file
"""

from __future__ import annotations

import os
import queue
import threading
from pathlib import Path

import cv2
import numpy as np

FOURCC = "avc1"
BITRATE = 20_000_000  # bits a second
QUEUE = 45  # frames (about 280 MB of 1080p) the encoder may fall behind before frames drop


def frame_times_path(video: str | Path) -> Path:
    """Where the capture times of a video's frames are kept: ``<stem>.frames.npy`` beside it."""
    video = Path(video)
    return video.with_name(f"{video.stem}.frames.npy")


def load_times(video: str | Path) -> np.ndarray | None:
    """The capture times of a video's frames (``frame_times_path``), or None if not kept."""
    path = frame_times_path(video)
    try:
        return np.load(path).astype(np.float64) if path.is_file() else None
    except (OSError, ValueError):
        return None


def frame_marks(times: np.ndarray, start: float, off: float = 0.01) -> list[list[float]]:
    """When the frames of a video were taken, for the page: ``[frame, seconds after start]`` of as
    few frames as say it for all the others within ``off`` seconds, on straight lines between them.
    The file plays at a steady rate; frames dropped or late would move all after them."""
    t = np.asarray(times, float) - start
    if not len(t):
        return []
    marks, first = [0], 0
    low, high = -np.inf, np.inf  # the slopes that still pass every frame since ``first`` closely
    for i in range(1, len(t)):
        slope = (t[i] - t[first]) / (i - first)
        if not low <= slope <= high:
            marks.append(i - 1)
            first, low, high = i - 1, -np.inf, np.inf
        low = max(low, (t[i] - off - t[first]) / (i - first))
        high = min(high, (t[i] + off - t[first]) / (i - first))
    if marks[-1] != len(t) - 1:
        marks.append(len(t) - 1)
    return [[k, round(float(t[k]), 4)] for k in marks]


def prune_videos(folder: str | Path, limit: float, keep: set[str] | frozenset = frozenset()) -> int:
    """Delete the oldest solve videos (and their frame times) of ``folder`` until those left fit
    in ``limit`` bytes. The newest one and the solves in ``keep`` (their ids) always stay, and so
    do the solves themselves: only the pictures go. How many were deleted."""
    newest_first = sorted(Path(folder).glob("solve_*.mp4"), reverse=True)  # names are dates
    total, gone = 0, 0
    for i, video in enumerate(newest_first):
        size = video.stat().st_size
        if i == 0 or video.stem in keep or total + size <= limit:
            total += size
            continue
        video.unlink(missing_ok=True)
        frame_times_path(video).unlink(missing_ok=True)
        gone += 1
    return gone


def open_writer(path: Path, fps: float, size: tuple[int, int]) -> cv2.VideoWriter:
    """An H.264 writer through FFmpeg at ``BITRATE`` (where OpenCV can set it: 5.x); raises if it
    cannot be opened."""
    fourcc = cv2.VideoWriter_fourcc(*FOURCC)
    prop = getattr(cv2, "VIDEOWRITER_PROP_BITRATE", None)
    params = [] if prop is None else [prop, BITRATE]
    writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, fourcc, float(fps), size, params)
    if not writer.isOpened() and params:
        writer = cv2.VideoWriter(str(path), cv2.CAP_FFMPEG, fourcc, float(fps), size)
    if not writer.isOpened():
        raise RuntimeError(f"could not open an H.264 writer for {path}")
    return writer


class Recorder:
    """Frames to ``path`` at ``fps``. ``start`` is the capture time of the first frame written,
    ``frames`` how many were written, ``dropped`` how many the full queue threw away, ``times``
    the capture time of each frame in the file (complete after ``close``)."""

    def __init__(self, path: str | Path, fps: float, queue_size: int = QUEUE, opener=open_writer):
        self.path, self.fps = Path(path), float(fps)
        self.start: float | None = None
        self.last: float | None = None  # capture time of the last frame queued
        self.frames = 0
        self.dropped = 0
        self._times: list[float] = []
        self.error: str | None = None
        self._open = opener
        self._queue: queue.Queue = queue.Queue(maxsize=queue_size)
        self._discard = threading.Event()
        self._closed = False
        self._thread = threading.Thread(target=self._run, daemon=True, name="recorder")
        self._thread.start()

    def write(self, image: np.ndarray, timestamp: float) -> bool:
        """Queue a frame (it must not be changed afterwards); False if it was dropped."""
        if self._closed or self.error:
            return False
        try:
            self._queue.put_nowait((image, timestamp))
        except queue.Full:
            self.dropped += 1
            return False
        if self.start is None:
            self.start = timestamp
        self.last = timestamp
        return True

    def close(self) -> Path | None:
        """Write what is queued and finish the file. The path, or None if nothing was written."""
        self._finish()
        if self.frames == 0:
            self.path.unlink(missing_ok=True)
            return None
        return self.path

    @property
    def times(self) -> np.ndarray:
        return np.array(self._times, np.float64)

    def save_times(self, video: str | Path) -> Path | None:
        """``times`` as ``<stem>.frames.npy`` beside ``video`` (after ``close``; the video may
        have been renamed since). None when no frame was written."""
        if not self._times:
            return None
        target = frame_times_path(video)
        part = target.with_name(f".{target.stem}.part.npy")
        try:
            np.save(part, self.times)
            os.replace(part, target)
        finally:
            part.unlink(missing_ok=True)
        return target

    def cancel(self) -> None:
        """Stop and remove the file."""
        self._discard.set()
        self._finish()
        self.path.unlink(missing_ok=True)

    def _finish(self) -> None:
        if not self._closed:
            self._closed = True
            self._queue.put(None)
        self._thread.join()

    def _run(self) -> None:
        writer = None
        try:
            while (item := self._queue.get()) is not None:
                if self._discard.is_set() or self.error:
                    continue
                image, timestamp = item
                if writer is None:
                    self.path.parent.mkdir(parents=True, exist_ok=True)
                    writer = self._open(self.path, self.fps, (image.shape[1], image.shape[0]))
                writer.write(image)
                self._times.append(float(timestamp))
                self.frames += 1
        except Exception as err:  # noqa: BLE001 (a broken encoder must not stop the timer)
            self.error = f"{type(err).__name__}: {err}"
            while self._queue.get() is not None:
                pass
        finally:
            if writer is not None:
                writer.release()
