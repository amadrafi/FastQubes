"""Run the live app on a camera without losing frames.

Camera, analysis and window each keep their own pace. In one loop they cannot: showing a
1080p window waits for the screen (about 18 ms), so with the analysis a pass took 33 ms and
the camera silently dropped every second frame of 60. Here a capture thread queues every
frame, an analysis thread works through the queue in order, and the main thread (macOS allows
windows only there) draws the newest result whenever it is ready to show one.
"""

from __future__ import annotations

import threading
from collections import deque

import numpy as np

from mlcube.capture.webcam import Frame
from mlcube.ui.app import CubeApp
from mlcube.viz import GREEN, ORANGE


class LiveRunner:
    """``source`` is anything with a ``frames()`` iterator of ``Frame`` (an open ``Webcam``)."""

    def __init__(self, app: CubeApp, source, target_fps: float = 60.0, backlog: int = 12):
        self.app, self.source, self.target_fps = app, source, target_fps
        self.dropped = 0  # frames thrown away because the analysis fell ``backlog`` behind
        self.analysed = 0
        self.error: Exception | None = None
        self._backlog = backlog
        self._queue: deque[Frame] = deque()
        self._stamps: deque[float] = deque(maxlen=600)
        self._ready = threading.Condition()  # guards the queue, the stamps and the end flag
        self._app_lock = threading.Lock()  # the app is used by the analysis and the window
        self._halt, self._ended = threading.Event(), False
        self._shown = 0  # frames analysed when ``view`` last drew
        self._threads = [
            threading.Thread(target=self._capture, daemon=True),
            threading.Thread(target=self._analyse, daemon=True),
        ]

    def start(self) -> LiveRunner:
        for t in self._threads:
            t.start()
        return self

    def _capture(self) -> None:
        try:
            for frame in self.source.frames():
                if self._halt.is_set():
                    break
                with self._ready:
                    if len(self._queue) >= self._backlog:
                        self._queue.popleft()
                        self.dropped += 1
                    self._queue.append(frame)
                    self._stamps.append(frame.timestamp)
                    self._ready.notify()
        except Exception as err:  # surfaced to the main loop
            self.error = err
        finally:
            with self._ready:
                self._ended = True
                self._ready.notify()

    def _analyse(self) -> None:
        try:
            while True:
                with self._ready:
                    while not self._queue and not self._ended:
                        self._ready.wait()
                    if not self._queue:
                        return
                    frame = self._queue.popleft()
                with self._app_lock:
                    self.app.update(frame.image, frame.timestamp)
                    self.analysed += 1
        except Exception as err:
            self.error = err
            self._halt.set()

    @property
    def camera_fps(self) -> float:
        """Frames the camera delivered during its last second."""
        with self._ready:
            if len(self._stamps) < 2:
                return 0.0
            now = self._stamps[-1]
            recent = [t for t in self._stamps if now - t <= 1.0]
        return (len(recent) - 1) / max(now - recent[0], 1e-6) if len(recent) > 1 else 0.0

    @property
    def running(self) -> bool:
        return self._threads[1].is_alive()

    def view(self) -> np.ndarray | None:
        """The newest analysed frame with its overlay, or None if nothing new since last time."""
        if self.error:
            raise self.error
        if self.analysed == self._shown:
            return None
        fps = self.camera_fps
        text = f"camera {fps:.0f} fps"
        if self.dropped:
            text += f"   {self.dropped} frames dropped"
        with self._app_lock:
            self._shown = self.analysed
            self.app.camera_note = (text, GREEN if fps >= 0.95 * self.target_fps else ORANGE)
            return self.app.render()

    def key(self, k: int) -> bool:
        """Pass a key to the app. False means quit."""
        with self._app_lock:
            return self.app.key(k)

    def stop(self) -> None:
        """Stop the camera and let the analysis finish the frames already queued."""
        self._halt.set()
        for t in self._threads:
            t.join(timeout=5)
