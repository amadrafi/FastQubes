"""A recorded clip played as if it were the camera, so the whole timer app runs without one.

Frames come at the clip's own pace (its sidecar's capture times), each stamped with the clock
time it is due, as a camera stamps its frames; at the end the clip starts again.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from pathlib import Path

from mlcube.capture.video import VideoFile
from mlcube.capture.webcam import Frame


class LoopedClip:
    """``frames()`` like ``Webcam``'s, from ``path``, in real time on ``clock``."""

    def __init__(
        self,
        path: str | Path,
        loop: bool = True,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ):
        self.path, self.loop, self.clock, self.sleep = Path(path), loop, clock, sleep
        with VideoFile(self.path) as video:
            self.fps = video.fps

    def frames(self) -> Iterator[Frame]:
        start, offset, index = self.clock(), 0.0, 0
        while True:
            last = 0.0
            with VideoFile(self.path) as video:
                for frame in video.frames():
                    due = start + offset + frame.timestamp
                    wait = due - self.clock()
                    if wait > 0:
                        self.sleep(wait)
                    yield Frame(frame.image, due, index)
                    index, last = index + 1, frame.timestamp
            if not self.loop or index == 0:
                return
            offset += last + 1 / self.fps
