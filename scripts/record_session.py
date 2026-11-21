"""Record evaluation / training clips from the camera at full rate.

Each clip is saved as data/raw/<session>/<tag>_<n>.mp4 with a .json sidecar of per-frame
timestamps. The tag says what the clip shows (near, far, hands, slow_turns, fast_turns ...)
and is used to group results in scripts/evaluate.py.

Keys: SPACE start / stop a clip | t type a new tag in the terminal | q quit
"""

import argparse
import threading
import time
from collections import deque
from pathlib import Path

import cv2

from mlcube.capture.video import ClipWriter
from mlcube.capture.webcam import Frame, Webcam
from mlcube.viz import GREEN, ORANGE, RED, label


def next_clip_path(folder: Path, tag: str) -> Path:
    n = len(list(folder.glob(f"{tag}_*.mp4")))
    return folder / f"{tag}_{n:02d}.mp4"


class CaptureThread(threading.Thread):
    """Reads the camera as fast as it delivers and feeds the clip writer.

    Capture runs apart from the preview window, so drawing and key polling can never
    delay a frame.
    """

    def __init__(self, cam: Webcam):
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


def finish(writer: ClipWriter | None) -> None:
    if writer is None:
        return
    path = writer.close()
    ts = writer.timestamps
    rate = (len(ts) - 1) / max(ts[-1] - ts[0], 1e-9) if len(ts) > 1 else 0.0
    print(f"saved {path}  ({len(ts)} frames, {rate:.1f} fps, {writer.dropped} dropped by writer)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--session", default=time.strftime("%Y%m%d"))
    parser.add_argument("--tag", default="clip", help="what the next clip shows")
    args = parser.parse_args()

    folder = Path("data/raw") / args.session
    tag = args.tag
    started = 0.0

    with Webcam(args.camera, args.width, args.height, args.fps) as cam:
        w, h = cam.actual_resolution
        print(f"Camera {args.camera}: {w}x{h}, requested {args.fps} fps")
        capture = CaptureThread(cam)
        capture.start()
        try:
            while capture.is_alive() or capture.latest is None:
                if capture.error:
                    raise capture.error
                frame = capture.latest
                if frame is None:  # camera still warming up
                    time.sleep(0.02)
                    continue

                view = cv2.resize(frame.image, None, fx=0.5, fy=0.5)
                recording = capture.writer is not None
                if recording:
                    text = f"REC {tag}  {frame.timestamp - started:5.1f}s"
                    y = label(view, text, (10, 10), RED, 0.7, 2)
                else:
                    y = label(view, f"ready - next clip: {tag}", (10, 10), GREEN, 0.7, 2)
                fps = capture.fps
                label(view, f"{w}x{h}  {fps:.0f} fps", (10, y + 4),
                      GREEN if fps >= 0.95 * args.fps else ORANGE, 0.5)  # fmt: skip
                label(view, "SPACE start/stop | t new tag | q quit",
                      (10, view.shape[0] - 34), scale=0.5)  # fmt: skip
                cv2.imshow("ML-Cube - record", view)

                key = cv2.waitKey(30) & 0xFF  # preview at ~30 Hz; capture is unaffected
                if key == ord(" "):
                    if recording:
                        finish(capture.stop_clip())
                    else:
                        meta = {"tag": tag, "width": w, "height": h, "requested_fps": args.fps}
                        capture.start_clip(ClipWriter(next_clip_path(folder, tag), args.fps, meta))
                        started = frame.timestamp
                elif key == ord("t") and not recording:
                    tag = input("tag for next clips: ").strip() or tag
                elif key == ord("q"):
                    break
        except KeyboardInterrupt:
            pass  # Ctrl+C: still finalise the clip below
        finally:
            # An unfinalised .mp4 is unreadable, so always close the clip.
            finish(capture.stop_clip())
            capture.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
