"""Record evaluation / training clips from the camera at full rate.

Each clip is saved as data/raw/<session>/<tag>_<n>.mp4 with a .json sidecar of per-frame
timestamps. The tag says what the clip shows (near, far, hands, slow_turns, fast_turns ...)
and is used to group results in scripts/evaluate.py.

Keys: SPACE start / stop a clip | t type a new tag in the terminal | q quit
"""

import argparse
import time
from pathlib import Path

import cv2

from mlcube.capture.video import ClipWriter
from mlcube.capture.webcam import Webcam
from mlcube.viz import GREEN, ORANGE, RED, label


def next_clip_path(folder: Path, tag: str) -> Path:
    n = len(list(folder.glob(f"{tag}_*.mp4")))
    return folder / f"{tag}_{n:02d}.mp4"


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
    writer: ClipWriter | None = None
    started = 0.0
    fps, last = 0.0, time.monotonic()

    try:
        with Webcam(args.camera, args.width, args.height, args.fps) as cam:
            w, h = cam.actual_resolution
            print(f"Camera {args.camera}: {w}x{h}, requested {args.fps} fps")
            for frame in cam.frames():
                if writer is not None:
                    writer.write(frame.image, frame.timestamp)

                fps = 0.9 * fps + 0.1 / max(frame.timestamp - last, 1e-6)
                last = frame.timestamp

                # Preview at half size every other frame: drawing must not slow capture.
                if frame.index % 2 == 0:
                    view = cv2.resize(frame.image, None, fx=0.5, fy=0.5)
                    if writer is not None:
                        text = f"REC {tag}  {frame.timestamp - started:5.1f}s"
                        y = label(view, text, (10, 10), RED, 0.7, 2)
                    else:
                        y = label(view, f"ready - next clip: {tag}", (10, 10), GREEN, 0.7, 2)
                    label(view, f"{w}x{h}  {fps:4.1f} fps", (10, y + 4),
                          GREEN if fps > 0.9 * args.fps else ORANGE, 0.5)  # fmt: skip
                    label(view, "SPACE start/stop | t new tag | q quit",
                          (10, view.shape[0] - 34), scale=0.5)  # fmt: skip
                    cv2.imshow("ML-Cube - record", view)

                key = cv2.waitKey(1) & 0xFF
                if key == ord(" "):
                    if writer is None:
                        meta = {"tag": tag, "width": w, "height": h, "requested_fps": args.fps}
                        writer = ClipWriter(next_clip_path(folder, tag), args.fps, meta)
                        started = frame.timestamp
                    else:
                        path = writer.close()
                        print(f"saved {path}  ({len(writer.timestamps)} frames, "
                              f"{writer.dropped} dropped by writer)")  # fmt: skip
                        writer = None
                elif key == ord("t") and writer is None:
                    tag = input("tag for next clips: ").strip() or tag
                elif key == ord("q"):
                    break
    except KeyboardInterrupt:
        pass  # Ctrl+C: still finalise the clip below
    finally:
        # An unfinalised .mp4 is unreadable, so always close the clip.
        if writer is not None:
            print("saved", writer.close())
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
