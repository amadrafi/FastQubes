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

from mlcube.capture.recorder import CaptureThread, finish, next_clip_path
from mlcube.capture.video import ClipWriter
from mlcube.capture.webcam import Webcam, camera_arg
from mlcube.viz import GREEN, ORANGE, RED, label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=camera_arg, default=0)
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
                        print(finish(capture.stop_clip()))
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
            if summary := finish(capture.stop_clip()):
                print(summary)
            capture.stop()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
