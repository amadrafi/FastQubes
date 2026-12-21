"""Record prompted algorithm drills: real clips whose moves are known, for turn tracking.

The preview shows an algorithm; press SPACE, perform it ``reps`` times, press SPACE again.
Each clip is saved as data/raw/<session>/drill_<name>_<n>.mp4 with a sidecar holding the
algorithm, the reps and where the camera is (``--view``: facing = webcam on the monitor
looking at you, behind = over your shoulder, top_down = above the cube), which
``mlcube.data.turn_sequences.load_drill`` expands into the expected move sequence. The cube
need not start solved, but hold it still at the start and end, and do exactly the reps shown:
a slip makes the clip's ground truth wrong, so stop and record it again.

    python scripts/record_drills.py --camera 1 --view overhead --reps 6

Keys: SPACE start / stop | n / p next / previous drill | + / - reps | v view | q quit
"""

import argparse
import time
from pathlib import Path

import cv2

from mlcube.capture.recorder import CaptureThread, finish
from mlcube.capture.video import ClipWriter
from mlcube.capture.webcam import Webcam, camera_arg
from mlcube.data.algorithms import DRILLS, VIEWS
from mlcube.data.turn_sequences import DrillMenu, drill_clip_path
from mlcube.viz import CYAN, GREEN, ORANGE, RED, WHITE, label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=camera_arg, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--session", default=time.strftime("%Y%m%d"))
    parser.add_argument("--view", default="overhead", choices=VIEWS)
    parser.add_argument("--reps", type=int, default=6, help="6 returns every drill to its start")
    parser.add_argument("--drill", default="sexy", choices=list(DRILLS))
    args = parser.parse_args()

    folder = Path("data/raw") / args.session
    menu = DrillMenu(args.drill, args.reps, args.view)
    started, recording_meta = 0.0, None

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
                shown = recording_meta or menu.meta()
                if recording:
                    text = f"REC drill {shown['drill_name']}  {frame.timestamp - started:5.1f}s"
                    y = label(view, text, (10, 10), RED, 0.7, 2)
                else:
                    y = label(view, f"ready - drill {menu.name}", (10, 10), GREEN, 0.7, 2)
                y = label(view, shown["drill"], (10, y + 8), CYAN, 1.2, 2)
                y = label(view, f"x {shown['reps']}   camera: {shown['view']}", (10, y + 4),
                          WHITE, 0.7, 2)  # fmt: skip
                fps = capture.fps
                label(view, f"{w}x{h}  {fps:.0f} fps", (10, y + 4),
                      GREEN if fps >= 0.95 * args.fps else ORANGE, 0.5)  # fmt: skip
                label(view, "SPACE start/stop | n/p drill | +/- reps | v view | q quit",
                      (10, view.shape[0] - 34), scale=0.5)  # fmt: skip
                cv2.imshow("ML-Cube - drills", view)

                key = cv2.waitKey(30) & 0xFF  # preview at ~30 Hz; capture is unaffected
                if key == ord(" "):
                    if recording:
                        print(finish(capture.stop_clip()))
                        recording_meta = None
                    else:
                        recording_meta = menu.meta(width=w, height=h, requested_fps=args.fps)
                        path = drill_clip_path(folder, menu.name)
                        capture.start_clip(ClipWriter(path, args.fps, recording_meta))
                        started = frame.timestamp
                elif key == ord("q"):
                    break
                elif not recording:
                    menu.key(key)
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
