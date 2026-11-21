"""Live cube detection overlay.

Keys: d toggle debug view | p save the current frame to data/raw/debug/ | q quit
"""

import argparse
import time
from pathlib import Path

import cv2

from mlcube.capture.snapshots import save_frame
from mlcube.capture.webcam import Webcam
from mlcube.detection.cube import CubeDetector, CubeTracker
from mlcube.viz import GREEN, ORANGE, draw_cube, draw_debug, label


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--debug", action="store_true", help="start with the debug view on")
    parser.add_argument("--model", type=Path, help="Core ML package: use the learned detector")
    args = parser.parse_args()

    if args.model:
        from mlcube.detection.learned import LearnedCubeDetector

        detector = LearnedCubeDetector(args.model)
    else:
        detector = CubeDetector()
    tracker = CubeTracker()
    debug = args.debug and not args.model  # the debug view shows classical internals
    fps, last = 0.0, time.monotonic()

    with Webcam(args.camera, args.width, args.height) as cam:
        for frame in cam.frames():
            img = frame.image
            display = img.copy()

            t0 = time.perf_counter()
            cube = tracker.update(detector.detect(img))
            ms = (time.perf_counter() - t0) * 1000

            if debug and not args.model:
                draw_debug(display, detector)
            if cube is not None:
                draw_cube(display, cube, lost=tracker.lost_frames > 0)

            now = frame.timestamp
            fps = 0.9 * fps + 0.1 / max(now - last, 1e-6)
            last = now
            status = f"CUBE {cube.score:.2f}" if cube else "no cube"
            y = label(display, status, (10, 10), GREEN if cube else ORANGE, 0.8, 2)
            label(display, f"{fps:4.1f} FPS  detect {ms:4.1f} ms", (10, y + 4), scale=0.5)
            keys = "d debug | p save frame | q quit"
            label(display, keys, (10, display.shape[0] - 34), scale=0.5)
            cv2.imshow("ML-Cube - cube detection", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("d") and not args.model:
                debug = not debug
            if key == ord("p"):
                print("saved", save_frame(img))

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
