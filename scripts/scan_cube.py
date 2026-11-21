"""Phase 1: scan a cube from the webcam and reconstruct its full legal state.

Works with stickerless and stickered cubes. The whole cube is tracked with an
overlay; the face pointing at the camera is located inside it and checked for a
3x3 grid. Occluded or skipped stickers are inferred from piece constraints.

Keys: SPACE capture face | s skip face (inferred) | g guide box | d debug view
      p save frame to data/raw/debug/ | r reset | q quit
"""

import argparse

import cv2
import numpy as np

from mlcube.capture.snapshots import save_frame
from mlcube.capture.webcam import Webcam
from mlcube.detection.cube import CubeDetector, CubeTracker
from mlcube.detection.face import candidates_for, detect_face, evaluate, guide_box
from mlcube.state.cube import facelet_name
from mlcube.state.scanner import FaceScanner
from mlcube.viz import (
    GREEN,
    ORANGE,
    WHITE,
    draw_cube,
    draw_debug,
    draw_face,
    draw_face_preview,
    label,
)


def report(res: dict) -> None:
    print("\nRaw readings :", res["raw"])
    print("Legal state  :", res["state"])
    if res["filled"]:
        print(f"Inferred {len(res['filled'])} unseen stickers from piece constraints")
    if res["corrected"]:
        print("Corrected    :", ", ".join(facelet_name(i) for i in res["corrected"]))
    if res["uncertain"]:
        names = ", ".join(facelet_name(i) for i in res["uncertain"])
        print("Double-check :", names, "(rescan these faces if the solve fails)")
    try:
        import kociemba

        print("Solution     :", kociemba.solve(res["state"]))
    except ImportError:
        print('(pip install -e ".[solver]" for a solution)')
    except ValueError as e:
        print("Solver rejected state:", e)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--debug", action="store_true", help="start with the debug view on")
    args = parser.parse_args()

    scanner = FaceScanner()
    detector, tracker = CubeDetector(), CubeTracker()
    guide, debug = False, args.debug

    with Webcam(args.camera, args.width, args.height) as cam:
        for frame in cam.frames():
            img = frame.image
            display = img.copy()

            cube = tracker.update(detector.detect(img))
            face = detect_face(img, guide, cube)
            scanner.update(face)

            if debug:
                draw_debug(display, detector, evaluate(img, candidates_for(img, guide, cube)))
            if guide:
                cv2.polylines(display, [guide_box(img).astype(np.int32)], True, WHITE, 1)
            if cube is not None:
                draw_cube(display, cube, lost=tracker.lost_frames > 0)
            if face is not None:
                draw_face(display, face)
                draw_face_preview(display, face)

            stable = scanner.stable
            if face:
                state_txt, col = ("STABLE - press SPACE" if stable else "face found"), GREEN
            elif cube:
                state_txt, col = "cube found - hold one face flat to camera", ORANGE
            else:
                state_txt, col = "searching for cube", ORANGE
            y = label(display, scanner.hint, (10, 90), WHITE, 0.6, 2)
            mode = "guide" if guide else "auto"
            label(display, f"{len(scanner.lab)}/6 captured  |  {state_txt}  [{mode}]",
                  (10, y + 4), GREEN if stable else col, 0.6, 2)  # fmt: skip
            label(display, "SPACE capture | s skip | g guide | d debug | p save | r reset | q quit",
                  (10, display.shape[0] - 34), scale=0.5)  # fmt: skip
            cv2.imshow("ML-Cube - Phase 1 scan", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("g"):
                guide = not guide
                scanner.history.clear()
            elif key == ord("d"):
                debug = not debug
            elif key == ord("p"):
                print("saved", save_frame(img))
            elif key == ord("r"):
                scanner.reset()
                print("Reset.")
            elif key in (ord(" "), ord("s")):
                name = scanner.next_face
                if key == ord(" ") and scanner.capture():
                    print(f"Captured {name} ({(~scanner.seen[name]).sum()} stickers occluded)")
                elif key == ord("s") and scanner.skip():
                    print(f"Skipped {name} - will be inferred")
                else:
                    continue
                if scanner.done:
                    report(scanner.result())

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
