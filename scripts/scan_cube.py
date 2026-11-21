"""Phase 1: scan a cube from the webcam and reconstruct its full legal state.

Works with stickerless and stickered cubes. Faces are found automatically
(press g for a fixed guide box instead). Occluded or skipped stickers are
inferred from piece constraints.

Keys: SPACE capture face | s skip face (inferred) | g guide box | r reset | q quit
"""

import argparse

import cv2
import numpy as np

from mlcube.capture.webcam import Webcam
from mlcube.detection.face import detect_face, guide_box
from mlcube.state.cube import facelet_name
from mlcube.state.scanner import FaceScanner

GREEN, ORANGE, WHITE, RED = (0, 255, 0), (0, 165, 255), (255, 255, 255), (0, 0, 255)


def draw_preview(img, bgrs, good, origin=(10, 10), size=24):
    for i, col in enumerate(bgrs):
        r, c = divmod(i, 3)
        x, y = origin[0] + c * size, origin[1] + r * size
        cv2.rectangle(img, (x, y), (x + size - 2, y + size - 2), tuple(int(v) for v in col), -1)
        if not good[i]:
            cv2.line(img, (x, y), (x + size - 2, y + size - 2), RED, 2)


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
    args = parser.parse_args()

    scanner = FaceScanner()
    guide = False

    with Webcam(args.camera, args.width, args.height) as cam:
        for frame in cam.frames():
            display = frame.image.copy()
            det = detect_face(frame.image, guide)
            scanner.update(det)

            if guide:
                cv2.polylines(display, [guide_box(frame.image).astype(np.int32)], True, WHITE, 1)
            if det:
                cv2.polylines(display, [det.corners.astype(np.int32)], True, GREEN, 3)
                draw_preview(display, det.sample.bgr, det.sample.good)

            stable = scanner.stable
            status = (
                f"{len(scanner.lab)}/6  {'STABLE' if stable else 'searching'}"
                f"  [{'guide' if guide else 'auto'}]"
            )
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(display, scanner.hint, (10, 110), font, 0.7, WHITE, 2)
            cv2.putText(display, status, (10, 140), font, 0.7, GREEN if stable else ORANGE, 2)
            cv2.imshow("ML-Cube - Phase 1 scan", display)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("g"):
                guide = not guide
                scanner.history.clear()
            elif key == ord("r"):
                scanner.reset()
                print("Reset.")
            elif key in (ord(" "), ord("s")):
                face = scanner.next_face
                if key == ord(" ") and scanner.capture():
                    print(f"Captured {face} ({(~scanner.seen[face]).sum()} stickers occluded)")
                elif key == ord("s") and scanner.skip():
                    print(f"Skipped {face} - will be inferred")
                else:
                    continue
                if scanner.done:
                    report(scanner.result())

    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
