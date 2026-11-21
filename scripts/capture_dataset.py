"""Capture webcam frames for the training dataset.

SPACE saves the current frame, a toggles auto-capture (every N frames), q quits.
"""

import argparse
from pathlib import Path

import cv2

from mlcube.capture.webcam import Webcam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--every", type=int, default=15, help="auto-capture interval in frames")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    saved = len(list(args.out.glob("*.jpg")))
    auto = False

    with Webcam(args.camera) as cam:
        for frame in cam.frames():
            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("a"):
                auto = not auto
            if key == ord(" ") or (auto and frame.index % args.every == 0):
                cv2.imwrite(str(args.out / f"frame_{saved:06d}.jpg"), frame.image)
                saved += 1

            preview = frame.image.copy()
            status = f"saved: {saved}  auto: {'ON' if auto else 'off'}"
            cv2.putText(preview, status, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0), 2)
            cv2.imshow("ML-Cube capture", preview)

    cv2.destroyAllWindows()
    print(f"{saved} frames in {args.out}")


if __name__ == "__main__":
    main()
