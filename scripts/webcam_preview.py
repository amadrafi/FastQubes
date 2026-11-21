"""Live webcam preview with FPS overlay. Press q to quit."""

import argparse
import time

import cv2

from mlcube.capture.webcam import Webcam


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    args = parser.parse_args()

    with Webcam(args.camera, args.width, args.height) as cam:
        print("Resolution:", cam.actual_resolution)
        last = time.monotonic()
        fps = 0.0
        for frame in cam.frames():
            now = frame.timestamp
            fps = 0.9 * fps + 0.1 * (1.0 / max(now - last, 1e-6))
            last = now
            cv2.putText(
                frame.image,
                f"{fps:5.1f} FPS",
                (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 255, 0),
                2,
            )
            cv2.imshow("ML-Cube preview", frame.image)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
