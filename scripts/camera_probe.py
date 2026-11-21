"""List cameras and measure the frame rate each one really delivers.

    python scripts/camera_probe.py --width 1920 --height 1080 --fps 60

No frames are saved or shown.
"""

import argparse
import re
import shutil
import subprocess
import time

import cv2


def device_names() -> dict[int, str]:
    """Camera names by index (same order OpenCV uses), if ffmpeg is installed."""
    if not shutil.which("ffmpeg"):
        return {}
    cmd = ["ffmpeg", "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
    out = subprocess.run(cmd, capture_output=True, text=True).stderr
    video = out.split("AVFoundation audio devices")[0]
    return {int(i): name for i, name in re.findall(r"\[(\d+)\] (.+)", video)}


def probe(index: int, width: int, height: int, fps: int, seconds: float) -> str | None:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if not cap.isOpened():
        return None
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    for _ in range(10):  # let exposure / rate settle
        cap.read()
    n, t0 = 0, time.monotonic()
    while time.monotonic() - t0 < seconds:
        ok, frame = cap.read()
        if not ok:
            break
        n += 1
    elapsed = time.monotonic() - t0
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    return f"camera {index}: {w}x{h}  measured {n / elapsed:5.1f} fps (asked {fps})"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60)
    parser.add_argument("--seconds", type=float, default=3.0)
    parser.add_argument("--max-index", type=int, default=3)
    args = parser.parse_args()
    names = device_names()
    for i in range(args.max_index + 1):
        if names and i not in names:
            continue
        line = probe(i, args.width, args.height, args.fps, args.seconds)
        if line:
            print(line, f" [{names[i]}]" if i in names else "")


if __name__ == "__main__":
    main()
