"""Save raw frames for debugging / tuning (git-ignored under data/)."""

import time
from pathlib import Path

import cv2
import numpy as np

DEBUG_DIR = Path("data/raw/debug")


def save_frame(image: np.ndarray, folder: Path = DEBUG_DIR) -> Path:
    """Write a lossless PNG with a timestamped name and return its path."""
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
    path = folder / f"frame_{stamp}.png"
    cv2.imwrite(str(path), image)
    return path
