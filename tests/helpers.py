"""Synthetic data for tests."""

import cv2
import numpy as np

from mlcube.state.cube import FACES, SOLVED, apply_sequence

# Approximate OpenCV-LAB (0..255) colour of each face (U white, R red, F green,
# D yellow, L orange, B blue).
FACE_LAB = {
    "U": (250, 128, 128),
    "R": (130, 185, 165),
    "F": (150, 80, 165),
    "D": (230, 115, 205),
    "L": (175, 160, 190),
    "B": (90, 150, 75),
}
FACE_BGR = {
    "U": (240, 240, 240),
    "R": (40, 30, 200),
    "F": (60, 170, 30),
    "D": (30, 220, 240),
    "L": (20, 120, 250),
    "B": (180, 70, 20),
}

SCRAMBLE = "D2 R' F2 U B2 L' U2 F' R D' B L2 U' F R2"


def scrambled(moves: str = SCRAMBLE) -> str:
    return apply_sequence(SOLVED, moves)


def state_to_lab(state: str, noise: float = 0.0, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    lab = np.array([FACE_LAB[c] for c in state], float)
    return lab + rng.normal(0, noise, lab.shape)


def render_face(
    colours: str,
    size: tuple[int, int] = (720, 1280),
    face_px: int = 300,
    skew: float = 0.08,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw a stickerless 3x3 face on a noisy grey background, slightly in perspective.

    Returns (image BGR, true corners TL, TR, BR, BL).
    """
    rng = np.random.default_rng(seed)
    h, w = size
    flat = np.zeros((face_px, face_px, 3), np.uint8)
    cell = face_px // 3
    for i, c in enumerate(colours):
        r, col = divmod(i, 3)
        flat[r * cell : (r + 1) * cell, col * cell : (col + 1) * cell] = FACE_BGR[c]

    cx, cy, s = w / 2, h / 2, face_px / 2
    d = skew * face_px
    dst = np.array(
        [[cx - s + d, cy - s], [cx + s, cy - s + d], [cx + s - d, cy + s], [cx - s, cy + s - d]],
        np.float32,
    )
    src = np.array([[0, 0], [face_px, 0], [face_px, face_px], [0, face_px]], np.float32)
    m = cv2.getPerspectiveTransform(src, dst)

    bg = np.clip(rng.normal(90, 6, (h, w, 3)), 0, 255).astype(np.uint8)
    warped = cv2.warpPerspective(flat, m, (w, h))
    mask = cv2.warpPerspective(np.full((face_px, face_px), 255, np.uint8), m, (w, h))
    img = np.where(mask[..., None] > 127, warped, bg)
    return img, dst


def face_strings(state: str) -> dict[str, str]:
    return {f: state[9 * i : 9 * i + 9] for i, f in enumerate(FACES)}
