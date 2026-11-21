"""Classical (no-ML) cube-face detector. Works on stickerless and stickered cubes.

1. Propose face-sized quadrilaterals from colour-aware edges (Canny on each LAB channel).
2. Verify each candidate by warping it flat and checking it splits into 9 internally
   uniform cells (a "grid score"). The largest candidate that passes wins.

A fixed on-screen guide box can be used instead of proposals as a fallback.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

WARP = 300  # side of the rectified face image, px
CELL_PAD = 0.22  # fraction of each cell trimmed before sampling (avoids seams / edges)
CELL_STD_MAX = 14.0  # per-cell LAB std above this = occluded / glare / not a cell
GRID_STD_MAX = 10.0  # median cell std for a candidate to count as a face
MIN_GOOD_CELLS = 7


@dataclass
class FaceSample:
    """Colours read from one rectified face, row-major 3x3."""

    lab: np.ndarray  # (9, 3) median LAB per cell
    std: np.ndarray  # (9,)   mean LAB std per cell
    bgr: np.ndarray  # (9, 3) median BGR per cell (for display)

    @property
    def good(self) -> np.ndarray:
        """(9,) bool – cells uniform enough to trust."""
        return self.std < CELL_STD_MAX

    @property
    def is_face(self) -> bool:
        return self.good.sum() >= MIN_GOOD_CELLS and float(np.median(self.std)) < GRID_STD_MAX


@dataclass
class FaceDetection:
    corners: np.ndarray  # (4, 2) float32: TL, TR, BR, BL in image pixels
    sample: FaceSample


# ---------- candidate face quads ----------
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (assumes the face is roughly upright)."""
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32
    )


def quad_candidates(frame: np.ndarray, max_candidates: int = 12) -> list[np.ndarray]:
    """Roughly square quadrilaterals, largest first."""
    h, w = frame.shape[:2]
    # Colour-aware edges: Canny on each LAB channel, OR-ed together. Grayscale
    # alone misses e.g. a blue face against a dark background (same brightness).
    lab = cv2.cvtColor(cv2.GaussianBlur(frame, (5, 5), 0), cv2.COLOR_BGR2LAB)
    edges = np.zeros((h, w), np.uint8)
    for ch in cv2.split(lab):
        med = np.median(ch)
        edges |= cv2.Canny(ch, int(max(10, 0.5 * med)), int(min(255, max(30, 1.3 * med))))
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)

    out = []
    for c in contours:
        area = cv2.contourArea(c)
        if not (0.02 * h * w < area < 0.6 * h * w):
            continue
        hull = cv2.convexHull(c)
        approx = cv2.approxPolyDP(hull, 0.04 * cv2.arcLength(hull, True), True)
        if len(approx) == 4:
            pts = approx.reshape(4, 2)
        else:  # rounded / clipped corners
            rect = cv2.minAreaRect(hull)
            if cv2.contourArea(hull) / max(1.0, rect[1][0] * rect[1][1]) < 0.9:
                continue
            pts = cv2.boxPoints(rect)
        q = order_corners(pts.astype(np.float32))
        sides = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)
        if sides.min() / sides.max() < 0.7:
            continue
        if (
            (q[:, 0] < 3).any()
            or (q[:, 0] > w - 3).any()
            or (q[:, 1] < 3).any()
            or (q[:, 1] > h - 3).any()
        ):
            continue  # touches frame border
        out.append((area, q))
    out.sort(key=lambda t: -t[0])
    return [q for _, q in out[:max_candidates]]


def guide_box(frame: np.ndarray, fraction: float = 0.45) -> np.ndarray:
    """Fixed centred square the user lines the face up with."""
    h, w = frame.shape[:2]
    s = int(fraction * h)
    x0, y0 = (w - s) // 2, (h - s) // 2
    return np.array([[x0, y0], [x0 + s, y0], [x0 + s, y0 + s], [x0, y0 + s]], np.float32)


# ---------- rectify, sample, verify ----------
def rectify(frame: np.ndarray, corners: np.ndarray, size: int = WARP) -> np.ndarray:
    dst = np.array([[0, 0], [size, 0], [size, size], [0, size]], np.float32)
    m = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(frame, m, (size, size))


def sample_face(frame: np.ndarray, corners: np.ndarray) -> FaceSample:
    face = rectify(frame, corners)
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    cell, pad = WARP // 3, int(WARP // 3 * CELL_PAD)
    labs, stds, bgrs = [], [], []
    for r in range(3):
        for c in range(3):
            ys = slice(r * cell + pad, (r + 1) * cell - pad)
            xs = slice(c * cell + pad, (c + 1) * cell - pad)
            patch = lab[ys, xs].reshape(-1, 3)
            labs.append(np.median(patch, 0))
            stds.append(patch.std(0).mean())
            bgrs.append(np.median(face[ys, xs].reshape(-1, 3), 0))
    return FaceSample(np.array(labs), np.array(stds), np.array(bgrs))


def detect_face(frame: np.ndarray, guide: bool = False) -> FaceDetection | None:
    """Largest candidate whose 9 cells are mostly uniform, or None."""
    candidates = [guide_box(frame)] if guide else quad_candidates(frame)
    for q in candidates:  # sorted largest first
        sample = sample_face(frame, q)
        if sample.is_face:
            return FaceDetection(q, sample)
    return None
