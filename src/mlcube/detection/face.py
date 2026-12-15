"""Classical (no-ML) cube-face detector. Works on stickerless and stickered cubes.

1. Propose face-sized quadrilaterals from colour-aware edges (Canny on each LAB channel).
2. Verify each candidate by warping it flat and checking it splits into 9 internally
   uniform cells (a "grid score"). The largest candidate that passes wins.

When a whole-cube detection is available, proposals are searched inside the cube's
region (less background clutter) and the cube's own outline is added as a candidate,
which is what a face held flat to the camera looks like.

A fixed on-screen guide box can be used instead of proposals as a fallback.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from mlcube.detection.cube import CubeDetection

WARP = 300  # side of the rectified face image, px
CELL_PAD = 0.25  # fraction of each cell trimmed before sampling (avoids seams / edges)
CELL_STD_MAX = 18.0  # per-cell LAB std above this = occluded / glare / not a cell
GRID_STD_MAX = 12.0  # median cell std for a candidate to count as a face
MIN_GOOD_CELLS = 6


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
        return not self.reject_reason

    @property
    def reject_reason(self) -> str:
        """Empty if this looks like a face, else a short reason (for debug overlays)."""
        n_good = int(self.good.sum())
        if n_good < MIN_GOOD_CELLS:
            return f"{n_good}/9 cells uniform"
        med = float(np.median(self.std))
        if med >= GRID_STD_MAX:
            return f"median std {med:.0f}"
        if _distinct_colours(self.lab) < 2 and not _looks_uniform_face(self.lab):
            return "no colour contrast"
        return ""


@dataclass
class FaceDetection:
    corners: np.ndarray  # (4, 2) float32: TL, TR, BR, BL in image pixels
    sample: FaceSample


def _distinct_colours(lab: np.ndarray, tol: float = 20.0) -> int:
    """Rough count of distinct colours among 9 cells."""
    reps: list[np.ndarray] = []
    for c in lab:
        if all(np.linalg.norm(c - r) > tol for r in reps):
            reps.append(c)
    return len(reps)


def _looks_uniform_face(lab: np.ndarray) -> bool:
    """A solved face: all cells the same, saturated or bright (not a grey wall / shadow)."""
    a, b = lab[:, 1] - 128, lab[:, 2] - 128
    chroma = float(np.median(np.hypot(a, b)))
    return chroma > 25 or float(np.median(lab[:, 0])) > 200


# ---------- candidate face quads ----------
def order_corners(pts: np.ndarray) -> np.ndarray:
    """Order 4 points as TL, TR, BR, BL (assumes the face is roughly upright)."""
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array(
        [pts[s.argmin()], pts[d.argmin()], pts[s.argmax()], pts[d.argmax()]], np.float32
    )


def quad_candidates(
    frame: np.ndarray, max_candidates: int = 12, min_area: float = 0.02
) -> list[np.ndarray]:
    """Roughly square quadrilaterals, largest first. ``min_area`` is a fraction of the frame."""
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
        if not (min_area * h * w < area < 0.9 * h * w):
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


def _centre_ring(cell: int) -> list[tuple[slice, slice]]:
    """Four bands just inside the centre cell's sides, clear of the logo printed on most
    centre caps and of the cell's corners (seams). Slices of the rectified face."""
    a, b, lo, hi = (cell + int(cell * f) for f in (0.08, 0.24, 0.3, 0.7))
    a2, b2 = 3 * cell - b, 3 * cell - a  # same depth from the far side
    return [
        (slice(a, b), slice(lo, hi)),
        (slice(a2, b2), slice(lo, hi)),
        (slice(lo, hi), slice(a, b)),
        (slice(lo, hi), slice(a2, b2)),
    ]


def sample_face(frame: np.ndarray, corners: np.ndarray, centre_ring: bool = False) -> FaceSample:
    """Median colour per cell. ``centre_ring`` samples the centre cell around its middle
    instead of at it, so a logo on the centre cap does not make it look non-uniform."""
    face = rectify(frame, corners)
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    cell, pad = WARP // 3, int(WARP // 3 * CELL_PAD)
    labs, stds, bgrs = [], [], []
    for r in range(3):
        for c in range(3):
            if centre_ring and (r, c) == (1, 1):
                bands = _centre_ring(cell)
            else:
                ys = slice(r * cell + pad, (r + 1) * cell - pad)
                bands = [(ys, slice(c * cell + pad, (c + 1) * cell - pad))]
            patch = np.vstack([lab[ys, xs].reshape(-1, 3) for ys, xs in bands])
            labs.append(np.median(patch, 0))
            stds.append(patch.std(0).mean())
            bgr = np.vstack([face[ys, xs].reshape(-1, 3) for ys, xs in bands])
            bgrs.append(np.median(bgr, 0))
    return FaceSample(np.array(labs), np.array(stds), np.array(bgrs))


def candidates_for(
    frame: np.ndarray, guide: bool = False, cube: CubeDetection | None = None
) -> list[np.ndarray]:
    """Face candidates, most promising first."""
    if guide:
        return [guide_box(frame)]
    if cube is None:
        return quad_candidates(frame)
    # Search inside the cube region (with margin), then fall back to its outline.
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = cube.box
    m = int(0.15 * max(x2 - x1, y2 - y1))
    x1, y1, x2, y2 = max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)
    roi = frame[y1:y2, x1:x2]
    cands = [q + np.float32([x1, y1]) for q in quad_candidates(roi, min_area=0.08)]
    cands.append(cube.face_quad())
    return cands


def evaluate(frame: np.ndarray, candidates: list[np.ndarray]) -> list[FaceDetection]:
    """Sample every candidate (used for debug overlays)."""
    return [FaceDetection(q, sample_face(frame, q)) for q in candidates]


def detect_face(
    frame: np.ndarray, guide: bool = False, cube: CubeDetection | None = None
) -> FaceDetection | None:
    """First (largest) candidate whose 9 cells are mostly uniform, or None."""
    for q in candidates_for(frame, guide, cube):
        sample = sample_face(frame, q)
        if sample.is_face:
            return FaceDetection(q, sample)
    return None
