"""Cube geometry shared by labelling, pose estimation and facelet sampling.

Body frame: x = right, y = up, z = front in piece units, so the cube spans -1.5..1.5 and
matches ``mlcube.state.cube``. Camera frame: OpenCV (x right, y down, z forward).
A pose (R, t) maps body points to camera points: ``p_cam = R @ p_body + t``.

A cube's outline looks identical under its 24 rotations, so "which corner is corner 0"
cannot be read from shape alone. ``canonical_rotation`` picks one of the 24 equivalent
poses by a rule that depends only on geometry (the one whose body axes are closest to the
camera axes). Keypoint labels use that pose; colours decide the true orientation later.
"""

from __future__ import annotations

from itertools import permutations, product

import numpy as np

HALF = 1.5
CORNERS = np.array(
    [[x, y, z] for x in (-HALF, HALF) for y in (-HALF, HALF) for z in (-HALF, HALF)], float
)


def _cube_rotations() -> np.ndarray:
    mats = []
    for perm in permutations(range(3)):
        for signs in product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for row, (col, sign) in enumerate(zip(perm, signs, strict=True)):
                m[row, col] = sign
            if np.linalg.det(m) > 0:
                mats.append(m)
    return np.array(mats)


CUBE_ROTATIONS = _cube_rotations()  # (24, 3, 3) proper rotations mapping the cube to itself


def canonical_rotation(R: np.ndarray) -> tuple[np.ndarray, int]:
    """The pose equivalent to ``R`` (as ``R @ g``) closest to the camera axes.

    Returns (canonical R, index of g in ``CUBE_ROTATIONS``).
    """
    traces = np.einsum("ij,nji->n", R, CUBE_ROTATIONS)  # trace(R @ g)
    k = int(np.argmax(traces))
    return R @ CUBE_ROTATIONS[k], k


def project(points: np.ndarray, R: np.ndarray, t: np.ndarray, K) -> np.ndarray:
    """Project body-frame points to pixels. ``K`` is (fx, fy, cx, cy)."""
    cam = points @ np.asarray(R).T + np.asarray(t)
    fx, fy, cx, cy = K
    return np.column_stack([fx * cam[:, 0] / cam[:, 2] + cx, fy * cam[:, 1] / cam[:, 2] + cy])


def canonical_corners(R: np.ndarray, t: np.ndarray, K) -> np.ndarray:
    """(8, 2) pixel positions of the cube corners in canonical order."""
    return project(CORNERS, canonical_rotation(np.asarray(R))[0], t, K)
