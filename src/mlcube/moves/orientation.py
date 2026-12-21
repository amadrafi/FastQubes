"""How the whole cube is held, frame by frame: from network numbers to x, y, z rotations.

A cube looks the same in 24 orientations, so a network cannot be asked for "the" rotation: near
the boundary between two look-alikes the target would jump. ``encode`` gives numbers that are
the same for all 24 and change smoothly: the sum over the cube's three axes r of r x r x r x r,
as its 15 distinct products. It is the 3D version of the 4-times-the-angle trick that
``turn_model`` uses for a layer. ``decode`` finds the rotation whose numbers fit best.

``OrientationTracker`` then follows the cube through time. Between frames it turns by far less
than 45 degrees, so the nearest look-alike is the right one, and the cube's faces keep their
identity however far it is tilted. A whole-cube rotation is reported once the cube has settled
about a quarter turn away from how it was held.

``R`` maps body axes to camera axes (x right, y down, z away), as in ``mlcube.geometry``.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass

import numpy as np

from mlcube.geometry import CUBE_ROTATIONS, canonical_rotation

_EXP = np.array([e for e in itertools.product(range(5), repeat=3) if sum(e) == 4])  # (15, 3)
N_POSE = len(_EXP)
# Weighted so that the plain dot product of two encodings does not depend on the camera axes.
_W = np.sqrt([24 / math.prod(math.factorial(k) for k in e) for e in _EXP])


def encode(R: np.ndarray) -> np.ndarray:
    """(..., 3, 3) rotations (or reflections) -> (..., 15) numbers, equal for look-alikes."""
    R = np.asarray(R, float)
    powers = np.stack([R**k for k in range(5)], -1)  # (..., camera axis, body axis, power)
    terms = (
        powers[..., 0, :, :][..., _EXP[:, 0]]
        * powers[..., 1, :, :][..., _EXP[:, 1]]
        * powers[..., 2, :, :][..., _EXP[:, 2]]
    )
    return terms.sum(-2) * _W


def rotation_vector(w) -> np.ndarray:
    """Right-handed rotation matrix by ``|w|`` radians about ``w``."""
    w = np.asarray(w, float)
    a = float(np.linalg.norm(w))
    if a < 1e-12:
        return np.eye(3)
    k = w / a
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * kx + (1 - math.cos(a)) * kx @ kx


def angle_between(A: np.ndarray, B: np.ndarray) -> float:
    """Angle in radians of the rotation from A to B."""
    return float(np.arccos(np.clip((np.trace(A.T @ B) - 1) / 2, -1, 1)))


def _grid(n: int = 6000) -> np.ndarray:
    """Rotations covering every distinguishable orientation about 6 degrees apart."""
    rng = np.random.default_rng(0)
    q = rng.normal(size=(n, 4))
    w, x, y, z = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                  [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                  [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])  # fmt: skip
    return R.transpose(2, 0, 1)


_GRID: tuple[np.ndarray, np.ndarray] | None = None


def decode(v: np.ndarray, steps: int = 6) -> tuple[np.ndarray, float]:
    """Best-fitting rotation (the look-alike nearest the camera axes) and the misfit: the
    distance between ``v`` and that rotation's encoding (0: exact; two unrelated orientations
    are about 1 apart)."""
    global _GRID
    if _GRID is None:
        R = _grid()
        _GRID = (R, encode(R))
    v = np.asarray(v, float)
    R = _GRID[0][int(np.argmin(((_GRID[1] - v) ** 2).sum(1)))]
    eps = 1e-4
    for _ in range(steps):  # Gauss-Newton over small rotations
        err = v - encode(R)
        J = np.stack([(encode(rotation_vector(eps * e) @ R) - encode(R)) / eps for e in np.eye(3)])
        step = np.linalg.lstsq(J.T, err, rcond=None)[0]
        R = rotation_vector(step * min(1.0, 0.2 / max(np.linalg.norm(step), 1e-9))) @ R
    return canonical_rotation(R)[0], float(np.linalg.norm(v - encode(R)))


def ray_rotation(x: float, y: float, focal: float, width: int, height: int) -> np.ndarray:
    """Rotation taking the camera's viewing direction to the ray through pixel (x, y).

    A crop shows the cube as if the camera looked straight at it, so a network sees
    ``ray_rotation(...).T @ R``; multiply its answer by this to get back to camera axes."""
    d = np.array([x - width / 2, y - height / 2, focal])
    d /= np.linalg.norm(d)
    axis = np.cross([0, 0, 1.0], d)
    s = float(np.linalg.norm(axis))
    return np.eye(3) if s < 1e-9 else rotation_vector(axis / s * math.atan2(s, d[2]))


@dataclass(frozen=True)
class CubeRotation:
    """The whole cube turned: ``quarter_turns`` about a hold axis (see ``OrientationTracker``)."""

    axis: int  # 0, 1, 2
    quarter_turns: int  # signed, right-handed about +axis: -1, 1 or 2
    start: float  # seconds
    end: float


class OrientationTracker:
    """Follows the cube's orientation and reports whole-cube quarter turns.

    The first settled frames define the *hold*: how the solver holds the cube, with whatever
    tilt. Hold axes are the cube's own axes at that moment, named after the camera axis each is
    nearest. ``offset`` says which of the 24 orientations the cube is in relative to the hold.
    It changes only when the cube is settled more than ``switch_deg`` from the current one, so
    tilting the cube to do a B turn is not a rotation.
    """

    def __init__(
        self,
        switch_deg: float = 60.0,
        settle_deg: float = 4.0,
        settle_frames: int = 4,
        max_misfit: float = 0.35,
    ):
        self.switch, self.settle = math.radians(switch_deg), math.radians(settle_deg)
        self.settle_frames, self.max_misfit = settle_frames, max_misfit
        self.reset()

    def reset(self) -> None:
        self.R: np.ndarray | None = None  # current orientation, identity-preserving
        self.hold: np.ndarray | None = None  # orientation at rest when tracking began
        self.offset = np.eye(3)  # cube rotation: body axes now = hold axes @ offset
        self._recent: list[tuple[float, np.ndarray]] = []
        self._moved_from: float | None = None

    def update(self, v: np.ndarray, t: float) -> list[CubeRotation]:
        """One frame's encoding. Returns the whole-cube rotations completed by this frame."""
        C, misfit = decode(v)
        if misfit > self.max_misfit:
            return []
        if self.R is None:
            self.R = C
        else:  # of the 24 look-alikes, the one nearest the last frame
            k = int(np.argmax(np.einsum("ij,njk,ik->n", C, CUBE_ROTATIONS, self.R)))
            self.R = C @ CUBE_ROTATIONS[k]
        self._recent = [*self._recent[-(self.settle_frames - 1) :], (t, self.R)]
        settled = len(self._recent) == self.settle_frames and all(
            angle_between(r, self.R) < self.settle for _, r in self._recent
        )
        if self.hold is None:
            if settled:
                self.hold = self.R
            return []
        target = self.hold @ self.offset
        if angle_between(target, self.R) < self.switch / 2:
            self._moved_from = t
        if not settled or angle_between(target, self.R) < self.switch:
            return []
        return self._switch(t)

    def _switch(self, t: float) -> list[CubeRotation]:
        # R = hold @ turn, with turn in hold axes: the nearest of the 24 is the new offset.
        turn = self.hold.T @ self.R
        new = CUBE_ROTATIONS[int(np.argmax(np.einsum("ij,nij->n", turn, CUBE_ROTATIONS)))]
        step = new @ self.offset.T  # in hold axes, applied after the old offset
        self.offset = new
        start = self._moved_from if self._moved_from is not None else self._recent[0][0]
        self._moved_from = t
        parts = quarter_turns(step)
        end = self._recent[0][0]
        share = max(end - start, 0.0) / max(len(parts), 1)
        return [
            CubeRotation(a, q, start + i * share, start + (i + 1) * share)
            for i, (a, q) in enumerate(parts)
        ]


def quarter_turns(step: np.ndarray) -> list[tuple[int, int]]:
    """A rotation of the cube onto itself as the fewest (axis, quarter turns), first one first."""
    singles = [(a, q) for a in range(3) for q in (1, -1, 2)]

    def matrix(a: int, q: int) -> np.ndarray:
        return np.round(rotation_vector(np.eye(3)[a] * q * math.pi / 2))

    if np.allclose(step, np.eye(3)):
        return []
    for n in (1, 2):
        for parts in itertools.product(singles, repeat=n):
            total = np.eye(3)
            for a, q in parts:
                total = matrix(a, q) @ total
            if np.allclose(total, step):
                return list(parts)
    raise AssertionError("every cube rotation is at most two quarter or half turns")
