"""A cube in 3D from its 54 facelets, with a move part-way through. Plain numpy and cv2.

    draw_cube3d(img, state, (400, 400), 600)                        # at rest
    draw_cube3d(img, state, (400, 400), 600, move="Rw'", progress=0.4)

A move splits the cube into slabs along its axis: the layers that turn and those that stay. Each
slab is a convex box, so its faces turned towards the eye never hide each other, and the cuts
between slabs are planes, so drawing slabs from the far side of the cuts to the near side hides
exactly what should be hidden. No depth buffer is needed.

``state`` is the cube before the move. Frame: x right, y up, z towards the solver
(``mlcube.state.cube``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np

from mlcube.moves.notation import Move
from mlcube.state.cube import _MOVE_AXES, _NRM, _POS, FACES

# BGR. The app's only strong colours.
FACE_BGR: dict[str, tuple[int, int, int]] = {
    "U": (240, 240, 240),
    "R": (44, 38, 200),
    "F": (72, 160, 32),
    "D": (36, 212, 250),
    "L": (12, 122, 250),
    "B": (196, 88, 24),
}
UNKNOWN = (96, 96, 96)  # any other letter
PLASTIC = (17, 16, 15)
INSIDE = (30, 28, 27)  # the cut faces of a layer in mid-turn
EDGE = (6, 6, 6)

STICKER = 0.425  # half side of a sticker; a piece is 0.5
ROUND = 0.11  # radius of its corners
RADIUS = 1.5 * math.sqrt(3)  # the corners, whichever way a layer is turned
EDGE_ON = 0.18  # faces turned further away than this (cosine) fade out
_SHIFT = 4  # fractional bits of the polygon corners given to cv2
LIGHT = np.array([0.35, 0.85, 0.55]) / np.linalg.norm([0.35, 0.85, 0.55])


@dataclass(frozen=True)
class Camera:
    """Where the eye is: degrees to the right of F, degrees above, distance in pieces."""

    yaw: float = 33.0
    pitch: float = 29.0
    distance: float = 13.0


SOLVER = Camera()  # sees U, F and R
BEHIND = Camera(yaw=213.0, pitch=-29.0)  # sees D, B and L


@cache
def _camera(cam: Camera) -> tuple[np.ndarray, np.ndarray, float]:
    """Eye position, rows (right, down, forward), and the focal length for a unit circle."""
    yaw, pitch = math.radians(cam.yaw), math.radians(cam.pitch)
    out = np.array(
        [math.sin(yaw) * math.cos(pitch), math.sin(pitch), math.cos(yaw) * math.cos(pitch)]
    )
    right = np.array([math.cos(yaw), 0.0, -math.sin(yaw)])
    down = np.cross(right, out)
    focal = math.sqrt(cam.distance**2 - RADIUS**2) / RADIUS
    return out * cam.distance, np.array([right, down, -out]), focal


def _sticker_outlines() -> np.ndarray:
    """(54, n, 3) corners of every sticker, rounded, just above the plastic."""
    inner, steps = STICKER - ROUND, np.radians([0, 22.5, 45, 67.5, 90])
    flat = np.array(
        [
            (
                sx * inner + ROUND * math.cos(quarter + a),
                sy * inner + ROUND * math.sin(quarter + a),
            )
            for sx, sy, quarter in (
                (1, 1, 0),
                (-1, 1, math.pi / 2),
                (-1, -1, math.pi),
                (1, -1, 3 * math.pi / 2),
            )
            for a in steps
        ]
    )
    out = []
    for p, n in zip(_POS, _NRM, strict=True):
        k = int(np.argmax(np.abs(n)))
        corner = np.tile(p.astype(float), (len(flat), 1))
        corner[:, (k + 1) % 3] += flat[:, 0]
        corner[:, (k + 2) % 3] += flat[:, 1]
        corner[:, k] = 1.5 * n[k]
        out.append(corner)
    return np.array(out)


_STICKERS = _sticker_outlines()


def turn_matrix(normal: np.ndarray, angle: float) -> np.ndarray:
    """Rotation by ``angle`` (radians, right-handed) about a unit vector."""
    x, y, z = normal
    k = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]], float)
    return np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * k @ k


def move_angle(move: Move) -> float:
    """The whole turn of a move about its axis' normal, radians: R -90, R' +90, R2 -180 deg."""
    return -math.pi / 2 * (-1 if move.turns == 3 else move.turns)


@dataclass(frozen=True)
class _Slab:
    layers: tuple[int, ...]  # coordinates along the axis, neighbours
    turning: bool


@cache
def _slabs(base: str | None) -> tuple[int, np.ndarray, tuple[_Slab, ...]]:
    """(axis index, normal turned about, slabs) for a move's base; one slab at rest."""
    if base is None:
        return 0, np.array([1.0, 0, 0]), (_Slab((-1, 0, 1), False),)
    normal, layers = _MOVE_AXES[base]
    axis = int(np.argmax(np.abs(normal)))
    turning = {normal[axis] * k for k in layers}
    slabs: list[_Slab] = []
    for c in (-1, 0, 1):
        if slabs and slabs[-1].turning == (c in turning):
            slabs[-1] = _Slab((*slabs[-1].layers, c), slabs[-1].turning)
        else:
            slabs.append(_Slab((c,), c in turning))
    return axis, np.array(normal, float), tuple(slabs)


@cache
def _box_faces(axis: int, layers: tuple[int, ...]) -> tuple:
    """The six faces of a slab: (normal, corners (4, 3), sticker indices or None if a cut)."""
    lo, hi = np.full(3, -1.5), np.full(3, 1.5)
    lo[axis], hi[axis] = layers[0] - 0.5, layers[-1] + 0.5
    faces = []
    for k in range(3):
        for sign in (-1, 1):
            normal = np.zeros(3)
            normal[k] = sign
            a, b = (k + 1) % 3, (k + 2) % 3
            corners = np.zeros((4, 3))
            corners[:, k] = hi[k] if sign > 0 else lo[k]
            corners[:, a] = (lo[a], hi[a], hi[a], lo[a])
            corners[:, b] = (lo[b], lo[b], hi[b], hi[b])
            if abs(corners[0, k]) < 1.4:
                stickers = None
            else:
                on_face = (_NRM @ normal.astype(int)) == 1
                stickers = np.nonzero(on_face & np.isin(_POS[:, axis], layers))[0]
            faces.append((normal, corners, stickers))
    return tuple(faces)


def _fill(img: np.ndarray, polygon: np.ndarray, colour) -> None:
    cv2.fillConvexPoly(img, polygon, colour, cv2.LINE_AA, _SHIFT)


def draw_cube3d(
    img: np.ndarray,
    state: str,
    centre: tuple[float, float],
    size: float,
    move: Move | str | None = None,
    progress: float = 0.0,
    camera: Camera = SOLVER,
) -> None:
    """Draw the cube into ``img``. It stays within a circle of diameter ``size`` about
    ``centre`` in every position. ``progress`` is how far through ``move`` it is, 0 to 1."""
    move = Move.parse(move) if isinstance(move, str) else move
    if len(state) != 54:
        raise ValueError(f"a state has 54 facelets, got {len(state)}")
    eye, basis, focal = _camera(camera)
    scale = focal * size / 2

    def project(points: np.ndarray) -> np.ndarray:
        p = (points - eye) @ basis.T
        xy = p[..., :2] * (scale / p[..., 2:]) + centre
        return np.round(xy * (1 << _SHIFT)).astype(np.int32)

    axis, normal, slabs = _slabs(move.base if move and progress else None)
    rot = turn_matrix(normal, move_angle(move) * progress) if move and progress else None

    def distance(slab: _Slab) -> float:
        lo, hi = slab.layers[0] - 0.5, slab.layers[-1] + 0.5
        return max(lo - eye[axis], eye[axis] - hi, 0.0)

    for slab in sorted(slabs, key=distance, reverse=True):
        turn = rot if slab.turning else None
        shown = []
        for n, corners, stickers in _box_faces(axis, slab.layers):
            if turn is not None:
                n, corners = turn @ n, corners @ turn.T
            to_eye = eye - corners.mean(0)
            facing = float(n @ to_eye) / float(np.linalg.norm(to_eye))
            if facing > 0:
                shown.append((n, facing, project(corners), stickers))
        # the outline first, so that no background shines through where two faces meet
        outline = cv2.convexHull(np.concatenate([c for _, _, c, _ in shown]))
        _fill(img, outline, EDGE)
        for n, facing, corners, stickers in shown:
            if stickers is None:
                _fill(img, corners, INSIDE)
                continue
            _fill(img, corners, PLASTIC)
            # lit from above; a face seen edge-on fades into the plastic instead of a sliver
            light = 0.80 + 0.25 * max(0.0, float(n @ LIGHT))
            fade = min(1.0, facing / EDGE_ON)
            outlines = _STICKERS[stickers]
            if turn is not None:
                outlines = outlines @ turn.T
            for i, polygon in zip(stickers, project(outlines), strict=True):
                bgr = np.minimum(255.0, light * np.array(FACE_BGR.get(state[i], UNKNOWN)))
                _fill(img, polygon, tuple(fade * bgr + (1 - fade) * np.array(PLASTIC)))


__all__ = ["BEHIND", "FACES", "FACE_BGR", "SOLVER", "Camera", "draw_cube3d", "move_angle"]
