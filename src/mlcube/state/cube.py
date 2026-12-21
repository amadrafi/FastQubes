"""Facelet-level cube model in Kociemba layout (54 chars, faces in URFDLB order).

Each face is indexed row-major 0..8 as seen looking straight at it with:
  U: B edge at top        R, F, L, B: U edge at top        D: F edge at top

Moves are derived from 3D geometry rather than hand-written tables, so every
notation in ``mlcube.moves.notation`` (faces, wide, slices, rotations) works.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from mlcube.moves.notation import Move, parse_sequence

FACES = "URFDLB"
SOLVED = "".join(f * 9 for f in FACES)

# Outward normal of each face: x = right, y = up, z = front.
_NORMALS = {
    "U": (0, 1, 0), "R": (1, 0, 0), "F": (0, 0, 1),
    "D": (0, -1, 0), "L": (-1, 0, 0), "B": (0, 0, -1),
}  # fmt: skip


def _facelet_position(face: str, row: int, col: int) -> tuple[int, int, int]:
    a, b = col - 1, 1 - row  # horizontal, vertical offsets on the face
    return {
        "U": (a, 1, -b),
        "R": (1, b, -a),
        "F": (a, b, 1),
        "D": (a, -1, b),
        "L": (-1, b, a),
        "B": (-a, b, -1),
    }[face]


def _stickers() -> tuple[np.ndarray, np.ndarray]:
    pos, nrm = [], []
    for f in FACES:
        for i in range(9):
            pos.append(_facelet_position(f, *divmod(i, 3)))
            nrm.append(_NORMALS[f])
    return np.array(pos), np.array(nrm)


_POS, _NRM = _stickers()
_LOOKUP = {(tuple(p), tuple(n)): i for i, (p, n) in enumerate(zip(_POS, _NRM, strict=True))}

# Move base -> (axis normal, layers turned as values of pos·normal).
# Each turns clockwise as seen looking at the face the normal points out of.
_MOVE_AXES: dict[str, tuple[tuple[int, int, int], tuple[int, ...]]] = {
    **{f: (_NORMALS[f], (1,)) for f in FACES},
    **{f + "w": (_NORMALS[f], (1, 0)) for f in FACES},
    "M": (_NORMALS["L"], (0,)),
    "E": (_NORMALS["D"], (0,)),
    "S": (_NORMALS["F"], (0,)),
    "x": (_NORMALS["R"], (-1, 0, 1)),
    "y": (_NORMALS["U"], (-1, 0, 1)),
    "z": (_NORMALS["F"], (-1, 0, 1)),
}


def _rotation(axis: tuple[int, int, int]) -> np.ndarray:
    """Integer matrix for a 90° clockwise turn viewed from the +axis side."""
    k = np.array(axis)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    # Rodrigues with angle -90°: I + sin(-90)·K + (1 - cos(-90))·K²
    return np.eye(3, dtype=int) - kx + kx @ kx


@cache
def move_permutation(base: str) -> np.ndarray:
    """``perm`` such that ``new[perm[i]] = old[i]`` for one clockwise quarter turn."""
    axis, layers = _MOVE_AXES[base]
    rot = _rotation(axis)
    perm = np.arange(54)
    for i, (p, n) in enumerate(zip(_POS, _NRM, strict=True)):
        if int(p @ np.array(axis)) in layers:
            perm[i] = _LOOKUP[(tuple(rot @ p), tuple(rot @ n))]
    return perm


def apply_move(state: str, move: Move | str) -> str:
    move = Move.parse(move) if isinstance(move, str) else move
    chars = list(state)
    for _ in range(move.turns):
        new = chars.copy()
        for src, dst in enumerate(move_permutation(move.base)):
            new[dst] = chars[src]
        chars = new
    return "".join(chars)


def apply_sequence(state: str, moves: str | list[Move]) -> str:
    for m in parse_sequence(moves) if isinstance(moves, str) else moves:
        state = apply_move(state, m)
    return state


def is_solved(state: str) -> bool:
    """Every face one colour, whichever way the cube is held."""
    return all(len(set(state[i : i + 9])) == 1 for i in range(0, 54, 9))


def facelet_name(i: int) -> str:
    """Kociemba facelet label, e.g. 0 -> 'U1', 53 -> 'B9'."""
    return f"{FACES[i // 9]}{i % 9 + 1}"
