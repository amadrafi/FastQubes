"""Every kind of move as one token: face, slice, wide and whole-cube turns.

The sequence model (``mlcube.moves.sequence``) writes down moves the way a speech recogniser
writes words, so each move needs one symbol. Like the turn model it works in camera-aligned
axes (``mlcube.moves.turns``): a token is an axis, the layers that turn (one, two or all three)
and how far (+1, -1 or 2 quarter turns, right-handed about the axis). ``token_of`` and
``move_of`` translate to the solver's notation for a camera view.
"""

from __future__ import annotations

from functools import cache

import numpy as np

from mlcube.moves.notation import Move
from mlcube.moves.turn_model import d4_matrix
from mlcube.moves.view import SolverView
from mlcube.state.cube import _MOVE_AXES

LAYERS = ((-1,), (0,), (1,), (-1, 0), (0, 1), (-1, 0, 1))
QUARTERS = (1, -1, 2)
BLANK = 0  # "nothing to write down here"
TOKENS = [(axis, layers, q) for axis in range(3) for layers in LAYERS for q in QUARTERS]
N_TOKENS = len(TOKENS) + 1
_INDEX = {t: i + 1 for i, t in enumerate(TOKENS)}


def token(axis: int, layers, quarter_turns: int) -> int:
    q = (quarter_turns + 1) % 4 - 1  # -1, 0, 1 or 2
    return _INDEX[(int(axis), tuple(sorted(int(v) for v in layers)), q)]


def parts(index: int) -> tuple[int, tuple[int, ...], int]:
    """(axis, layers, quarter turns) of a token."""
    return TOKENS[index - 1]


def undoes(a: int, b: int) -> bool:
    """Move ``b`` turns back what ``a`` turned: the same layers the other way (R then R')."""
    (x, la, qa), (y, lb, qb) = parts(a), parts(b)
    return x == y and la == lb and (qa + qb) % 4 == 0


def played_backwards(tokens: list[int]) -> list[int]:
    """The moves of a clip played backwards: each one undone, the last first."""
    out = []
    for axis, layers, q in map(parts, reversed(tokens)):
        out.append(token(axis, layers, -q))
    return out


@cache
def _tables(view: SolverView) -> tuple[dict[tuple[str, int], int], dict[int, Move]]:
    to, back = {}, {}
    for base, (normal, layers) in _MOVE_AXES.items():
        n = view.matrix @ np.array(normal)
        axis = int(np.argmax(np.abs(n)))
        s = int(n[axis])
        for turns in (1, 2, 3):  # clockwise quarters: -90 degrees each about the normal
            i = token(axis, [s * v for v in layers], -s * turns)
            to[(base, turns)] = i
            back[i] = Move(base, turns)
    return to, back


def token_of(move: Move | str, view: SolverView) -> int:
    move = Move.parse(move) if isinstance(move, str) else move
    return _tables(view)[0][(move.base, move.turns)]


def move_of(index: int, view: SolverView) -> Move:
    return _tables(view)[1][index]


@cache
def d4_tokens(k: int) -> np.ndarray:
    """Token indices after crop transform ``k`` (``turn_model.d4_image``): new = table[old]."""
    a = d4_matrix(k)
    det, table = round(np.linalg.det(a)), np.zeros(N_TOKENS, int)
    for i, (axis, layers, q) in enumerate(TOKENS, 1):
        new = int(np.argmax(np.abs(a[:, axis])))
        s = int(np.sign(a[new, axis]))
        table[i] = token(new, [s * v for v in layers], det * s * q)
    return table
