"""How the solver holds the cube: which centre is on top and which one faces the solver.

A scan names the cube's faces by their centre colour (U, R, F, D, L, B, whatever way up the cube
is). A solver's moves are named by where a layer is as held: R is the layer on the solver's
right, of any colour. ``Hold`` is the link between the two. Without it the moves of a solve
cannot be applied to the scanned state.

    held = Hold("D", "F").orient(scanned_state)   # the cube as held: facelets seen by the solver
    end = apply_sequence(held, moves)             # any notation, rotations and slices too
    is_solved(end)                                # solved in any orientation
    Hold.of(end)                                  # how it is held now

``Sighting`` is what the camera saw of the cube's colours at one moment: evidence about the hold
and about the stickers on top, gathered by ``mlcube.moves.facing`` and used for healing.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache

import numpy as np

from mlcube.moves.notation import Move
from mlcube.state.cube import FACES, SOLVED, apply_move, apply_sequence

_CENTRE = {f: 9 * i + 4 for i, f in enumerate(FACES)}


@cache
def _table() -> dict[tuple[str, str], str]:
    """(up, front) -> the rotations that bring the cube from U up, F in front to that hold."""
    out: dict[tuple[str, str], str] = {}
    for tilt in ("", "x", "x2", "x'", "z", "z'"):
        for spin in ("", "y", "y2", "y'"):
            turns = f"{tilt} {spin}".strip()
            state = apply_sequence(SOLVED, turns)
            out.setdefault((state[_CENTRE["U"]], state[_CENTRE["F"]]), turns)
    return out


@dataclass(frozen=True, order=True)
class Hold:
    """``up``, ``front``: the centres (named as in the scanned state) on top and facing the
    solver. ``str`` gives both letters, e.g. "DF"."""

    up: str = "U"
    front: str = "F"

    def __post_init__(self) -> None:
        if (self.up, self.front) not in _table():
            raise ValueError(f"{self.up!r} and {self.front!r} are not neighbouring faces")

    def __str__(self) -> str:
        return self.up + self.front

    @classmethod
    def parse(cls, text: str) -> Hold:
        return cls(*text)

    @classmethod
    def of(cls, state: str) -> Hold:
        """The hold of a state as held (its centres say it)."""
        return cls(state[_CENTRE["U"]], state[_CENTRE["F"]])

    @property
    def rotations(self) -> str:
        """Rotations from the scan's own orientation (U up, F in front) to this hold."""
        return _table()[(self.up, self.front)]

    def orient(self, state: str) -> str:
        """A scanned state (centres in their own places) as facelets seen in this hold."""
        if "".join(state[i] for i in _CENTRE.values()) != FACES:
            raise ValueError("the state is already turned: its centres are not U R F D L B")
        return apply_sequence(state, self.rotations)

    def face(self, side: str) -> str:
        """The centre on a side as held: ``Hold("D", "F").face("R")`` is "L"."""
        return apply_sequence(SOLVED, self.rotations)[_CENTRE[side]]

    def turned(self, move: Move | str) -> Hold:
        """The hold after a move: rotations, slices and wide moves carry the centres along."""
        return Hold.of(apply_move(apply_sequence(SOLVED, self.rotations), move))


HOLDS: tuple[Hold, ...] = tuple(Hold(*k) for k in sorted(_table(), key=lambda k: FACES.index(k[0])))
HOLD_INDEX = {h: i for i, h in enumerate(HOLDS)}


@dataclass(frozen=True)
class Sighting:
    """Colours seen at one moment, as held by the solver.

    ``hold_logp``: log-probability of each of ``HOLDS`` (sums to 1 as probabilities).
    ``up_logp``: log-probability of each colour (columns: FACES) for the 9 facelets on top, in
    Kociemba's order for U (row 0 is the far side from the solver, next to B); None when that
    face could not be read. A layer caught in mid-turn must not be reported.
    ``facelets``: the same for every sticker seen, (54, 6) in Kociemba order of the cube as held
    (rows of stickers not seen are NaN); None when only ``up_logp`` was read.
    """

    time: float
    hold_logp: np.ndarray  # (24,)
    up_logp: np.ndarray | None = None  # (9, 6)
    facelets: np.ndarray | None = None  # (54, 6)

    @property
    def hold(self) -> Hold:
        return HOLDS[int(np.argmax(self.hold_logp))]

    @property
    def certainty(self) -> float:
        """Probability of the best hold."""
        return float(np.exp(np.max(self.hold_logp)))
