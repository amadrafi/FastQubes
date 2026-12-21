"""Camera-aligned layer turns -> the solver's notation, for a given camera placement.

Turn perception works in camera-aligned axes (``mlcube.moves.turns``): axis 0, 1, 2 point
along camera x (image right), y (image down) and z (away from the camera). Notation is
relative to the solver: R is the face on the solver's right, U on top, F facing the solver.
A ``SolverView`` says where those solver axes point in camera-aligned axes. It is a proper
rotation (a signed permutation with determinant +1), so it maps right-handed turns to
right-handed turns.

Presets:

- ``facing`` (default): webcam on the monitor looking at the solver. R = camera -x (the
  solver's right is image left), U = camera -y, F = camera +z (F faces the solver, away from
  the camera).
- ``behind``: over the solver's shoulder, the camera sees what the solver sees. R = +x,
  U = -y, F = -z.
- ``top_down``: camera above, looking down, image top away from the solver. R = +x,
  U = -z, F = +y.
- ``overhead``: webcam on the monitor tilted down at the hands, the solver at the top of the
  image. It sees mostly the U face. R = -x, U = -z, F = -y. This is the project's own desk
  setup; ``facing`` is for a camera level with the cube, which sees the B face.

Notation is relative to how the cube is held, and so are camera-aligned axes: after a
whole-cube rotation the face on the solver's right is still R. The mapping assumes the cube
is held within about 45 degrees of square to the camera; past that, the nearest camera axis
(``geometry.canonical_rotation``) switches to a neighbouring face.

Only single-layer turns map: faces and the slices M, E, S. A wide turn (``Rw``) moves two
layers, which looks like the opposite single layer turning plus a whole-cube rotation;
rotations come from the pose track, not from layer turns.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mlcube.moves.notation import Move
from mlcube.moves.turns import CameraTurn, TimedMove

# Solver x (R), y (U), z (F) directions in camera-aligned axes.
PRESETS: dict[str, tuple[tuple[int, int, int], ...]] = {
    "facing": ((-1, 0, 0), (0, -1, 0), (0, 0, 1)),
    "behind": ((1, 0, 0), (0, -1, 0), (0, 0, -1)),
    "top_down": ((1, 0, 0), (0, 0, -1), (0, 1, 0)),
    "overhead": ((-1, 0, 0), (0, 0, -1), (0, -1, 0)),
}

# Base -> (outward normal in the solver frame, layer coordinate along it). A clockwise
# quarter turn is -90 degrees about the normal (``mlcube.state.cube``); slices follow the
# face named in their definition: M follows L, E follows D, S follows F.
_LAYER_MOVES: dict[str, tuple[tuple[int, int, int], int]] = {
    "R": ((1, 0, 0), 1), "L": ((-1, 0, 0), 1),
    "U": ((0, 1, 0), 1), "D": ((0, -1, 0), 1),
    "F": ((0, 0, 1), 1), "B": ((0, 0, -1), 1),
    "M": ((-1, 0, 0), 0), "E": ((0, -1, 0), 0), "S": ((0, 0, 1), 0),
}  # fmt: skip


@dataclass(frozen=True)
class SolverView:
    """Where the solver's R, U, F axes point in camera-aligned axes."""

    name: str = "facing"
    axes: tuple[tuple[int, int, int], ...] | None = None  # None: the preset called ``name``

    def __post_init__(self) -> None:
        if self.axes is None:
            if self.name not in PRESETS:
                raise ValueError(f"unknown view {self.name!r}; presets: {', '.join(PRESETS)}")
            object.__setattr__(self, "axes", PRESETS[self.name])
        m = self.matrix
        if not (np.allclose(np.abs(m).sum(0), 1) and np.allclose(np.abs(m).sum(1), 1)):
            raise ValueError("view axes must be a signed permutation of the camera axes")
        if round(np.linalg.det(m)) != 1:
            raise ValueError("view axes must be right-handed (R x U = F)")

    @property
    def matrix(self) -> np.ndarray:
        """``C`` with ``p_camera = C @ p_solver`` (columns: R, U, F in camera axes)."""
        return np.array(self.axes, dtype=int).T

    def to_move(self, axis: int, layer: int, quarter_turns: int) -> Move:
        """A camera-aligned layer turn (right-handed about +axis) in the solver's notation."""
        if quarter_turns % 4 == 0:
            raise ValueError("a turn needs a non-zero number of quarter turns mod 4")
        d = self.matrix.T[:, axis]  # the camera axis in the solver frame
        for base, (normal, coord) in _LAYER_MOVES.items():
            s = int(np.dot(normal, d))  # +1 or -1 when the move turns about this axis
            if s != 0 and coord == s * layer:
                # q quarter turns about d = s * q about the normal; clockwise is -1 there.
                return Move(base, (-s * quarter_turns) % 4)
        raise AssertionError("unreachable: every axis/layer pair names a face or slice")

    def move(self, turn: CameraTurn) -> Move:
        return self.to_move(turn.axis, turn.layer, turn.quarter_turns)

    def timed_move(self, turn: CameraTurn) -> TimedMove:
        return TimedMove(self.move(turn), turn.start, turn.end)

    def to_camera(self, move: Move | str) -> tuple[int, int, int]:
        """Inverse of ``to_move``: (axis, layer, quarter_turns) for a face or slice move.

        Quarter turns are -1 or +1, or +2 for a double (either direction is the same move).
        """
        move = Move.parse(move) if isinstance(move, str) else move
        if move.base not in _LAYER_MOVES:
            raise ValueError(f"{move} is not a single-layer turn")
        normal, coord = _LAYER_MOVES[move.base]
        n_cam = self.matrix @ np.array(normal)
        axis = int(np.argmax(np.abs(n_cam)))
        s = int(n_cam[axis])  # the normal is +-axis
        clockwise = {1: 1, 2: 2, 3: -1}[move.turns]
        q = -s * clockwise  # -90 degrees about the normal per clockwise quarter
        return axis, s * coord, 2 if move.turns == 2 else q


DEFAULT_VIEW = SolverView()
