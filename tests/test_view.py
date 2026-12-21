import numpy as np
import pytest

from mlcube.moves.notation import Move
from mlcube.moves.turns import CameraTurn
from mlcube.moves.view import PRESETS, SolverView
from mlcube.state import cube
from mlcube.state.cube import apply_move

LABELS = "".join(chr(0x100 + i) for i in range(54))  # every sticker distinct


def _rotation(axis: int, quarter_turns: int) -> np.ndarray:
    """Integer right-handed rotation about camera axis ``axis`` by quarter_turns * 90°."""
    k = np.eye(3, dtype=int)[axis]
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    s, c = {1: (1, 0), -1: (-1, 0), 2: (0, -1), -2: (0, -1)}[quarter_turns]
    return np.eye(3, dtype=int) + s * kx + (1 - c) * kx @ kx


def _turn_in_camera_frame(view: SolverView, axis: int, layer: int, q: int) -> str:
    """Turn the stickers whose camera-aligned coordinate along ``axis`` is ``layer`` by the
    rotation itself, in camera coordinates, independently of any notation."""
    C, rot = view.matrix, _rotation(axis, q)
    new = list(LABELS)
    for i, (p, n) in enumerate(zip(cube._POS, cube._NRM, strict=True)):
        pc = C @ p
        if pc[axis] == layer:
            p2, n2 = C.T @ rot @ pc, C.T @ rot @ C @ n
            new[cube._LOOKUP[(tuple(p2), tuple(n2))]] = LABELS[i]
    return "".join(new)


@pytest.mark.parametrize("name", list(PRESETS))
def test_presets_are_proper_rotations(name):
    m = SolverView(name).matrix
    assert np.array_equal(m.T @ m, np.eye(3))
    assert round(np.linalg.det(m)) == 1


@pytest.mark.parametrize("name", list(PRESETS))
@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("layer", [-1, 0, 1])
@pytest.mark.parametrize("q", [1, -1, 2, -2])
def test_mapping_matches_cube_geometry(name, axis, layer, q):
    view = SolverView(name)
    move = view.to_move(axis, layer, q)
    assert apply_move(LABELS, move) == _turn_in_camera_frame(view, axis, layer, q)
    assert move.is_slice == (layer == 0)


@pytest.mark.parametrize("name", list(PRESETS))
@pytest.mark.parametrize("token", [b + s for b in "RLUDFBMES" for s in ("", "'", "2")])
def test_to_camera_inverts_to_move(name, token):
    view = SolverView(name)
    move = Move.parse(token)
    assert view.to_move(*view.to_camera(move)) == move


def test_presets_name_the_expected_faces():
    # Camera +x is image right; facing the solver, that is the solver's left.
    assert SolverView("facing").to_move(0, 1, 2).base == "L"
    assert SolverView("behind").to_move(0, 1, 2).base == "R"
    # Camera +y is image bottom: D, except top-down, where image bottom is the solver's side.
    assert SolverView("facing").to_move(1, 1, 2).base == "D"
    assert SolverView("top_down").to_move(1, 1, 2).base == "F"
    assert SolverView("top_down").to_move(2, -1, 2).base == "U"  # nearest the camera
    # Overhead, solver at the image top: U nearest the camera, R image left, F image top.
    overhead = SolverView("overhead")
    assert [overhead.to_move(*t, 2).base for t in ((2, -1), (0, -1), (1, -1))] == ["U", "R", "F"]


def test_turn_and_timed_move():
    view = SolverView("behind")
    turn = CameraTurn(0, 1, -1, 1.0, 1.1)  # -90° about camera +x = clockwise R from behind
    assert str(view.move(turn)) == "R"
    tm = view.timed_move(turn)
    assert (str(tm.move), tm.start, tm.end) == ("R", 1.0, 1.1)


def test_custom_and_invalid_views():
    custom = SolverView("custom", ((0, 0, 1), (0, -1, 0), (1, 0, 0)))  # R away, F image right
    assert custom.to_move(*custom.to_camera("R")) == Move.parse("R")
    with pytest.raises(ValueError):
        SolverView("mirror", ((1, 0, 0), (0, 1, 0), (0, 0, -1)))  # left-handed
    with pytest.raises(ValueError):
        SolverView("nope")
    with pytest.raises(ValueError):
        SolverView().to_camera("Rw")
    with pytest.raises(ValueError):
        SolverView().to_camera("y")
    with pytest.raises(ValueError):
        SolverView().to_move(0, 1, 4)
