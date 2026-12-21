import time

import numpy as np
import pytest

from mlcube.moves.notation import Move
from mlcube.state.cube import _MOVE_AXES, SOLVED, apply_move, apply_sequence
from mlcube.ui.cube3d import BEHIND, FACE_BGR, draw_cube3d

BG = (25, 24, 23)
STATE = apply_sequence(SOLVED, "R U F2 L' D B M")


def render(state, move=None, progress=0.0, camera=None, size=300):
    img = np.full((size + 40, size + 40, 3), BG, np.uint8)
    kw = {} if camera is None else {"camera": camera}
    draw_cube3d(img, state, (size / 2 + 20, size / 2 + 20), size, move, progress, **kw)
    return img


def share(img, bgr, tol=40):
    """Pixels of this colour, lit or in the shade (faces are lit 0.8 to 1.05)."""
    img = img.astype(int)
    near = [np.abs(img - np.minimum(255, k * np.array(bgr))).sum(2) < tol for k in (0.8, 1.0)]
    return float((near[0] | near[1]).mean())


def test_draws_inside_its_circle():
    img = render(STATE, "R", 0.5)
    drawn = np.nonzero(np.abs(img.astype(int) - BG).sum(2) > 0)
    r = np.hypot(drawn[0] - 170, drawn[1] - 170).max()
    assert 120 < r <= 152


@pytest.mark.parametrize(
    "move", [f"{b}{t}" for b in sorted(_MOVE_AXES) for t in ("", "'", "2")]
)  # fmt: skip
def test_a_finished_turn_looks_like_the_turned_state(move):
    """At the end of the animation the cube must look exactly as after the move: right layers,
    right direction, right amount, for faces, wide moves, slices and rotations."""
    done = render(STATE, move, 1.0).astype(int)
    after = render(apply_move(STATE, Move.parse(move))).astype(int)
    assert np.abs(done - after).sum(2).mean() < 1.0


def test_mid_turn_shows_the_dark_inside_and_hides_nothing_wrongly():
    rest = render(SOLVED)
    turning = render(SOLVED, "U", 0.5)
    # solved, so only U white is on top: half way through, the white face is still whole
    assert share(turning, FACE_BGR["U"], 60) == pytest.approx(share(rest, FACE_BGR["U"], 60), 0.1)
    assert share(turning, (30, 28, 27), 4) > share(rest, (30, 28, 27), 4) + 0.005


def test_views_from_both_sides():
    front, back = render(SOLVED), render(SOLVED, camera=BEHIND)
    for face in "URF":
        assert share(front, FACE_BGR[face]) > 0.02 and share(back, FACE_BGR[face]) < 0.002
    for face in "DLB":
        assert share(back, FACE_BGR[face]) > 0.02 and share(front, FACE_BGR[face]) < 0.002


def test_fast_enough():
    img = np.zeros((640, 640, 3), np.uint8)
    t = time.perf_counter()
    for k in range(20):
        draw_cube3d(img, STATE, (320, 320), 600, "Rw", k / 20)
    assert (time.perf_counter() - t) / 20 < 0.006


def test_rejects_a_short_state():
    with pytest.raises(ValueError):
        render(STATE[:50])
