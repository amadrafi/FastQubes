import numpy as np
import pytest

from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.tokens import (
    N_TOKENS,
    TOKENS,
    d4_tokens,
    move_of,
    parts,
    played_backwards,
    token,
    token_of,
)
from mlcube.moves.turn_model import d4_label
from mlcube.moves.view import PRESETS, SolverView
from mlcube.state.cube import _MOVE_AXES


@pytest.mark.parametrize("name", list(PRESETS))
def test_every_move_has_its_own_token_and_back(name):
    view = SolverView(name)
    moves = [Move(base, n) for base in _MOVE_AXES for n in (1, 2, 3)]
    tokens = [token_of(m, view) for m in moves]
    assert len(set(tokens)) == len(moves) == N_TOKENS - 1
    assert [move_of(t, view) for t in tokens] == moves


def test_single_layers_agree_with_the_view():
    view = SolverView("overhead")
    for text in ("R", "U'", "F2", "L", "D'", "B", "M", "E'", "S2"):
        axis, layers, q = parts(token_of(text, view))
        want = view.to_camera(text)
        assert (axis, layers, abs(q)) == (want[0], (want[1],), abs(want[2]))
        assert abs(q) == 2 or q == want[2]


def test_wide_moves_and_rotations_by_hand():
    view = SolverView("overhead")  # solver R = image left, U = towards the camera
    assert parts(token_of("Rw", view)) == (0, (-1, 0), 1)  # clockwise from R: +90 about image right
    assert parts(token_of("x", view)) == (0, (-1, 0, 1), 1)
    assert parts(token_of("y", view))[:2] == (2, (-1, 0, 1))


def test_crop_flips_move_tokens_like_single_turn_labels():
    for k in range(8):
        table = d4_tokens(k)
        assert sorted(table) == list(range(N_TOKENS))
        for axis, layers, q in TOKENS:
            if len(layers) == 1 and abs(q) == 1:
                a, layer, angle = d4_label(k, axis, layers[0], q * 0.1)
                assert table[token(axis, layers, q)] == token(a, [layer], int(np.sign(angle)))


def test_a_clip_played_backwards_undoes_its_moves_last_first():
    view = SolverView("overhead")
    alg = parse_sequence("R U2 Rw' x M' y2 S")
    back = played_backwards([token_of(m, view) for m in alg])
    assert [move_of(t, view) for t in back] == invert_sequence(alg)
