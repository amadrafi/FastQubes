import math

import numpy as np
import pytest

from mlcube.moves.forced import align_moves, smooth_turn
from mlcube.moves.turn_model import N_OUT, class_index, encode_angle
from mlcube.moves.turns import QUARTER, CameraTurn


def _outputs(turns: list[CameraTurn], end: float, fps=60, noise=0.0, seed=0):
    """Turn-model outputs for a clip in which ``turns`` happen, with optional noise."""
    rng = np.random.default_rng(seed)
    times = np.arange(0, end, 1 / fps)
    out = np.zeros((len(times), N_OUT))
    out[:, 0], out[:, 11::2] = -3, 1  # idle, every layer at rest
    for i, t in enumerate(times):
        for u in turns:
            if u.start <= t <= u.end:
                k = class_index(u.axis, u.layer)
                a = u.quarter_turns * QUARTER * smooth_turn((t - u.start) / (u.end - u.start))
                out[i, 0], out[i, 1 + k] = 3, 4
                out[i, 10 + 2 * k : 12 + 2 * k] = encode_angle(a + rng.normal(0, noise))
    out[:, :10] += rng.normal(0, 6 * noise, (len(times), 10))
    return times, out


def _check(found, truth, tol=0.035):
    assert [(t.axis, t.layer) for t in found] == [(t.axis, t.layer) for t in truth]
    for f, t in zip(found, truth, strict=True):
        assert abs(f.start - t.start) < tol and abs(f.end - t.end) < tol


def test_finds_when_known_moves_happened():
    truth = [CameraTurn(0, -1, -1, 0.30, 0.42), CameraTurn(2, -1, 1, 0.42, 0.55),
             CameraTurn(0, -1, 1, 0.80, 0.92), CameraTurn(2, -1, -1, 0.95, 1.10)]  # fmt: skip
    for noise in (0.0, 0.15):
        times, out = _outputs(truth, 1.5, noise=noise)
        a = align_moves(times, out, [(t.axis, t.layer, t.quarter_turns) for t in truth])
        _check(a.turns, truth)
        assert [t.quarter_turns for t in a.turns] == [-1, 1, 1, -1]
        assert a.move_index == [0, 1, 2, 3]


def test_doubles_as_one_motion_or_two_flicks():
    one = [CameraTurn(1, -1, -2, 0.3, 0.5)]
    times, out = _outputs(one, 1.0)
    (turn,) = align_moves(times, out, [(1, -1, 2)]).turns  # known only as "a double"
    assert turn.quarter_turns == -2
    flicks = [CameraTurn(1, -1, 1, 0.3, 0.4), CameraTurn(1, -1, 1, 0.6, 0.7)]
    times, out = _outputs(flicks, 1.0)
    a = align_moves(times, out, [(1, -1, 2)])
    _check(a.turns, flicks)
    assert [t.quarter_turns for t in a.turns] == [1, 1] and a.move_index == [0, 0]


def test_wrong_moves_cost_more():
    truth = [CameraTurn(0, -1, -1, 0.3, 0.42), CameraTurn(2, -1, 1, 0.6, 0.72)]
    times, out = _outputs(truth, 1.0)
    right = align_moves(times, out, [(0, -1, -1), (2, -1, 1)])
    for wrong in ([(0, 1, -1), (2, -1, 1)], [(0, -1, 1), (2, -1, 1)], [(2, -1, 1), (0, -1, -1)]):
        assert align_moves(times, out, wrong).cost > right.cost


def test_too_many_moves_for_the_clip():
    times, out = _outputs([], 0.1)
    with pytest.raises(ValueError, match="do not fit"):
        align_moves(times, out, [(0, 1, 1)] * 10)


def test_smooth_turn_is_monotonic_and_symmetric():
    x = np.linspace(0, 1, 11)
    assert (np.diff(smooth_turn(x)) > 0).all() and math.isclose(smooth_turn(np.array(0.5)), 0.5)
