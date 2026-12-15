import math

import numpy as np

from mlcube.moves.simulate import (
    NOISE,
    SolveStyle,
    random_layer_turns,
    random_turns,
    schedule,
    simulate,
    turn_angle,
)
from mlcube.moves.turns import QUARTER, CameraTurn


def test_random_layer_turns_never_repeat_a_layer():
    turns = random_layer_turns(500, np.random.default_rng(0), double_prob=0.3, slice_prob=0.2)
    assert len(turns) == 500
    assert all(a[:2] != b[:2] for a, b in zip(turns, turns[1:], strict=False))
    assert {q for *_, q in turns} == {-2, -1, 1, 2}
    assert any(layer == 0 for _, layer, _ in turns)


def test_schedule_hits_the_tps():
    rng = np.random.default_rng(1)
    style = SolveStyle(tps=8, pause_prob=0.0)
    turns = schedule(random_layer_turns(100, rng), rng, style)
    span = turns[-1].end - turns[0].start
    assert math.isclose(100 / span, 8, rel_tol=1e-6)
    assert all(t.end > t.start for t in turns)
    # Corner cutting: some turns start before the previous one ends, never on the same axis.
    overlaps = [(a, b) for a, b in zip(turns, turns[1:], strict=False) if b.start < a.end]
    assert overlaps and all(a.axis != b.axis for a, b in overlaps)


def test_turn_angle_profile():
    turn = CameraTurn(0, 1, -2, 1.0, 1.2)
    assert turn_angle(turn, 0.9) == 0.0
    assert math.isclose(turn_angle(turn, 1.1), -QUARTER)  # symmetric: halfway at mid-time
    assert math.isclose(turn_angle(turn, 1.3), -2 * QUARTER)


def test_clean_stream_shows_the_turn():
    turn = CameraTurn(2, -1, 1, 1.0, 1.1)
    truth = []
    est = simulate([turn], np.random.default_rng(0), 60, NOISE["clean"], truth=truth)
    assert len(est) == len(truth)
    assert abs(len(est) - 1.1 * 60) <= 1  # 0.5 s either side, no drops
    turning = [e for e in est if e.turning > 0.5]
    assert 3 <= len(turning) <= 6
    assert all((e.axis, e.layer) == (2, -1) for e in turning)
    assert all(-math.pi / 4 <= e.angle < math.pi / 4 for e in est)
    assert all(f.turn == turn for f, e in zip(truth, est, strict=True) if e.turning > 0.5)


def test_noise_drops_frames_and_flickers():
    rng = np.random.default_rng(3)
    turns = random_turns(100, rng, SolveStyle(tps=6))
    truth = []
    est = simulate(turns, rng, 60, NOISE["heavy"], truth=truth)
    duration = turns[-1].end - turns[0].start + 1.0
    assert len(est) < 0.98 * duration * 60
    assert any(f.flicker for f in truth) and any(f.garbage for f in truth)
    assert any(f.blip for f in truth)
    stamps = [e.timestamp for e in est]
    assert stamps == sorted(stamps)
    assert all(e.axis_layer_probs.shape == (3, 3) for e in est)
    assert all(math.isclose(e.axis_layer_probs.sum(), 1.0) for e in est)
