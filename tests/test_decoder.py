import math
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest

from mlcube.moves.decoder import DecoderParams, TurnDecoder, decode, to_moves, unwrap_turn
from mlcube.moves.metrics import align
from mlcube.moves.notation import format_sequence, parse_sequence
from mlcube.moves.simulate import NOISE, SolveStyle, random_turns, schedule, simulate
from mlcube.moves.turns import CameraTurn, TurnEstimate
from mlcube.moves.view import SolverView

CLEAN = NOISE["clean"]


def _same(a: CameraTurn, b: CameraTurn) -> bool:
    q = (a.quarter_turns, b.quarter_turns)
    return (a.axis, a.layer) == (b.axis, b.layer) and (q[0] == q[1] or abs(q[0]) == abs(q[1]) == 2)


def _decode(turns, fps=60, noise=CLEAN, seed=0, params=None):
    est = simulate(turns, np.random.default_rng(seed), fps, noise)
    return decode(est, params)


@pytest.mark.parametrize("axis", [0, 1, 2])
@pytest.mark.parametrize("layer", [-1, 0, 1])
@pytest.mark.parametrize("q", [1, -1, 2, -2])
def test_every_layer_and_direction(axis, layer, q):
    turn = CameraTurn(axis, layer, q, 1.0, 1.0 + (0.15 if abs(q) == 2 else 0.1))
    (out,) = _decode([turn])
    assert _same(out, turn)
    assert abs(out.start - turn.start) < 0.03 and abs(out.end - turn.end) < 0.03


def test_fast_flicks_at_40fps():
    # 60 ms quarter turns: two or three frames inside each, steps near 45 degrees.
    turns = [CameraTurn(i % 3, 1, (-1) ** i, 1.0 + 0.3 * i, 1.06 + 0.3 * i) for i in range(12)]
    out = _decode(turns, fps=40)
    assert align(out, turns).accuracy == 1.0


def test_doubles_one_motion_or_two_quarters():
    one_motion = [CameraTurn(0, 1, 2, 1.0, 1.15)]
    assert [o.quarter_turns for o in _decode(one_motion)] in ([2], [-2])
    quick = [CameraTurn(0, 1, 1, 1.0, 1.08), CameraTurn(0, 1, 1, 1.13, 1.21)]
    (out,) = _decode(quick)  # R R with a short gap is written R2
    assert out.quarter_turns == 2 and math.isclose(out.start, 1.0, abs_tol=0.03)
    paused = [CameraTurn(0, 1, 1, 1.0, 1.08), CameraTurn(0, 1, 1, 1.6, 1.68)]
    assert [o.quarter_turns for o in _decode(paused)] == [1, 1]
    back = [CameraTurn(0, 1, 1, 1.0, 1.08), CameraTurn(0, 1, -1, 1.13, 1.21)]
    assert [o.quarter_turns for o in _decode(back)] == [1, -1]  # R R' is never merged
    no_merge = _decode(quick, params=DecoderParams(merge_gap=0))
    assert [o.quarter_turns for o in no_merge] == [1, 1]


def test_corner_cutting():
    # Each turn starts while the previous one, on another axis, is still finishing.
    turns = [CameraTurn(i % 3, (-1) ** i, 1, 1.0 + 0.08 * i, 1.1 + 0.08 * i) for i in range(10)]
    assert align(_decode(turns), turns).accuracy == 1.0


def test_blips_and_flicker_alone_make_no_turns():
    noise = replace(CLEAN, blip_rate=2.0, angle_sigma_deg=4.0, turning_logit_sigma=0.7)
    est = simulate([], np.random.default_rng(0), 60, noise, t0=0.0, t1=30.0)
    assert len(decode(est)) <= 1


def test_lost_cube_gap_restarts_cleanly():
    turns = [CameraTurn(0, 1, 1, 1.0, 1.1), CameraTurn(1, -1, -1, 3.0, 3.1)]
    est = simulate(turns, np.random.default_rng(0), 60, CLEAN)
    est = [e for e in est if not 1.5 < e.timestamp < 2.5]  # 1 s without a cube
    assert align(decode(est), turns).accuracy == 1.0


def test_out_of_order_frames_are_ignored():
    dec = TurnDecoder()
    e = TurnEstimate(1.0, 0.1, 0, 1, 0.0, 0.5)
    dec.update(e)
    assert dec.update(replace(e, timestamp=0.9)) == []


def test_unwrap_follows_velocity_across_the_wrap():
    # +90 at 40 fps: 0, 0 (rest), 30, 75 (reads -15), 90 (reads 0), at rest after.
    t = np.arange(5) / 40
    a = np.radians([0, 0, 30, -15, 0])
    fixed = np.array([True, True, False, False, False])
    theta, kept = unwrap_turn(t, a, fixed, rest_end=True)
    assert math.isclose(math.degrees(theta[-1]), 90) and kept.all()
    theta, _ = unwrap_turn(t, -a, fixed, rest_end=True)
    assert math.isclose(math.degrees(theta[-1]), -90)


def test_unwrap_drops_an_outlier():
    t = np.arange(8) / 60
    a = np.radians([0, 0, 10, 30, -25, -40, -20, -5])  # 10, 30, [garbage], 50, 70, 85
    a_true_track = [0, 0, 10, 30, None, 50, 70, 85]
    cost = math.radians(40) ** 2 * 60**3  # as the decoder: a 40 degree second difference
    skip = np.array([np.inf] * 4 + [cost] + [np.inf] * 3)  # only the suspect may be dropped
    fixed = np.array([True, True] + [False] * 6)
    theta, kept = unwrap_turn(t, a, fixed, skip_cost=skip)
    assert not kept[4]
    for th, want in zip(np.degrees(theta), a_true_track, strict=True):
        assert want is None or math.isclose(th, want, abs_tol=1e-9)


def test_moves_in_solver_notation():
    view = SolverView("facing")
    alg = parse_sequence("R U R' U' M2 F E' S")
    layer_turns = [view.to_camera(m) for m in alg]
    turns = schedule(layer_turns, np.random.default_rng(0), SolveStyle(tps=5, pause_prob=0))
    moves = to_moves(_decode(turns), view)
    assert format_sequence([m.move for m in moves]) == format_sequence(alg)


def _accuracy(fps, tps, noise, seeds, observable_only=False, params=None):
    errors = n = 0
    for seed in seeds:
        rng = np.random.default_rng(seed)
        style = SolveStyle(tps=tps)
        turns = random_turns(200, rng, style)
        frames = []
        est = simulate(turns, rng, fps, noise, skew=style.skew, truth=frames)
        dec = decode(est, params)
        al = align(dec, turns)
        if not observable_only:
            errors, n = errors + al.errors, n + al.n_truth
            continue
        # Only turns the turn model showed in two or more frames with the right label.
        good = Counter(f.turn for f in frames if f.turn and f.visible and not f.flicker)
        for x, y in al.ops:
            if y is not None and good[turns[y]] >= 2:
                n += 1
                errors += x is None or not _same(dec[x], turns[y])
    return 1 - errors / n


@pytest.mark.parametrize("tps", [4, 6, 8])
def test_accuracy_60fps_moderate_noise(tps):
    # Angle noise 4 degrees, label flicker, 1% dropped frames, false blips, turning noise;
    # doubles, slices, pauses and corner cutting.
    assert _accuracy(60, tps, NOISE["moderate"], seeds=range(3)) >= 0.99


def test_accuracy_60fps_tps10():
    # A quarter turn at TPS 10 spans two to four frames; when noise leaves it one or none
    # with the right label, it is lost to perception. Across seeds accuracy is 98.3-99.7%;
    # on turns shown in two good frames it stays above 99%. That is the exact angle track; the
    # default fit gives up about half a percent on these clean angles and gains far more on
    # the angles the turn model really delivers (see the next test).
    track = DecoderParams(method="track")
    args = dict(fps=60, tps=10, noise=NOISE["moderate"], seeds=range(3))
    assert _accuracy(**args, params=track) >= 0.985
    assert _accuracy(**args, params=track, observable_only=True) >= 0.99
    assert _accuracy(**args) >= 0.98


def test_one_bad_angle_does_not_cancel_a_turn():
    # Readings from a real clip: the layer turns one way (+90), but one frame near the start
    # has the wrong sign. Exact unwrapping sums them to nothing; the fit still sees a turn.
    deg = [-1, -8, 44, 43, -42, -30, -20, -14, -5]
    frames = [(0.0, 0.02)] * 4 + [(a, 0.95) for a in deg] + [(0.0, 0.02)] * 8
    est = [TurnEstimate(i / 40, p, 0, -1, math.radians(a), 0.9) for i, (a, p) in enumerate(frames)]
    assert [(t.axis, t.layer, t.quarter_turns) for t in decode(est)] == [(0, -1, 1)]
    assert decode(est, DecoderParams(method="track")) == []


def test_accuracy_when_the_cube_is_lost_now_and_then():
    # Bursts of 30-100 ms without a cube hide turns or their ends.
    assert _accuracy(60, 6, NOISE["lossy"], seeds=range(3)) >= 0.98


def test_accuracy_without_layer_probabilities():
    noise = replace(NOISE["moderate"], probs=False)  # confidence only
    assert _accuracy(60, 6, noise, seeds=range(2)) >= 0.98


def test_streaming_matches_offline_with_bounded_latency():
    rng = np.random.default_rng(5)
    style = SolveStyle(tps=8)
    turns = random_turns(150, rng, style)
    est = simulate(turns, rng, 60, NOISE["moderate"], skew=style.skew)
    dec, out, delays = TurnDecoder(), [], []
    for e in est:
        for turn in dec.update(e):
            out.append(turn)
            delays.append(e.timestamp - turn.end)
    out += dec.flush()
    assert out == decode(est)
    assert np.median(delays) < 0.15 and max(delays) < 0.6
