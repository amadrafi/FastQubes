"""The Rust part of healing gives what the numpy code gives: the same values, in the same order."""

import json

import numpy as np
import pytest

from mlcube import fast
from mlcube.analytics.solve import SolveRecord
from mlcube.data import cfop
from mlcube.moves import heal as H
from mlcube.moves.hold import HOLDS

pytestmark = pytest.mark.skipif(
    fast._module() is None, reason="native/heal is not built (native/heal/build.sh)"
)


def both(f):
    """``f()`` with the Rust part and without it."""
    with fast.python_only():
        assert fast.heal() is None
        plain = f()
    assert fast.heal() is not None
    return f(), plain


def scrambled(rng, turns=25):
    state, hold = np.array(cfop.HOME)[None], np.array([0])
    for m in rng.integers(0, 18, turns):
        state, hold = cfop.turn(state, hold, np.array([m]))
    return state[0].astype(np.uint8)


def test_composed_moves():
    rng = np.random.default_rng(1)
    moves = rng.integers(0, cfop.NO_MOVE + 1, (3000, 9))
    for hold in (0, 7, 23):
        for quick, plain in zip(*both(lambda h=hold: H._compose(moves, h)), strict=True):
            assert np.array_equal(quick, plain)


@pytest.mark.parametrize("colour", [0, 3])
def test_cross_solutions(colour):
    rng = np.random.default_rng(2)
    for hold in (0, 13):
        state = scrambled(rng, 6)
        quick, plain = both(lambda s=state, h=hold: cfop.cross_solutions(s, h, colour, extra=1))
        assert quick == plain and quick
        padded, plain = both(lambda s=state, h=hold: cfop.cross_array(s, h, colour, extra=1))
        assert np.array_equal(padded, plain)


def test_pair_solutions():
    solve = cfop.simulate_solve(np.random.default_rng(3))
    state, hold, found = cfop.from_facelets(solve.start_state), HOLDS.index(solve.hold), 0
    for move in solve.moves:
        state, h = cfop.turn(state[None], np.array([hold]), np.array([cfop.MOVE_INDEX[move.move]]))
        state, hold = state[0], int(h[0])
        quick, plain = both(lambda s=state, h=hold: cfop.pair_solutions(s, h))
        assert [tuple(q) for q in quick] == [tuple(q) for q in plain]
        found += len(plain)
    assert found


def test_the_best_of_two_scores():
    rng = np.random.default_rng(4)
    for ties in (False, True):  # with equal scores at the cut, numpy's choice is taken
        a, b = rng.normal(size=(2, 5000))
        if ties:
            a, b = a.round(1), b.round(1)
        quick, plain = both(lambda a=a, b=b: H._top_either(a, b, 700))
        assert np.array_equal(quick, plain)


@pytest.mark.parametrize(("seed", "hidden", "strip"), [(5, None, False), (6, cfop.HIDDEN, True)])
def test_a_whole_heal(seed, hidden, strip):
    """Every loop together, on a simulated solve read as badly as real ones: the same moves, the
    same confidence to the last digit, the same runners-up."""
    rng = np.random.default_rng(seed)
    solve = cfop.simulate_solve(rng)
    trace = cfop.fake_trace(solve.moves, 0.15, rng, hidden=hidden)
    trace.sightings = cfop.fake_sightings(solve, rng, strip=strip)
    record = SolveRecord(moves=[], start_state=solve.start_state, hold=solve.hold,
                         view="overhead", solved=True)  # fmt: skip
    settings = H.Settings(window=400, widest=2000, beam=400, passes=1, seconds=1e9)

    def healed():
        got = H.heal(record, trace, settings)
        out = got.to_dict() | {"moves": [(str(m.move), m.start, m.end) for m in got.moves]}
        out["stats"] = {k: v for k, v in out["stats"].items() if k != "seconds"}
        return json.dumps(out, default=str)

    quick, plain = both(healed)
    assert quick == plain
