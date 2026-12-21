import numpy as np
import pytest

from mlcube.data.cfop import (
    HOME,
    MOVE_INDEX,
    MOVES,
    OLL,
    PLL,
    STAGES,
    cross_solutions,
    fake_sightings,
    fake_trace,
    from_facelets,
    misread,
    pair_solutions,
    sequence_permutation,
    simulate_solve,
    stage_of,
    to_facelets,
    turn,
)
from mlcube.moves.hold import HOLD_INDEX, HOLDS, Hold
from mlcube.moves.metrics import align
from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.sequence import read_out
from mlcube.moves.tokens import move_of
from mlcube.moves.view import SolverView
from mlcube.state.cube import SOLVED, apply_sequence, is_solved


def scrambled(rng, n=25) -> str:
    return apply_sequence(
        SOLVED, [Move("URFDLB"[rng.integers(6)], int(rng.integers(1, 4))) for _ in range(n)]
    )


def test_integer_cube_turns_like_the_facelet_cube():
    rng = np.random.default_rng(0)
    for _ in range(30):
        state, hold = scrambled(rng), HOLDS[rng.integers(24)]
        moves = [MOVES[i] for i in rng.integers(0, len(MOVES), 10)]  # rotations, slices, wide too
        s, h = from_facelets(state)[None], np.array([HOLD_INDEX[hold]])
        assert to_facelets(s[0]) == state
        for m in moves:
            s, h = turn(s, h, np.array([MOVE_INDEX[m]]))
        assert HOLDS[h[0]].orient(to_facelets(s[0])) == apply_sequence(hold.orient(state), moves)


def test_stages():
    held = np.array([HOLD_INDEX[Hold()]])
    assert stage_of(HOME[None], held)[0] == len(STAGES)
    # A cube solved but for its top layer, held with the cross down.
    perm, h = sequence_permutation(PLL["T"][0], HOLD_INDEX[Hold("D", "F")])
    assert stage_of(perm[HOME][None], np.array([h]))[0] == 6
    # Held the other way up, the cross is on top: no stage at all.
    assert stage_of(perm[HOME][None], held)[0] == 0
    perm, h = sequence_permutation("R U R'", HOLD_INDEX[Hold("D", "F")])
    assert stage_of(perm[HOME][None], np.array([h]))[0] == 4  # cross and three pairs


def _case(alg: str, oriented_only: bool) -> str:
    """The last layer an algorithm solves, up to turns of the top and of the whole cube."""
    held = Hold("D", "F")
    state = apply_sequence(held.orient(SOLVED), invert_sequence(parse_sequence(alg)))
    key = []
    for spin in ("", "y", "y2", "y'"):
        for auf in ("", "U", "U2", "U'"):
            s = apply_sequence(state, f"{spin} {auf}".strip() or [])
            names = {s[9 * f + 4]: c for f, c in enumerate("URFDLB")}
            s = "".join(names[c] for c in s)
            key.append("".join("U" if c == "U" else "." for c in s) if oriented_only else s)
    return min(key)


def _scan_frame(held_state: str) -> tuple[np.ndarray, np.ndarray]:
    hold = Hold.of(held_state)
    state = apply_sequence(held_state, invert_sequence(parse_sequence(hold.rotations)))
    return from_facelets(state)[None], np.array([HOLD_INDEX[hold]])


@pytest.mark.parametrize("table, n, stage", [(OLL, 57, 5), (PLL, 21, 6)])
def test_last_layer_algorithms(table, n, stage):
    """Each leaves the first two layers alone, every version solves its case, all cases differ."""
    cases = set()
    for algs in table.values():
        keys = set()
        for alg in algs:
            state = apply_sequence(
                Hold("D", "F").orient(SOLVED), invert_sequence(parse_sequence(alg))
            )
            assert is_solved(apply_sequence(state, alg))
            assert stage_of(*_scan_frame(state))[0] == stage, alg
            keys.add(_case(alg, table is OLL))
        assert len(keys) == 1, algs
        cases |= keys
    assert len(cases) == n


def test_simulated_solves_are_cfop_solves():
    rng = np.random.default_rng(3)
    for _ in range(5):
        solve = simulate_solve(rng)
        moves = [m.move for m in solve.moves]
        assert is_solved(apply_sequence(solve.hold.orient(solve.start_state), moves))
        assert 35 <= len(moves) <= 90
        names = [name for name, _ in solve.stages]
        assert names[0] == "cross" and ("PLL" in names or "OLL" in names)
        pairs = zip(solve.moves, solve.moves[1:], strict=False)
        assert all(a.start < a.end <= b.start + 1e-9 for a, b in pairs)


def test_reading_mistakes_come_at_the_asked_rate():
    rng = np.random.default_rng(4)
    solves = [simulate_solve(rng) for _ in range(4)]
    truth = [m.move for s in solves for m in s.moves]
    for errors in (0.0, 0.3):
        heard = [m.move for s in solves for m in misread(s.moves, errors, rng)]
        assert abs((1 - align(heard, truth).accuracy) - errors) < 0.1
        view = SolverView("overhead")
        read = []
        for s in solves:
            trace = fake_trace(s.moves, errors, rng, view)
            read += [move_of(h.token, view) for h in read_out(trace.probs)]
        assert abs((1 - align(read, truth).accuracy) - errors) < 0.12


def test_fake_sightings_mostly_see_the_cube_as_it_is():
    rng = np.random.default_rng(5)
    solve = simulate_solve(rng)
    seen = fake_sightings(solve, rng)
    assert len(seen) > 20 and all(a.time < b.time for a, b in zip(seen, seen[1:], strict=False))
    first = [x for x in seen if x.time < solve.moves[0].start]
    up = solve.hold.orient(solve.start_state)[:9]
    right = np.mean([x.hold.up == solve.hold.up for x in first])
    tops = np.mean(["".join("URFDLB"[c] for c in x.up_logp.argmax(1)) == up for x in first])
    assert right > 0.8 and tops > 0.5


def test_reading_mistakes_have_the_real_profile():
    """Rotations are mostly missed; other misses come in fast runs of moves; wrong moves are
    mostly the same layer by another amount."""
    from mlcube.data.cfop import _confused, _fates
    from mlcube.moves.turns import TimedMove

    rng = np.random.default_rng(6)
    moves, t = [], 0.0
    for _ in range(300):  # a run of three quick turns, a pause, a lone turn, a pause, a rotation
        for base, gap in (("R", 0.02), ("U", 0.02), ("R", 0.6), ("R", 0.6), ("y", 0.6)):
            moves.append(TimedMove(Move(base), t, t + 0.1))
            t += 0.1 + gap
    fates = np.array(_fates(moves, 0.35, rng)).reshape(300, 5) == "missed"
    assert fates[:, 4].mean() > 0.5  # rotations
    assert fates[:, :3].mean() > 1.5 * fates[:, 3].mean()  # in a run rather than alone
    same = np.mean([_confused(Move("U"), rng).base == "U" for _ in range(500)])
    assert same > 0.5


def test_fake_sightings_come_through_the_solve_and_sometimes_show_the_strip():
    rng = np.random.default_rng(7)
    solve = simulate_solve(rng)
    seen = fake_sightings(solve, rng, strip=True)
    span = solve.moves[-1].end - solve.moves[0].start
    assert 6 * span < len(seen) < 12 * (span + 1)
    during = [x for x in seen if any(m.start < x.time < m.end for m in solve.moves)]
    assert during  # read whatever the hands do, as the real tracker
    with_strip = [x for x in seen if x.facelets is not None]
    assert with_strip and all(np.isfinite(x.facelets[45:48]).all() for x in with_strip)
    hidden = np.mean([np.sort(np.exp(x.hold_logp))[-4:].min() > 0.15 for x in seen])
    assert 0.2 < hidden < 0.7  # the front often hidden: four holds alike


def _after(state: np.ndarray, hold: int, seq) -> tuple[np.ndarray, int]:
    for i in seq:
        perm, hold = sequence_permutation(str(MOVES[i]), hold)
        state = perm[state]
    return state, hold


def test_cross_solutions_solve_the_cross_in_near_fewest_turns():
    rng = np.random.default_rng(5)
    for _ in range(3):
        solve = simulate_solve(rng)
        state, hold = from_facelets(solve.start_state), HOLD_INDEX[solve.hold]
        found = cross_solutions(state, hold, extra=1)
        assert found and len(set(found)) == len(found)
        fewest = min(len(q) for q in found)
        assert all(len(q) <= fewest + 1 for q in found)
        for q in found[:: max(1, len(found) // 50)]:
            after, h = _after(state, hold, q)
            assert stage_of(after[None], np.array([h]))[0] >= 1
        # the simulated solver's own cross is near-shortest too, mostly; when it is, it is there
        cross = tuple(MOVE_INDEX[m.move] for m in solve.moves[: solve.stages[0][1]])
        if len(cross) <= fewest + 1:
            assert cross in set(found)


def test_cross_solutions_turn_the_cube_first_when_the_cross_is_elsewhere():
    rng = np.random.default_rng(6)
    solve = simulate_solve(rng)
    state = from_facelets(solve.start_state)
    hold = HOLD_INDEX[Hold("U", "F")]  # white (U as scanned) on top: the cross must come down
    found = cross_solutions(state, hold, extra=0)
    assert found and all(MOVES[q[0]].is_rotation for q in found)
    for q in found[:20]:
        after, h = _after(state, hold, q)
        assert stage_of(after[None], np.array([h]))[0] >= 1


def test_pair_solutions_solve_one_more_pair_and_keep_the_rest():
    rng = np.random.default_rng(7)
    solve = simulate_solve(rng)
    state, hold = from_facelets(solve.start_state), HOLD_INDEX[solve.hold]
    assert pair_solutions(state, hold) == []  # no cross yet
    done = 0
    for name, upto in solve.stages:
        part = tuple(MOVE_INDEX[m.move] for m in solve.moves[done:upto])
        if name.startswith("pair"):
            before = stage_of(state[None], np.array([hold]))[0]
            found = pair_solutions(state, hold)
            assert found
            for q in found[:: max(1, len(found) // 30)]:
                after, h = _after(state, hold, q)
                assert stage_of(after[None], np.array([h]))[0] > before
            assert part in set(found)  # the simulated solver builds pairs the same way
        state, hold = _after(state, hold, part)
        done = upto
