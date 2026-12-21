import numpy as np
import pytest

from mlcube.analytics.cfop import NAMES, boundaries, stages
from mlcube.analytics.solve import move_count
from mlcube.data.cfop import MOVES, simulate_solve
from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import _POS, FACES, SOLVED, apply_sequence, is_solved


def timed(text: str, start: float = 1.0, step: float = 0.25) -> list[TimedMove]:
    return [
        TimedMove(m, start + i * step, start + i * step + 0.15)
        for i, m in enumerate(parse_sequence(text))
    ]


def before(text: str) -> str:
    """The held state that ``text`` solves."""
    return apply_sequence(SOLVED, invert_sequence(parse_sequence(text)))


# Checks on facelets, independent of the integer cube: the cross on D and the four slots.
def _done(state: str, spots: list[int]) -> bool:
    return all(state[i] == state[9 * (i // 9) + 4] for i in spots)


def cross_done(state: str) -> bool:
    return _done(
        state, [i for i, p in enumerate(_POS) if p[1] == -1 and (p[0] == 0) != (p[2] == 0)]
    )


def slots_done(state: str) -> int:
    return sum(
        _done(state, [i for i, p in enumerate(_POS) if (p[0], p[2]) == (x, z) and p[1] < 1])
        for x in (-1, 1)
        for z in (-1, 1)
    )


def check_shape(out: list[dict], moves: list[TimedMove], t0: float) -> None:
    assert [s["name"] for s in out] == list(NAMES)
    assert out[0]["start"] == 0.0 and out[0]["range"][0] == 0 and out[-1]["range"][1] == len(moves)
    for a, b in zip(out, out[1:], strict=False):
        assert a["end"] == b["start"] and a["range"][1] == b["range"][0]
    for s in out:
        part = moves[slice(*s["range"])]
        assert s["moves"] == move_count(part, "STM") and s["end"] >= s["start"]
        if part:
            assert s["end"] == pytest.approx(max(s["start"], part[-1].end - t0))
            assert s["recognition"] == pytest.approx(max(0.0, part[0].start - t0 - s["start"]))
        else:
            assert s["start"] == s["end"] and s["tps"] is None and s["recognition"] == 0.0


def without_trailing_rotations(moves: list[TimedMove], k: int) -> int:
    while k > 0 and moves[k - 1].move.is_rotation:
        k -= 1
    return k


def test_simulated_solves_split_where_they_were_made():
    rng = np.random.default_rng(3)
    for i in range(24):
        cross = FACES[i % 6]
        solve = simulate_solve(rng, cross=cross)
        held = solve.hold.orient(solve.start_state)
        colour, ends = boundaries(held, solve.moves)
        made = dict(solve.stages)  # name -> moves done at its end
        pairs = [k for name, k in solve.stages if name.startswith("pair")]
        assert colour == cross
        assert ends[1] == made["cross"]
        assert set(ends[2:5]) <= {made["cross"], *pairs}  # pairs end where a pair was made
        assert ends[5] == pairs[-1]
        # An algorithm ending in a rotation is done before it; the rotation starts the next.
        assert ends[6] == without_trailing_rotations(solve.moves, made.get("OLL", pairs[-1]))
        assert ends[7] == len(solve.moves)
        t0 = solve.moves[0].start - 0.3
        check_shape(stages(held, solve.moves, t0), solve.moves, t0)


def _conjugate(move: Move, rotation: str) -> Move:
    """The move that, after the cube is turned by ``rotation``, does what ``move`` did."""
    labels = "".join(chr(0x100 + i) for i in range(54))  # every sticker its own
    goal = apply_sequence(apply_sequence(labels, [move]), rotation)
    turned = apply_sequence(labels, rotation)
    return next(m for m in MOVES if apply_sequence(turned, [m]) == goal)


def test_cross_on_top_counts_the_same():
    solve = simulate_solve(np.random.default_rng(8), cross="U")
    held = solve.hold.orient(solve.start_state)
    upside = apply_sequence(held, "x2")
    moves = [TimedMove(_conjugate(m.move, "x2"), m.start, m.end) for m in solve.moves]
    colour, ends = boundaries(upside, moves)
    assert (colour, ends) == boundaries(held, solve.moves)
    at_cross = apply_sequence(upside, [m.move for m in moves[: ends[1]]])
    assert at_cross[4] == colour and set(at_cross[1:9:2]) == {colour}  # the cross is on top


def test_pll_only_skips_the_rest():
    t_perm = "R U R' U' R' F R2 U' R' U' R U R' F'"
    moves = timed(t_perm)
    colour, ends = boundaries(before(t_perm), moves)
    assert colour == "D" and ends == [0, 0, 0, 0, 0, 0, 0, 14]
    out = stages(before(t_perm), moves, t0=0.4)
    check_shape(out, moves, 0.4)
    assert [s["moves"] for s in out] == [0, 0, 0, 0, 0, 0, 14]
    pll = out[-1]
    assert pll["start"] == 0.0 and pll["recognition"] == pytest.approx(0.6)
    assert pll["end"] == pytest.approx(moves[-1].end - 0.4)
    assert pll["tps"] == pytest.approx(14 / pll["end"])


def test_two_pairs_at_once_and_an_oll_skip():
    text = "F R2 F' R2 U"
    held, moves = before(text), timed(text)
    seen = [apply_sequence(held, [m.move for m in moves[:i]]) for i in range(6)]
    assert cross_done(seen[0]) and slots_done(seen[0]) == 2
    assert slots_done(seen[3]) < 4 and slots_done(seen[4]) == 4  # R2 makes both
    assert len(set(seen[4][:9])) == 1 and not is_solved(seen[4])  # top oriented, needs a U
    out = stages(held, moves, t0=0.5)
    check_shape(out, moves, 0.5)
    assert [s["moves"] for s in out] == [0, 0, 0, 4, 0, 0, 1]
    assert [s["range"] for s in out][3:] == [[0, 4], [4, 4], [4, 4], [4, 5]]


def test_times_tps_and_recognition():
    moves = [
        TimedMove(Move.parse("R"), 1.0, 1.2),
        TimedMove(Move.parse("U"), 1.5, 1.6),
        TimedMove(Move.parse("R'"), 1.7, 1.9),
    ]
    out = stages(before("R U R'"), moves, t0=0.5)
    check_shape(out, moves, 0.5)
    f2l4 = out[4]
    assert f2l4["range"] == [0, 3] and f2l4["moves"] == 3
    assert (f2l4["start"], f2l4["end"]) == (0.0, pytest.approx(1.4))
    assert f2l4["recognition"] == pytest.approx(0.5) and f2l4["tps"] == pytest.approx(3 / 1.4)
    assert [s["moves"] for s in out] == [0, 0, 0, 0, 3, 0, 0]  # OLL and PLL skipped
    assert stages(before("R U R'"), moves)[4]["recognition"] == 0.0  # t0: the first move


def test_rotations_wide_moves_and_slices():
    text = "y Rw U R' U' M' x' U2 S"
    moves = timed(text)
    out = stages(before(text), moves)
    assert out is not None and out[-1]["range"][1] == len(moves)
    assert sum(s["moves"] for s in out) == move_count(moves, "STM")


def test_none_unless_the_moves_end_solved():
    assert stages(before("R U R'"), timed("R U")) is None
    assert stages(before("R U R'"), []) is None
    assert stages(None, timed("R")) is None
    assert stages("U" * 54, timed("R")) is None  # not a cube


def test_a_last_layer_skip_keeps_the_cross_colour():
    # The same cross and pairs from a start whose last layer is solved by them: no OLL, no PLL.
    # Just before a last pair's final turn the cube is solved but for that face, which must not
    # make the opposite colour the cross.
    rng = np.random.default_rng(5)
    for i in range(6):
        solve = simulate_solve(rng, cross=FACES[i])
        pairs = [k for name, k in solve.stages if name.startswith("pair")]
        moves = solve.moves[: pairs[-1]]
        held = apply_sequence(SOLVED, invert_sequence([m.move for m in moves]))
        colour, ends = boundaries(held, moves)
        full = boundaries(solve.hold.orient(solve.start_state), solve.moves)[1]
        assert colour == "D"  # held at the bottom (this start is named as held)
        assert ends == [*full[:6], len(moves), len(moves)]
