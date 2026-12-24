import numpy as np
import pytest

from mlcube.analytics.breakdown import (
    SKIP,
    breakdown,
    oll_case,
    pauses_within,
    picture,
    pll_case,
)
from mlcube.analytics.cfop import stages
from mlcube.analytics.solve import SolveRecord
from mlcube.data.cfop import OLL, PLL, simulate_solve
from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import SOLVED, apply_sequence

TURNS = ("", "U", "U2", "U'")
SPINS = ("", "y", "y2", "y'")


def _before(text: str) -> str:
    return apply_sequence(SOLVED, invert_sequence(parse_sequence(text)))


def _move(start: float, end: float, name: str = "R") -> TimedMove:
    return TimedMove(Move.parse(name), start, end)


@pytest.mark.parametrize("name", OLL)
def test_every_oll_algorithm_solves_the_case_it_is_listed_under(name):
    for i, alg in enumerate(OLL[name]):
        turn, spin = TURNS[i % 4], SPINS[(i + 1) % 4]
        # seen from another side, the top turned, and whatever PLL is left
        held = apply_sequence(_before(f"{alg} {PLL['T'][0]}"), f"{turn} {spin}".strip())
        assert oll_case(held) == name


@pytest.mark.parametrize("name", PLL)
def test_every_pll_algorithm_solves_the_case_it_is_listed_under(name):
    for alg in PLL[name]:
        for turn in TURNS:
            for spin in SPINS:
                before = _before(f"{alg} {turn}".strip())
                assert pll_case(apply_sequence(before, f"{turn} {spin}".strip())) == name


def test_skips_and_cubes_that_are_no_last_layer():
    for turn in TURNS:
        assert oll_case(apply_sequence(SOLVED, turn)) == SKIP
        assert pll_case(apply_sequence(SOLVED, turn)) == SKIP
    assert pll_case(_before(OLL["26"][0])) is None  # not oriented yet
    assert oll_case(_before("R U R' U' F D")) is None


def test_pauses_are_the_time_no_turn_is_under_way():
    moves = [_move(1.0, 1.1), _move(1.2, 1.3), _move(2.0, 2.1), _move(2.5, 2.6)]
    assert pauses_within(moves, 0.0, 5.0) == [(0.0, 1.0), (1.3, 2.0), (2.1, 2.5)]
    # out of order and overlapping, as healed moves can be: the same pauses, each once
    mixed = [moves[2], moves[0], moves[3], moves[1], _move(1.0, 1.25)]
    assert pauses_within(mixed, 0.0, 5.0) == pauses_within(moves, 0.0, 5.0)
    # a turn of the cube in inspection is no part of the solve, nor is what follows its end
    early = [_move(-7.2, -7.1, "x"), *moves, _move(9.0, 9.1)]
    assert pauses_within(early, 0.0, 2.55) == pauses_within(moves, 0.0, 2.55)
    assert pauses_within([], 0.0, 5.0) == []


def _record(text: str, start: float = 100.0, step: float = 0.2, **kw) -> SolveRecord:
    moves = [
        TimedMove(m, start + i * step, start + i * step + 0.1)
        for i, m in enumerate(parse_sequence(text))
    ]
    end = moves[-1].end + 0.1
    return SolveRecord(moves=moves, start=start, end=end, start_state=_before(text),
                       time=end - start, **kw)  # fmt: skip


def test_breakdown_of_a_known_last_layer():
    # the last layer only, on a cube whose D is done: OLL 27, a stop of 1 s, T perm
    record = _record(f"{OLL['27'][0]} {PLL['T'][0]}")
    n = len(parse_sequence(OLL["27"][0]))
    late = [m if i < n else TimedMove(m.move, m.start + 1, m.end + 1)
            for i, m in enumerate(record.moves)]  # fmt: skip
    record.moves, record.time = late, record.time + 1
    out = breakdown(record)
    assert (out["oll"], out["pll"]) == ("27", "T")
    assert out["cross_best"] == 0 and out["rotations"] == 0
    assert [s["moves"] for s in out["stages"]] == [0, 0, 0, 0, 0, n, len(record.moves) - n]
    assert all(s["look"] is None for s in out["stages"][:5])  # nothing to recognise
    assert out["stages"][6]["look"] == pytest.approx(1.1)
    [(a, b)] = out["pauses"]
    assert b - a == pytest.approx(1.1) and a == pytest.approx(out["stages"][5]["end"])


def test_breakdown_fits_simulated_solves():
    rng = np.random.default_rng(3)
    for _ in range(6):
        solve = simulate_solve(rng)
        text = " ".join(str(m.move) for m in solve.moves)
        t0 = solve.moves[0].start - 0.5
        record = SolveRecord(moves=solve.moves, start=t0, start_state=_before(text),
                             time=solve.moves[-1].end - t0)  # fmt: skip
        held = record.start_state  # as held: these solves end with the cube turned
        out = breakdown(record, held)
        parts = stages(held, record.moves, t0)
        assert [(s["start"], s["end"], s["moves"]) for s in out["stages"]] == [
            (s["start"], s["end"], s["moves"]) for s in parts
        ]
        assert out["oll"] in {*OLL, SKIP} and out["pll"] in {*PLL, SKIP}
        assert 0 <= out["cross_best"] <= 8
        assert all(0 <= a < b <= record.time for a, b in out["pauses"])


def test_no_breakdown_unless_the_moves_solve_the_cube():
    record = _record("R U R' U'")
    record.start_state = _before("F2 D")
    assert breakdown(record) is None
    assert breakdown(SolveRecord()) is None


def test_pictures_are_of_the_case_with_yellow_on_top():
    sune = picture("oll", "27")
    assert sune["U"].count("D") == 6 and set("".join(sune.values())) == {"D", "."}
    assert sum(s.count("D") for s in sune.values()) == 9  # every yellow sticker is seen
    t = picture("pll", "T")
    assert t["U"] == "D" * 9
    assert sorted("".join(t[f] for f in "BLRF")) == sorted("BLRF" * 3)
