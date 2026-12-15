import math

import pytest

from mlcube.analytics.solve import LiveTPS, SolveRecord, move_cost, move_count, pauses
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.turns import TimedMove

# R U M2 | pause | Rw' x F2, with hand-picked times.
TIMES = [(0.0, 0.1), (0.15, 0.25), (0.3, 0.45), (1.0, 1.1), (1.15, 1.25), (1.3, 1.5)]
MOVES = [
    TimedMove(m, s, e) for m, (s, e) in zip(parse_sequence("R U M2 Rw' x F2"), TIMES, strict=True)
]


@pytest.mark.parametrize(
    "token, htm, qtm, stm, etm",
    [
        ("R", 1, 1, 1, 1),
        ("R2", 1, 2, 1, 1),
        ("M", 2, 2, 1, 1),
        ("M2", 2, 4, 1, 1),
        ("Rw'", 1, 1, 1, 1),
        ("Rw2", 1, 2, 1, 1),
        ("y", 0, 0, 0, 1),
    ],
)
def test_move_cost(token, htm, qtm, stm, etm):
    m = Move.parse(token)
    assert [move_cost(m, k) for k in ("HTM", "QTM", "STM", "ETM")] == [htm, qtm, stm, etm]


def test_counts():
    assert [move_count(MOVES, k) for k in ("HTM", "QTM", "STM", "ETM")] == [6, 9, 5, 6]
    with pytest.raises(ValueError):
        move_count(MOVES, "OBTM")


def test_stats():
    rec = SolveRecord(MOVES, start=-0.5, end=1.6)
    s = rec.stats()
    assert (s.htm, s.qtm, s.stm, s.etm) == (6, 9, 5, 6)
    assert math.isclose(s.move_time, 1.5) and math.isclose(s.solve_time, 2.1)
    assert math.isclose(s.tps, 5 / 1.5) and math.isclose(s.tps_etm, 6 / 1.5)
    assert math.isclose(s.solve_tps, 5 / 2.1) and math.isclose(s.solve_tps_etm, 6 / 2.1)
    assert [p.after for p in s.pauses] == [2]
    assert math.isclose(s.longest_pause, 0.55) and math.isclose(s.pause_time, 0.55)
    assert math.isclose(s.execution_tps, 5 / 0.95)
    assert pauses(MOVES, threshold=0.6) == []


def test_unknown_times_and_empty_solves():
    s = SolveRecord(MOVES).stats()
    assert s.solve_time is None and s.solve_tps is None and s.tps is not None
    empty = SolveRecord().stats()
    assert (empty.stm, empty.move_time, empty.tps, empty.longest_pause) == (0, 0.0, None, 0.0)


def test_corner_cut_moves_have_no_gap():
    overlapping = [TimedMove(Move.parse("R"), 0.0, 0.1), TimedMove(Move.parse("U"), 0.08, 0.2)]
    rec = SolveRecord(overlapping)
    assert rec.stats().pauses == [] and math.isclose(rec.move_time, 0.2)


def test_json_round_trip(tmp_path):
    rec = SolveRecord(
        MOVES, start=-0.5, end=1.6, start_state="U" * 54, view="top_down", video="clip_1.mp4"
    )
    assert SolveRecord.from_json(rec.to_json()) == rec
    path = tmp_path / "solve.json"
    rec.save(path)
    assert SolveRecord.load(path) == rec
    assert SolveRecord.from_dict({"moves": []}) == SolveRecord()
    with pytest.raises(ValueError):
        SolveRecord.from_dict({"version": 99, "moves": []})


def test_live_tps():
    live = LiveTPS(window=1.0)
    assert live.rolling() == 0.0 and live.overall() == 0.0
    moves = [TimedMove(Move.parse("R"), 0.2 * i, 0.2 * i + 0.1) for i in range(10)]
    live.add(moves[0])
    assert math.isclose(live.rolling(0.1), 10.0)  # one move in its first 0.1 s
    live.extend(moves[1:])
    assert live.count == 10
    assert math.isclose(live.rolling(1.95), 5.0)  # ends 1.1 .. 1.9 in the last second
    assert math.isclose(live.overall(1.95), 10 / 1.95)
    assert math.isclose(live.overall(), 10 / 1.9)  # default now: the latest move's end
    assert live.rolling(5.0) == 0.0  # a long pause reads zero
    live.add(TimedMove(Move.parse("y"), 2.0, 2.1))  # rotations do not count in STM
    assert live.count == 10


def test_live_tps_from_timer_start_and_reset():
    live = LiveTPS(window=2.0, metric="ETM", start=-1.0)
    live.add(TimedMove(Move.parse("y"), 0.0, 0.1))
    assert math.isclose(live.overall(1.0), 0.5)  # 1 move since the timer started at -1
    assert math.isclose(live.rolling(1.0), 0.5)  # window capped at the 2 s since the start
    live.reset()
    assert live.count == 0 and live.rolling(1.0) == 0.0
