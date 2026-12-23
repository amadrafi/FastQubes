import numpy as np
import pytest

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.moves.hold import HOLD_INDEX, HOLDS, Hold, Sighting
from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import SOLVED, apply_sequence, is_solved
from mlcube.ui.replay import outcome


def test_there_are_24_holds_and_each_puts_its_centres_where_it_says():
    assert len(set(HOLDS)) == 24 == len(HOLD_INDEX)
    for h in HOLDS:
        state = h.orient(SOLVED)
        assert state[4] == h.up == h.face("U") and state[22] == h.front == h.face("F")
        assert Hold.of(state) == h and Hold.parse(str(h)) == h and is_solved(state)


def test_opposite_faces_cannot_be_up_and_in_front():
    with pytest.raises(ValueError):
        Hold("U", "D")


def test_moves_carry_the_hold_along():
    assert Hold().turned("y") == Hold("U", "R")
    assert Hold().turned("x") == Hold("F", "D")
    assert Hold().turned("R") == Hold()
    assert Hold().turned("Rw") == Hold().turned("x")  # the centres follow the middle layer
    assert Hold().turned("M") == Hold().turned("x'")


def test_moves_in_another_hold_turn_the_layer_where_it_is_held():
    """Yellow up, the same front: the solver's R is the scan's L."""
    held = Hold("D", "F").orient(SOLVED)
    assert apply_sequence(held, "R") == Hold("D", "F").orient(apply_sequence(SOLVED, "L"))


def test_record_knows_whether_its_moves_solve_the_cube(tmp_path):
    moves = parse_sequence("R U Rw' y M' U2 S")
    held = apply_sequence(Hold("D", "R").orient(SOLVED), invert_sequence(moves))
    # As the scan would name it: turned back to its own orientation.
    back = invert_sequence(parse_sequence(Hold.of(held).rotations))
    timed = [TimedMove(m, i * 0.2, i * 0.2 + 0.1) for i, m in enumerate(moves)]
    wrong = [*timed[:3], TimedMove(Move("F"), 0.7, 0.75), *timed[3:]]
    record = SolveRecord(
        moves=wrong, start_state=apply_sequence(held, back), hold=Hold.of(held), solved=True,
        healed=timed, healing={"confidence": 0.9}, trace="a.npz",
    )  # fmt: skip
    assert record.solves() and not record.solves(wrong) and record.best_moves == timed
    record.save(tmp_path / "s.json")
    assert SolveRecord.load(tmp_path / "s.json") == record


def test_healed_moves_are_replayed_from_the_hold_healing_found():
    """The colours suggested one hold, healing found another: its moves solve from its own."""
    moves = parse_sequence("R U F' L2 D")
    held = apply_sequence(Hold("D", "L").orient(SOLVED), invert_sequence(moves))
    start = apply_sequence(held, invert_sequence(parse_sequence(Hold.of(held).rotations)))
    timed = [TimedMove(m, i * 0.2, i * 0.2 + 0.1) for i, m in enumerate(moves)]
    record = SolveRecord(
        moves=timed[1:], start_state=start, hold=Hold("D", "F"), healed=timed,
        healing={"solves": True, "hold": "DL"},
    )  # fmt: skip
    assert record.hold_for(record.healed) == Hold("D", "L") and record.held_state == held
    assert record.hold_for(record.moves) == record.hold == Hold("D", "F")
    assert record.solves() and not record.solves(record.moves)
    result = outcome(record, record.healed)
    assert result.solved and result.start == held and not result.found


def test_old_records_still_load():
    old = {"version": 1, "start_state": SOLVED, "moves": [{"move": "R", "start": 0, "end": 1}]}
    record = SolveRecord.from_dict(old)
    assert record.hold is None and record.healed is None and record.solved is None
    assert record.solves() is False


def test_trace_round_trip(tmp_path):
    logp = np.full(24, np.log(0.1 / 23))
    logp[HOLD_INDEX[Hold("D", "L")]] = np.log(0.9)
    up = np.log(np.full((9, 6), 1 / 6))
    trace = SolveTrace(
        times=np.arange(5) / 60 + 1e5,
        probs=np.eye(55)[:5],
        features=np.ones((5, 8)),
        sightings=[Sighting(0.1, logp, up), Sighting(0.2, logp)],
        models="turn_v6 seq_v3",
    )
    trace.save(tmp_path / "t.npz")
    back = SolveTrace.load(tmp_path / "t.npz")
    assert np.array_equal(back.times, trace.times) and np.array_equal(back.probs, trace.probs)
    assert back.sightings[0].hold == Hold("D", "L") and back.sightings[1].up_logp is None
    assert back.sightings[0].certainty == pytest.approx(0.9, abs=1e-3)
    assert np.allclose(back.sightings[0].up_logp, up) and back.models == trace.models


def test_timer_fields_round_trip_and_the_result_counts_penalties(tmp_path):
    check = {"mode": "scramble"}
    record = SolveRecord(time=11.5, penalty="+2", scramble="R U", session="s1", inspection=9.1,
                         video="a.mp4", video_start=3.0, start_check=check)  # fmt: skip
    record.save(tmp_path / "r.json")
    assert SolveRecord.load(tmp_path / "r.json") == record and record.result == 13.5
    assert SolveRecord(time=9.0, penalty="DNF").result == float("inf")
    assert SolveRecord().result is None
    with pytest.raises(ValueError):
        SolveRecord(penalty="+4")


def test_trace_keeps_every_sticker_seen_and_how_it_was_read(tmp_path):
    logp = np.log(np.full(24, 1 / 24))
    faces = np.full((54, 6), np.nan)
    faces[[4, 13, 22]] = np.log(np.full(6, 1 / 6))
    trace = SolveTrace(times=np.arange(3.0), probs=np.eye(55)[:3], motion=np.array([0.0, 1.5, 0.2]),
                       sightings=[Sighting(0.5, logp, None, faces), Sighting(0.7, logp)],
                       source="video", tta=8)  # fmt: skip
    trace.save(tmp_path / "t.npz")
    back = SolveTrace.load(tmp_path / "t.npz")
    assert back.source == "video" and back.tta == 8 and np.allclose(back.motion, trace.motion)
    f = back.sightings[0].facelets
    assert np.isnan(f[0]).all() and np.allclose(f[13], np.log(1 / 6), atol=1e-3)
    assert back.sightings[1].facelets is None
    old = SolveTrace(times=np.arange(2.0), probs=np.eye(55)[:2])
    old.save(tmp_path / "o.npz")
    assert SolveTrace.load(tmp_path / "o.npz").source == "live"
