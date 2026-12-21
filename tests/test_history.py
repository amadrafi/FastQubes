import json
from datetime import datetime

import numpy as np

from mlcube.analytics.history import SolveHistory
from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.moves.notation import Move
from mlcube.moves.turns import TimedMove


def record(*moves: str) -> SolveRecord:
    timed = [TimedMove(Move.parse(m), i * 0.3, i * 0.3 + 0.1) for i, m in enumerate(moves)]
    return SolveRecord(moves=timed, start=0.0, end=len(moves) * 0.3, view="overhead")


def test_add_saves_at_once_with_unique_names(tmp_path):
    history = SolveHistory(tmp_path / "solves")
    when = datetime(2026, 12, 18, 10, 15, 0)
    a = history.add(record("R", "U"), when=when)
    b = history.add(record("F"), when=when)
    assert a.name == "solve_20261218_101500.json"
    assert b.name == "solve_20261218_101500_01.json"
    assert SolveRecord.load(a).moves[1].move == Move.parse("U")
    assert not list((tmp_path / "solves").glob(".*"))  # no part files left


def test_trace_is_saved_beside_the_record(tmp_path):
    history = SolveHistory(tmp_path)
    trace = SolveTrace(times=np.arange(5.0), probs=np.full((5, 3), 0.25))
    path = history.add(record("R"), trace)
    assert SolveRecord.load(path).trace == path.with_suffix(".npz").name
    loaded = history.load_trace(path)
    assert loaded is not None and np.allclose(loaded.times, np.arange(5.0))
    assert history.load_trace(history.add(record("U"))) is None


def test_entries_newest_first_and_broken_files_skipped(tmp_path):
    history = SolveHistory(tmp_path)
    # an old-format file (version 1, no hold): its date comes from its name
    old = {"version": 1, "start": 0, "end": 1, "start_state": None, "view": "facing",
           "video": None, "moves": [{"move": "R", "start": 0.0, "end": 0.2}]}  # fmt: skip
    (tmp_path / "solve_20261217_131755_03.json").write_text(json.dumps(old))
    (tmp_path / "solve_20261217_131755_04.json").write_text(json.dumps(old))
    history.add(record("U"), when=datetime(2026, 12, 18, 9, 0, 0))
    (tmp_path / "solve_20261218_100000.json").write_text("{not json")
    (tmp_path / "solve_20261218_110000.json").write_text('{"moves": [{"move": "Q"}]}')
    entries = history.entries()
    assert [e.path.name for e in entries] == [
        "solve_20261218_090000.json",
        "solve_20261217_131755_04.json",
        "solve_20261217_131755_03.json",
    ]
    assert entries[1].when == datetime(2026, 12, 17, 13, 17, 55) and entries[1].number == 4
    assert entries[1].record.hold is None
    assert len(history.notes) == 2 and all("solve_20261218" in n for n in history.notes)


def test_update_replaces_a_record(tmp_path):
    history = SolveHistory(tmp_path)
    path = history.add(record("R", "U"))
    healed = record("R", "U'")
    healed.healed, healed.healing = healed.moves, {"confidence": 0.9}
    history.update(path, healed)
    (entry,) = history.entries()
    assert entry.record.healing == {"confidence": 0.9}
    assert [str(m.move) for m in entry.record.healed] == ["R", "U'"]


def test_missing_or_empty_folder(tmp_path):
    assert SolveHistory(tmp_path / "nothing").entries() == []
    assert SolveHistory(tmp_path).entries() == []
