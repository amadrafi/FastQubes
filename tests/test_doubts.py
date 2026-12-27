import pytest

from mlcube.analytics.doubts import doubts, mark
from mlcube.analytics.solve import SolveRecord, TimedMove

T0 = 1000.0


def _record(spans, **healing):
    moves = [TimedMove("R", T0 + i, T0 + i + 0.2) for i in range(20)]
    info = {"status": "unsure", "verification": {"unsure": spans}, **healing}
    return SolveRecord(moves, start=T0, healed=moves, healing=info)


def test_short_stretches_are_asked_about_and_long_ones_are_a_share():
    record = _record([[T0 + 1, T0 + 2.2], [T0 + 4.5, T0 + 4.8], [T0 + 10, T0 + 17.2]])
    got = doubts(record, T0)
    assert got["moments"] == [{"start": 1.0, "end": 2.2, "first": 1, "last": 2, "mark": None}]
    assert got["wide"] == 0.4  # 8 of 20; where no move is there is nothing to show


def test_nothing_to_ask_without_healed_moves():
    record = _record([[T0, T0 + 1]])
    record.healed = None
    assert doubts(record, T0) is None
    assert doubts(SolveRecord([], healing=None), 0.0) is None
    assert doubts(_record([]), T0) == {"moments": [], "wide": 0.0}


def test_marks_are_saved_changed_and_taken_back():
    record = _record([[T0 + 1, T0 + 1.2], [T0 + 5, T0 + 5.2]])
    mark(record, T0, 5.0, "wrong")
    mark(record, T0, 1.0, "right")
    record = SolveRecord.from_dict(record.to_dict())  # as saved
    assert [m["mark"] for m in doubts(record, T0)["moments"]] == ["right", "wrong"]
    mark(record, T0, 1.0, "wrong")
    mark(record, T0, 5.0, "")
    assert [m["mark"] for m in doubts(record, T0)["moments"]] == ["wrong", None]
    for start, said in ((3.0, "right"), (1.0, "maybe")):
        with pytest.raises(ValueError):
            mark(record, T0, start, said)
