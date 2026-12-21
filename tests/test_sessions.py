import json

import numpy as np
import pytest

from mlcube.analytics.history import LEGACY, Sessions, SolveHistory
from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.moves.notation import Move
from mlcube.moves.turns import TimedMove


def save(history: SolveHistory, session: str | None, video: bool = False):
    record = SolveRecord(moves=[TimedMove(Move.parse("R"), 0.0, 0.1)], time=1.0, session=session)
    path = history.add(record)
    if video:
        path.with_suffix(".mp4").write_bytes(b"video")
        record.video = path.with_suffix(".mp4").name
        history.update(path, record)
    return path


def test_a_new_folder_gets_main(tmp_path):
    sessions = Sessions(tmp_path / "solves")
    data = json.loads((tmp_path / "solves" / "sessions.json").read_text())
    assert data["current"] == "s1" and [s["name"] for s in data["sessions"]] == ["Main"]
    assert sessions.current == "s1"
    (main,) = sessions.list()
    assert (main["id"], main["name"], main["count"]) == ("s1", "Main", 0) and main["created"]
    assert not list((tmp_path / "solves").glob(".*"))  # no part file left


def test_create_rename_select(tmp_path):
    sessions = Sessions(tmp_path)
    oh = sessions.create("  One   handed ")
    assert oh == "s2" and sessions.current == oh
    sessions.rename(oh, "OH")
    sessions.select("s1")
    assert sessions.current == "s1"
    assert [(s["id"], s["name"]) for s in Sessions(tmp_path).list()] == [("s1", "Main"), (oh, "OH")]
    with pytest.raises(KeyError):
        sessions.select("s9")
    with pytest.raises(KeyError):
        sessions.rename("s9", "x")
    with pytest.raises(ValueError):
        sessions.create("   ")


def test_entries_by_session_and_legacy(tmp_path):
    history, sessions = SolveHistory(tmp_path), Sessions(tmp_path)
    old = save(history, None)
    a = save(history, "s1")
    oh = sessions.create("OH")
    b = save(history, oh)
    (tmp_path / "settings.json").write_text("{}")
    assert {e.path for e in history.entries()} == {old, a, b} and history.notes == []
    assert [e.path for e in history.entries("s1")] == [a]
    assert [e.path for e in history.entries(oh)] == [b]
    assert [e.path for e in history.entries(LEGACY)] == [old]
    listed = {s["id"]: s for s in sessions.list()}
    assert list(listed) == ["s1", oh, LEGACY]
    assert listed[LEGACY]["name"] == "Before timer" and listed[LEGACY]["count"] == 1
    assert listed["s1"]["count"] == 1 and listed[oh]["count"] == 1
    sessions.select(LEGACY)
    assert sessions.current == LEGACY
    with pytest.raises(ValueError):
        sessions.rename(LEGACY, "Old")


def test_delete_a_session_and_its_solves(tmp_path):
    history, sessions = SolveHistory(tmp_path), Sessions(tmp_path)
    keep = save(history, "s1", video=True)
    oh = sessions.create("OH")
    gone = save(history, oh, video=True)
    assert gone.with_suffix(".mp4").exists()
    sessions.delete(oh)
    assert not gone.exists() and not gone.with_suffix(".mp4").exists()
    assert keep.exists() and keep.with_suffix(".mp4").exists()
    assert sessions.current == "s1" and [s["id"] for s in sessions.list()] == ["s1"]
    with pytest.raises(KeyError):
        sessions.delete(oh)


def test_delete_legacy_and_the_last_session(tmp_path):
    history, sessions = SolveHistory(tmp_path), Sessions(tmp_path)
    old = save(history, None)
    sessions.delete(LEGACY)
    assert not old.exists() and [s["id"] for s in sessions.list()] == ["s1"]
    save(history, "s1")
    sessions.delete("s1")
    assert history.entries() == []
    (fresh,) = sessions.list()
    assert fresh["name"] == "Main" and sessions.current == fresh["id"]


def test_a_broken_sessions_file_is_not_overwritten(tmp_path):
    (tmp_path / "sessions.json").write_text("{not json")
    with pytest.raises(ValueError):
        Sessions(tmp_path)
    assert (tmp_path / "sessions.json").read_text() == "{not json"


def test_deleting_a_solve_keeps_files_elsewhere(tmp_path):
    history = SolveHistory(tmp_path / "solves")
    clip = tmp_path / "clip.mp4"  # older records name the clip they were read from
    clip.write_bytes(b"clip")
    record = SolveRecord(moves=[TimedMove(Move.parse("R"), 0.0, 0.1)], video=str(clip))
    path = history.add(record, SolveTrace(times=np.arange(3.0), probs=np.full((3, 2), 0.5)))
    path.with_suffix(".mp4").write_bytes(b"video")
    history.delete(path)
    assert list(path.parent.iterdir()) == [] and clip.exists()


def test_delete_also_removes_the_video_reading_and_frame_times(tmp_path):
    from mlcube.analytics.history import SolveHistory
    from mlcube.analytics.solve import SolveRecord

    history = SolveHistory(tmp_path)
    path = history.add(SolveRecord(time=10.0))
    extra = [path.with_name(path.stem + end) for end in (".mp4", ".video.npz", ".frames.npy")]
    for f in extra:
        f.write_bytes(b"x")
    (tmp_path / "queue.json").write_text("[]")
    assert [e.path for e in history.entries()] == [path] and not history.notes
    history.delete(path)
    assert not path.exists() and not any(f.exists() for f in extra)
