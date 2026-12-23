"""Copying solves in from another folder: nothing overwritten, the source untouched."""

import json
from datetime import datetime, timedelta

import pytest

from mlcube.analytics.history import LEGACY, Sessions, SolveHistory
from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.transfer import import_solves, too_many_videos

START = datetime(2026, 12, 19, 12, 0, 0)


def _solve(folder, minutes, session, time, video=True):
    record = SolveRecord(moves=[], session=session, time=time)
    path = SolveHistory(folder).add(record, when=START + timedelta(minutes=minutes))
    if video:
        record.video = f"{path.stem}.mp4"
        SolveHistory(folder).update(path, record)
        (folder / record.video).write_bytes(b"film" * 100)
        (folder / f"{path.stem}.video.npz").write_bytes(b"trace")
        (folder / f"{path.stem}.frames.npy").write_bytes(b"times")
    return path


@pytest.fixture
def folders(tmp_path):
    source, target = tmp_path / "from", tmp_path / "to"
    ours, theirs = Sessions(source), Sessions(target)
    oh = ours.create("OH")
    _solve(source, 0, None, None, video=False)  # from before sessions
    _solve(source, 1, "s1", 11.0)
    _solve(source, 2, oh, 22.0)
    theirs.create("4x4")
    return source, target


def _files(folder):
    return {p.name: (p.read_bytes(), p.stat().st_mtime_ns) for p in folder.iterdir()}


def test_solves_come_with_their_files_and_sessions_by_name(folders):
    source, target = folders
    before = _files(source)
    got = import_solves(source, target)
    assert got == {"added": 3, "already": 0, "unreadable": 0, "videos": 2}
    assert _files(source) == before
    sessions = {s["name"]: s for s in Sessions(target).list()}
    assert {n: s["count"] for n, s in sessions.items()} == {
        "Main": 1, "4x4": 0, "OH": 1, "Before timer": 1}  # fmt: skip
    assert Sessions(target).current == sessions["OH"]["id"]  # the current one was empty
    newest = SolveHistory(target).entries(sessions["OH"]["id"])[0]
    assert newest.record.time == 22.0 and newest.record.session != "s2"  # theirs is 4x4's
    assert (target / newest.record.video).read_bytes() == b"film" * 100
    assert (target / f"{newest.path.stem}.video.npz").exists()
    assert (target / f"{newest.path.stem}.frames.npy").exists()
    assert not [p for p in target.iterdir() if ".part" in p.name]


def test_again_copies_only_what_is_new_and_changes_nothing(folders):
    source, target = folders
    import_solves(source, target)
    path = next(p for p in target.glob("solve_*.json") if json.loads(p.read_text())["time"] == 11.0)
    record = SolveRecord.load(path)
    record.penalty = "+2"
    SolveHistory(target).update(path, record)
    (target / record.video).write_bytes(b"ours")
    Sessions(target).select(LEGACY)
    _solve(source, 3, "s1", 33.0)
    assert import_solves(source, target)["added"] == 1
    assert import_solves(source, target) == {"added": 0, "already": 4, "unreadable": 0, "videos": 0}
    assert SolveRecord.load(path).penalty == "+2"
    assert (target / record.video).read_bytes() == b"ours"
    assert Sessions(target).current == LEGACY  # not moved: it has solves


def test_folders_without_solves_are_refused(folders, tmp_path):
    source, target = folders
    with pytest.raises(ValueError, match="no solves"):
        import_solves(target, tmp_path / "third")
    with pytest.raises(ValueError, match="already"):
        import_solves(source, source)
    with pytest.raises(ValueError, match="not a folder"):
        import_solves(tmp_path / "nowhere", target)
    (source / "solve_20261219_130000.json").write_text("{broken")
    assert import_solves(source, target)["unreadable"] == 1


def test_videos_over_the_limit_are_noticed(folders):
    source, target = folders
    got = import_solves(source, target)
    assert too_many_videos(got, target, 1e-7)
    assert not too_many_videos(got, target, 0) and not too_many_videos(got, target, 5)
    assert not too_many_videos({"videos": 0}, target, 1e-7)
