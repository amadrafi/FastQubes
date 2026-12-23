"""Copies solves from one folder to another: into the Mac app from a checkout, or from a backup.

    import_solves("runs/solves", "~/Library/Application Support/FastQubes/solves")

Only what the target lacks is copied; nothing in it is overwritten and the source is not touched.
Sessions go by name: solves of a session "OH" join the target's "OH", made when there is none.
"""

from __future__ import annotations

import ctypes
import json
import os
import shutil
from pathlib import Path

from mlcube.analytics.history import (
    _NOT_SOLVES,
    LEGACY,
    SESSIONS_FILE,
    Sessions,
    SolveHistory,
)
from mlcube.analytics.solve import SolveRecord

SIDE_FILES = (".npz", ".mp4", ".video.npz", ".frames.npy")  # beside a record, named after it


def _copy(source: Path, target: Path) -> None:
    """A copy that appears whole or not at all. On one APFS disk it takes no time and no space (a
    clone: the two files share their blocks until one changes)."""
    part = target.with_name(f".{target.name}.part")
    part.unlink(missing_ok=True)
    try:
        if not _clone(source, part):
            shutil.copy2(source, part)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)


def _clone(source: Path, target: Path) -> bool:
    try:
        clonefile = ctypes.CDLL(None, use_errno=True).clonefile
    except AttributeError:  # not macOS
        return False
    return clonefile(os.fsencode(source), os.fsencode(target), 0) == 0


def _session_names(folder: Path) -> dict[str, str]:
    try:
        listed = json.loads((folder / SESSIONS_FILE).read_text())["sessions"]
        return {str(s["id"]): str(s["name"]) for s in listed}
    except (OSError, ValueError, KeyError, TypeError):
        return {}


def import_solves(source: str | Path, target: str | Path) -> dict:
    """``{"added", "already", "unreadable", "videos"}``: how many solves were copied, were there
    before, or could not be read, and how many of the copied have a video. The session of the
    newest copied solve becomes current when the current one is empty. ValueError when ``source``
    holds no solves."""
    source, target = Path(source).expanduser(), Path(target).expanduser()
    if not source.is_dir():
        raise ValueError(f"{source} is not a folder")
    target.mkdir(parents=True, exist_ok=True)
    if source.resolve() == target.resolve():
        raise ValueError("these are the solves shown here already")
    records = [
        p for p in sorted(source.glob("*.json"))
        if not p.name.startswith(".") and p.name not in _NOT_SOLVES
    ]  # fmt: skip
    names, sessions = _session_names(source), Sessions(target)
    ids = {s["name"]: s["id"] for s in sessions.list() if s["id"] != LEGACY}
    before = sessions.current
    out, newest = {"added": 0, "already": 0, "unreadable": 0, "videos": 0}, None
    for path in records:
        try:
            record = SolveRecord.load(path)
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            out["unreadable"] += 1
            continue
        if (target / path.name).exists():
            out["already"] += 1
            continue
        if record.session:
            name = names.get(record.session, "Imported")
            if name not in ids:
                ids[name] = sessions.create(name)
            record.session = ids[name]
        files = {f"{path.stem}{end}" for end in SIDE_FILES}
        files |= {n for n in (record.trace, record.video) if n and Path(n).name == n}
        for name in sorted(files - {path.name}):
            if (source / name).is_file() and not (target / name).exists():
                _copy(source / name, target / name)
        SolveHistory(target).update(target / path.name, record)  # last: a solve is there or not
        out["added"] += 1
        out["videos"] += (target / f"{path.stem}.mp4").exists()
        newest = record.session or LEGACY
    if not records or out["unreadable"] == len(records):
        raise ValueError(f"no solves in {source}")
    counts = {s["id"]: s["count"] for s in sessions.list()}
    sessions.select(before if counts.get(before) or newest is None else newest)
    return out


def too_many_videos(got: dict, folder: str | Path, limit_gb: float) -> bool:
    """After an import: whether the videos no longer fit in the limit, so that the next solve
    would delete the oldest, copies and all."""
    size = sum(p.stat().st_size for p in Path(folder).glob("*.mp4"))
    return bool(limit_gb and got["videos"] and size > limit_gb * 1e9)
