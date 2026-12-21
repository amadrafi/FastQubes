"""Past solves on disk: one JSON file per solve in a folder, newest first.

    history = SolveHistory("runs/solves")
    path = history.add(record, trace)     # solve_20261217_131755.json, and .npz for the trace
    for entry in history.entries():
        print(entry.when, len(entry.record.moves))

A solve is written the moment it ends, so a crash later loses nothing. Files are written next to
their final name and then renamed: a reader never sees half a file.

Sessions (``docs/design/timer-app.md``): ``sessions.json`` in the same folder lists them; each
record says its session, and records without one (saved before the timer) form ``LEGACY``.

    sessions = Sessions("runs/solves")       # makes "Main" the first time
    sid = sessions.create("OH")              # and makes it current
    history.entries(sid)                     # that session's solves, newest first
"""

from __future__ import annotations

import json
import os
import re
import threading
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace

_NAME = re.compile(r"^solve_(\d{8}_\d{6})(?:_(\d+))?$")
_STAMP = "%Y%m%d_%H%M%S"
SESSIONS_FILE = "sessions.json"
_NOT_SOLVES = {SESSIONS_FILE, "settings.json", "queue.json"}  # the timer's own files
LEGACY = "legacy"  # the session of records without one: solves from before the timer
LEGACY_NAME = "Before timer"


@dataclass(frozen=True)
class Entry:
    path: Path
    when: datetime  # from the file name, else the file's own date
    record: SolveRecord
    number: int | None = None  # the name's last part: solves saved in the same second


def _when(path: Path) -> tuple[datetime, int | None]:
    match = _NAME.match(path.stem)
    if match:
        try:
            number = None if match[2] is None else int(match[2])
            return datetime.strptime(match[1], _STAMP), number
        except ValueError:  # digits that are no date
            pass
    return datetime.fromtimestamp(path.stat().st_mtime), None


class SolveHistory:
    """The solves in ``folder`` (made by the first ``add``)."""

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.notes: list[str] = []  # files ``entries`` last skipped, and why

    def add(
        self, record: SolveRecord, trace: SolveTrace | None = None, when: datetime | None = None
    ) -> Path:
        """Save a solve now. With a trace, ``record.trace`` becomes the trace's file name."""
        self.folder.mkdir(parents=True, exist_ok=True)
        stem = base = f"solve_{when or datetime.now():{_STAMP}}"
        n = 0
        while any((self.folder / f"{stem}{end}").exists() for end in (".json", ".npz")):
            n += 1
            stem = f"{base}_{n:02d}"
        path = self.folder / f"{stem}.json"
        if trace is not None:
            target = path.with_suffix(".npz")
            part = self.folder / f".{stem}.part.npz"  # numpy insists on the ending
            try:
                trace.save(part)
                os.replace(part, target)
            finally:
                part.unlink(missing_ok=True)
            record.trace = target.name
        self._write(path, record)
        return path

    def update(self, path: str | Path, record: SolveRecord) -> None:
        """Replace a saved solve, e.g. once it is healed."""
        self._write(Path(path), record)

    @staticmethod
    def _write(path: Path, record: SolveRecord) -> None:
        part = path.with_name(f".{path.name}.part")
        try:
            record.save(part)
            os.replace(part, path)
        finally:
            part.unlink(missing_ok=True)

    def entries(self, session: str | None = None) -> list[Entry]:
        """Every readable solve, newest first; with ``session``, only that session's (``LEGACY``:
        records without one). ``notes`` says what was skipped."""
        self.notes, out = [], []
        for path in self.folder.glob("*.json") if self.folder.is_dir() else ():
            if path.name.startswith(".") or path.name in _NOT_SOLVES:
                continue
            try:
                when, number = _when(path)
                entry = Entry(path, when, SolveRecord.load(path), number)
            except (OSError, ValueError, KeyError, TypeError, AttributeError) as err:
                self.notes.append(f"{path.name}: {type(err).__name__}: {err}")
                continue
            if session is None or session_of(entry.record) == session:
                out.append(entry)
        return sorted(out, key=lambda e: (e.when, e.number or 0, e.path.name), reverse=True)

    def delete(self, path: str | Path) -> None:
        """Remove a saved solve: its record, trace and video. Only files beside the record go:
        an old record's ``video`` can name the clip it was read from, which stays."""
        path = Path(path)
        stem = path.stem
        names = {f"{stem}{end}" for end in (".npz", ".mp4", ".video.npz", ".frames.npy")}
        try:
            record = SolveRecord.load(path)
            names |= {n for n in (record.trace, record.video) if n and Path(n).name == n}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            pass  # an unreadable record still goes, with the files named after it
        for name in names - {path.name}:
            (path.parent / name).unlink(missing_ok=True)
        path.unlink(missing_ok=True)

    def load_trace(self, path: str | Path) -> SolveTrace | None:
        """The trace of the solve saved at ``path``; None if it has none."""
        path = Path(path)
        name = SolveRecord.load(path).trace
        if name is None or not (path.parent / name).exists():
            return None
        return SolveTrace.load(path.parent / name)


def session_of(record: SolveRecord) -> str:
    """The session a record belongs to; ``LEGACY`` for records saved before sessions."""
    return record.session or LEGACY


class Sessions:
    """The sessions of the solves in ``folder``, kept in its ``sessions.json``:
    ``{"current": id, "sessions": [{"id", "name", "created"}]}``. Made with one session, "Main",
    when missing. The file is read again on every call, so several users of it agree.

    Ids are ``s1``, ``s2``, ...; ``LEGACY`` ("Before timer") holds the records without a
    session and is listed only while there are some. It can be made current and deleted like
    any session, but not renamed. Deleting the current session makes the first one left
    current; deleting the last one makes a new "Main".
    """

    def __init__(self, folder: str | Path):
        self.folder = Path(folder)
        self.path = self.folder / SESSIONS_FILE
        self.history = SolveHistory(self.folder)
        self._lock = threading.RLock()
        self._seen: dict[str, tuple[int, int, str | None]] = {}  # name -> (mtime, size, session)
        with self._lock:
            data = self._load()
            if not self.path.exists():
                self._save(data)

    # ---- the file --------------------------------------------------------------------------

    def _load(self) -> dict:
        try:
            data = json.loads(self.path.read_text())
            sessions = [
                {"id": str(s["id"]), "name": str(s["name"]), "created": s.get("created")}
                for s in data["sessions"]
            ]
            data = {"current": data.get("current"), "sessions": sessions}
        except FileNotFoundError:
            data = {"current": None, "sessions": []}
        except (ValueError, KeyError, TypeError) as err:  # not overwritten: names would be lost
            raise ValueError(f"{self.path} is not a sessions file: {err}") from err
        if not data["sessions"]:
            data["sessions"].append(self._new(data, "Main"))
        ids = {s["id"] for s in data["sessions"]}
        if data["current"] not in ids and not (data["current"] == LEGACY and self._has_legacy()):
            data["current"] = data["sessions"][0]["id"]
        return data

    def _save(self, data: dict) -> None:
        self.folder.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(f".{self.path.name}.part")
        try:
            part.write_text(json.dumps(data, indent=1))
            os.replace(part, self.path)
        finally:
            part.unlink(missing_ok=True)

    @staticmethod
    def _new(data: dict, name: str) -> dict:
        numbers = [int(s["id"][1:]) for s in data["sessions"] if re.fullmatch(r"s\d+", s["id"])]
        when = datetime.now().isoformat(timespec="seconds")
        return {"id": f"s{max(numbers, default=0) + 1}", "name": name, "created": when}

    def _record_sessions(self) -> dict[str, int]:
        """Solves per session, from the records on disk (each file read once while unchanged)."""
        counts: dict[str, int] = {}
        seen = {}
        for path in self.folder.glob("*.json") if self.folder.is_dir() else ():
            if path.name.startswith(".") or path.name in _NOT_SOLVES:
                continue
            try:
                st = path.stat()
                key = (st.st_mtime_ns, st.st_size)
                old = self._seen.get(path.name)
                if old is not None and old[:2] == key:
                    session = old[2]
                else:
                    session = SolveRecord.load(path).session
                seen[path.name] = (*key, session)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                continue
            counts[session or LEGACY] = counts.get(session or LEGACY, 0) + 1
        self._seen = seen
        return counts

    def _has_legacy(self) -> bool:
        return self._record_sessions().get(LEGACY, 0) > 0

    # ---- what the timer uses ---------------------------------------------------------------

    def list(self) -> list[dict]:
        """``[{"id", "name", "created", "count"}]`` in order of creation, ``LEGACY`` last (its
        ``created`` is None) while there are records without a session."""
        with self._lock:
            data, counts = self._load(), self._record_sessions()
            out = [{**s, "count": counts.get(s["id"], 0)} for s in data["sessions"]]
            if counts.get(LEGACY):
                out.append(
                    {"id": LEGACY, "name": LEGACY_NAME, "created": None, "count": counts[LEGACY]}
                )
            return out

    @property
    def current(self) -> str:
        with self._lock:
            return self._load()["current"]

    def create(self, name: str) -> str:
        """A new session, made current; its id."""
        name = _name(name)
        with self._lock:
            data = self._load()
            session = self._new(data, name)
            data["sessions"].append(session)
            data["current"] = session["id"]
            self._save(data)
            return session["id"]

    def rename(self, session: str, name: str) -> None:
        name = _name(name)
        with self._lock:
            data = self._load()
            if session == LEGACY:
                raise ValueError(f"the {LEGACY_NAME!r} session keeps its name")
            _find(data, session)["name"] = name
            self._save(data)

    def select(self, session: str) -> None:
        """Make ``session`` current: new solves go into it."""
        with self._lock:
            data = self._load()
            if session != LEGACY or not self._has_legacy():
                _find(data, session)
            data["current"] = session
            self._save(data)

    def delete(self, session: str) -> None:
        """Delete a session and all its solves (record, trace, video)."""
        with self._lock:
            data = self._load()
            if session != LEGACY:
                _find(data, session)
            for entry in self.history.entries(session):
                self.history.delete(entry.path)
            data["sessions"] = [s for s in data["sessions"] if s["id"] != session]
            if data["current"] == session:
                data["current"] = data["sessions"][0]["id"] if data["sessions"] else None
            self._save(self._normal(data))

    def _normal(self, data: dict) -> dict:
        if not data["sessions"]:
            data["sessions"].append(self._new(data, "Main"))
            data["current"] = data["sessions"][0]["id"]
        return data


def _name(name: str) -> str:
    name = " ".join(str(name).split())
    if not name:
        raise ValueError("a session needs a name")
    return name


def _find(data: dict, session: str) -> dict:
    for s in data["sessions"]:
        if s["id"] == session:
            return s
    raise KeyError(f"no session {session!r}")
