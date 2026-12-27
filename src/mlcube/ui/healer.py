"""Heals finished solves in the background, so that the app keeps running meanwhile.

- ``HealQueue`` (the timer app): a solve is healed when the person asks for it, or every new one
  when they chose that (the timer's ``heal_mode`` setting); a heal takes minutes and gigabytes.
  It is read again from its video (``moves.offline.reread``, kept as
  ``<stem>.video.npz``), then healed (``moves.heal``) from that trace, else from the live one,
  else from the moves alone. One solve at a time, in a process of its own, first asked first;
  the queue is kept in ``queue.json`` beside the solves, so that it survives a restart. A solve
  taken out while it is worked on (deleted, marked DNF, stopped) has its worker ended at once,
  and the next one starts. A retry after a failed or unsure healing tries other settings too
  (``heal_stage``).
- ``BackgroundHealer`` (the OpenCV app): heals each solve handed to it from its live trace.

Reading a video runs the models on every frame and healing is a search of seconds to minutes in
Python: in a thread they would take time from the frame analysis, so they get a process of their
own, at a lower priority, which the timer app stops while an attempt is under way. The app stays
the only one that writes the solve records; the worker writes only ``<stem>.video.npz``.

A solve's state: ``queued``, ``reading`` or ``healing`` while in the queue (``HealQueue.state``),
then ``verified``, ``unsure`` (healed, not verified) or ``failed`` (no healing reaches solved)
in ``record.healing["status"]``, with ``record.healing["models"]``.

Progress: the stages tell ``reread`` and ``heal`` a ``progress(fraction, text)`` (``Progress``)
that sends the newest of it, a few times a second, through a queue the pool's initializer hands
the worker; ``HealQueue.poll`` reads it and ``HealQueue.snapshot`` shows it with the time spent
and a rough time left, and each waiting solve's place in the queue. Nothing is written to disk.
"""

from __future__ import annotations

import inspect
import json
import logging
import math
import os
import re
import signal
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import Executor, Future, ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, replace
from importlib.util import find_spec
from multiprocessing import get_context
from pathlib import Path
from queue import Empty
from statistics import median

import numpy as np

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.moves.hold import Hold

log = logging.getLogger(__name__)

QUEUE_FILE = "queue.json"
QUEUE_VERSION = 2  # 1: the app queued every solve itself; 2: only what the person asked for
TTA = 8  # versions of each frame averaged when a video is read again
# What a retry tries after the usual healing failed again, in turn: (what it is called, the
# ``moves.heal.Settings`` it changes), each from the video read again, then from the live trace.
# Of the 16 real solves of 19 December that 4.1 does not heal, healing 4.0's assumptions healed
# one (from the live trace).
RETRIES: tuple[tuple[str, dict], ...] = (
    ("healing 4.0's assumptions", {"hidden": 1.0, "chain": False, "dark": 1e9,
                                   "cross_auto": False, "look": 0.0}),
)  # fmt: skip
# With the video's stickers (``moves.stickers``): an answer that explains less than ``FITS`` of the
# still pictures may have gone wrong somewhere, so the solve is healed from the video in these ways
# too. On the nine of 55 real solves explained worst (27 December 2026) the first explained as
# much or more in all, the second made one of 0.85 one of 0.985; a search 3 to 4 times as wide
# gained 0.01.
FITS = 0.97
OTHERWISE: tuple[tuple[str, dict], ...] = (*RETRIES, ("from calm pictures only", {"calm": True}))
WAITING = ("queued", "reading", "healing")  # in the queue
DONE = ("verified", "unsure", "failed")  # ``record.healing["status"]``
NEW, AGAIN, OLD = 0, 1, 2  # priorities: a solve just made, one to heal again, an old one
SIGHTINGS = 20  # colour sightings that make healed moves worth showing, however unsure
CHECKING = "verifying"  # how a progress text of the last step begins (``moves.heal`` says it too)
ROOM = 0.15  # of what is left of the bar, kept for attempts that may turn out to be needed
PROGRESS_EVERY = 0.25  # seconds between a stage's progress reports (a new kind of step: at once)
# Seconds a stage takes, for the time left, until some have been timed (``HealQueue.expect``)
EXPECT = {"reading": 120.0, "healing": 120.0}


# ---- what heals ------------------------------------------------------------------------------
@dataclass(frozen=True)
class Models:
    """What solves are read and healed with. ``name`` goes into ``record.healing["models"]``: a
    solve healed under another name is healed again."""

    turn: str | None = None  # turn model (.mlpackage or .pt)
    sequence: str | None = None  # sequence model (.pt)
    healing: str = ""  # ``moves.heal.VERSION``, when it has one

    @property
    def reading(self) -> str:
        """The models a trace is read with, named as ``SolveTrace.models`` names them."""
        return " + ".join(Path(p).stem for p in (self.turn, self.sequence) if p)

    @property
    def name(self) -> str:
        return " + ".join(s for s in (self.reading, self.healing and f"heal {self.healing}") if s)

    @classmethod
    def of(cls, turn=None, sequence=None) -> Models:
        from mlcube.moves import heal

        version = getattr(heal, "VERSION", "")
        return cls(turn and str(turn), sequence and str(sequence), str(version or ""))


def read_with(trace_models: str, reading: str) -> bool:
    """Whether a trace whose ``models`` is ``trace_models`` was read with the models named in
    ``reading`` (each of them appears in it)."""
    have = set(re.split(r"[\s+,]+", trace_models or ""))
    return all(n in have for n in re.split(r"[\s+,]+", reading or "") if n)


def approved_sequence(models: Path, baseline: str = "seq_v5") -> Path | None:
    """The sequence model the app reads with: the newest ``seq_v<k>`` whose ``.json`` says
    ``scripts/self_train.py`` approved it, else ``baseline``; None if neither is there. Its
    ``.npz`` goes before its ``.pt``: it needs no PyTorch (``sequence.save_weights``)."""
    best: tuple[int, Path] | None = None
    for path in [*models.glob("seq_v*.npz"), *models.glob("seq_v*.pt")]:
        m = re.fullmatch(r"seq_v(\d+)", path.stem)
        about = path.with_suffix(".json")
        if not m or not about.is_file():
            continue
        try:
            approved = bool(json.loads(about.read_text()).get("approved"))
        except (OSError, ValueError, AttributeError):
            continue
        if approved and (best is None or int(m[1]) > best[0]):
            best = (int(m[1]), path)
    if best is not None:
        return best[1]
    ours = (models / f"{baseline}{end}" for end in (".npz", ".pt"))
    return next((p for p in ours if p.is_file()), None)


# ---- one solve -------------------------------------------------------------------------------
def video_trace_path(path: Path) -> Path:
    """Where a solve's trace read again from its video is kept: ``<stem>.video.npz``."""
    path = Path(path)
    return path.with_name(f"{path.stem}.video.npz")


def off_clock(times: np.ndarray) -> bool:
    """Whether a trace is of a slow camera and was read frame by frame, as up to version 0.3.1:
    most of its moves were lost. Read now, it would be on a 60 Hz clock (``sequence.on_clock``)."""
    from mlcube.moves.sequence import on_clock

    return len(on_clock(times)[0]) > len(times)


def has_video(path: Path, record: SolveRecord) -> bool:
    """Whether the solve has its own video beside the record (old records may name a clip)."""
    v = record.video
    ok = bool(v) and Path(v).name == v and record.video_start is not None
    return ok and (Path(path).parent / v).is_file()


def healable(record: SolveRecord) -> bool:
    """A start state, not marked unsolved, and something to heal: moves or a trace."""
    return (
        record.start_state is not None
        and record.solved is not False
        and bool(record.moves or record.trace)
    )


def better(healing) -> bool:
    """Whether the healed moves are likely to be righter than the moves as read.

    On 17 real drills (2026-12-19), healed moves that solved the cube and rested on at least 20
    colour sightings were 86% right against 75% as read, better in 13 clips and worse in one
    (5 errors to 6), even though most were well under the 0.7 of ``trusted``. Without
    sightings healing helped only when trusted, and made the moves worse otherwise."""
    return healing.trusted or (healing.solves and healing.stats.get("sightings", 0) >= SIGHTINGS)


def shown(healing) -> bool:
    """Whether the healed moves are shown instead of the moves as read: verified ones always,
    the others when ``better``."""
    return bool(getattr(healing, "verified", False)) or better(healing)


def status_of(healing) -> str:
    if healing is None or not healing.solves:
        return "failed"
    return "verified" if getattr(healing, "verified", False) else "unsure"


def outcome(
    record: SolveRecord,
    healing,
    models: Models | None = None,
    source: str = "live",
    note: str | None = None,
) -> dict:
    """What a healing changes in a record: ``healed``, ``healing`` (its dict with ``status``,
    ``models`` and ``source``: "video", "live" or "moves") and ``hold``. A hold that healing
    found becomes the record's when it had none; when it differs from the record's, the healed
    moves are replayed from it (``SolveRecord.hold_for``)."""
    if healing is None:
        info: dict = {"note": "nothing to reconstruct from", "solves": False}
        healed, hold = None, record.hold
    else:
        info = healing.to_dict()
        for key in ("verified", "verification"):
            if key not in info and hasattr(healing, key):
                info[key] = getattr(healing, key)
        found = Hold.parse(healing.hold) if healing.hold and healing.solves else None
        hold = record.hold or found
        healed = healing.moves if shown(healing) else None
    if note:
        info["note"] = f"{info['note']}; {note}" if info.get("note") else note
    info.update(status=status_of(healing), models=(models or Models()).name, source=source)
    return {"healed": healed, "healing": info, "hold": hold}


def heal_record(path: Path, record: SolveRecord) -> SolveRecord:
    """The record with ``healing`` filled in (from its live trace), and ``healed`` when the
    healed moves are worth showing. The OpenCV app's way, in ``BackgroundHealer``."""
    from mlcube.moves.heal import heal

    trace_file = path.parent / record.trace if record.trace else None
    trace = SolveTrace.load(trace_file) if trace_file and trace_file.exists() else None
    healing = heal(record, trace)
    if healing is None:
        return replace(record, healed=None, healing=None)
    return replace(record, **outcome(record, healing, source="live" if trace else "moves"))


def covers(trace: SolveTrace, record: SolveRecord, slack: float = 0.3, gap: float = 0.1) -> bool:
    """Whether a trace spans the solve from its first to its last move without a hole longer
    than ``gap`` seconds. A video whose encoder fell behind keeps few frames (or stops early):
    read again, it would miss every move in the holes."""
    times = np.asarray(trace.times, np.float64)
    if not len(times) or not record.moves:
        return bool(len(times))
    first, last = record.moves[0].start, record.moves[-1].end
    if times[0] > first + slack or times[-1] < last - slack:
        return False
    inside = times[(times >= first - slack) & (times <= last + slack)]
    return len(inside) < 2 or float(np.diff(inside).max()) <= gap


def patched(video: SolveTrace, live: SolveTrace, record: SolveRecord, slack: float = 0.3,
            gap: float = 0.1, most: float = 0.25) -> SolveTrace | None:  # fmt: skip
    """The video's trace with its holes (``covers``) filled from the live one: an encoder that
    fell behind for a moment loses a few frames, not the better reading of the whole video. None
    when the holes are more than ``most`` of the solve. The live frames' probabilities are
    tempered so that healing's temperature for video gives them the live one, and only their
    still sightings are taken, as the video's are."""
    from mlcube.moves.heal import Settings, _quiet

    vt, lt = np.asarray(video.times, np.float64), np.asarray(live.times, np.float64)
    if not len(vt) or not len(lt) or not record.moves:
        return None
    first, last = record.moves[0].start - slack, record.moves[-1].end + slack
    edges = np.r_[first, vt[(vt > first) & (vt < last)], last]
    at = np.flatnonzero(np.diff(edges) > gap)
    holes = list(zip(edges[at], edges[at + 1], strict=True))
    if sum(b - a for a, b in holes) > most * (last - first):
        return None

    def inside(t: float) -> bool:
        return any(a < t < b for a, b in holes)

    take = np.array([inside(t) for t in lt], bool)
    s = Settings()
    filled = np.maximum(np.asarray(live.probs, np.float64)[take], 1e-12)
    filled = filled ** (s.temperature / s.video_temperature)
    filled /= filled.sum(1, keepdims=True)
    times = np.r_[vt, lt[take]]
    order = np.argsort(times, kind="stable")
    probs = np.r_[np.asarray(video.probs, np.float32), filled.astype(np.float32)][order]
    more = [x for x, still in zip(live.sightings, _quiet(live, s), strict=True)
            if still and inside(x.time)]  # fmt: skip
    sightings = sorted([*video.sightings, *more], key=lambda x: x.time)
    return SolveTrace(times[order], probs, None, sightings, video.models, "video", video.tta,
                      stickers=video.stickers, view=video.view)  # fmt: skip


def with_stickers(live: SolveTrace, video: SolveTrace | None) -> SolveTrace | None:
    """The live trace with the stickers its video shows (``moves.stickers``): the moves read a
    second way, as they were live, against the same colours. None when the video has none."""
    if video is None or video.stickers != "pose" or not video.sightings:
        return None
    return replace(live, sightings=video.sightings, stickers="pose", view=video.view)


def best_trace(path: Path, record: SolveRecord, models: Models) -> tuple[SolveTrace | None, str]:
    """The trace to heal from, and where it came from: read again from the video ("video") if
    that covers the solve (``covers``) or its few holes can be filled from the live trace
    (``patched``), else the live one ("live"; its probabilities computed again from its
    features when the sequence model is another), else none ("moves")."""
    path = Path(path)
    video, holed = video_trace_path(path), None
    if video.is_file():
        trace = SolveTrace.load(video)
        if covers(trace, record):
            return trace, "video"
        holed = trace
    if not record.trace or not (path.parent / record.trace).is_file():
        return None, "moves"
    trace = _live(path, record, models)
    filled = patched(holed, trace, record) if holed is not None else None
    return (filled, "video") if filled is not None else (trace, "live")


def _live(path: Path, record: SolveRecord, models: Models) -> SolveTrace:
    """The live trace, its probabilities computed again from its features when the sequence
    model is another, or when a slow camera's frames were read as they came (``off_clock``)."""
    trace = SolveTrace.load(path.parent / record.trace)
    seq, features = models.sequence, trace.features
    stale = seq is not None and not read_with(trace.models, Path(seq).stem)
    slow = seq is not None and off_clock(trace.times)
    if (stale or slow) and features is not None and len(features):
        from mlcube.moves.sequence import SequenceModel, mix, on_clock

        model = SequenceModel(seq)
        if model.config["n_in"] == features.shape[1]:
            if slow:
                rows = on_clock(trace.times)
                trace.times, features = mix(trace.times, rows), mix(features, rows)
                trace.features, trace.motion = features, None
            trace.probs = model.probabilities(features)
            turn = trace.models.split(" + ")[0] if trace.models else ""
            trace.models = " + ".join(s for s in (turn, model.name) if s)
    return trace


def _model_args(fn: Callable, models: Models) -> dict:
    """The models, for a function that takes them under these names."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return {}
    pairs = (("turn_model", models.turn), ("sequence_model", models.sequence))
    return {k: v for k, v in pairs if v and k in params}


_READERS: dict = {}  # the worker's ``offline.OfflineReader``, by models: loaded once


def _offline_args(models: Models) -> dict:
    """``reread``'s arguments that make it read with ``models``."""
    from mlcube.moves import offline

    args = _model_args(offline.reread, models)
    params = inspect.signature(offline.reread).parameters
    if not args and "reader" in params and (models.turn or models.sequence):
        key = (models.turn, models.sequence)
        if key not in _READERS:
            _READERS.clear()
            _READERS[key] = offline.OfflineReader(turn_model=models.turn, sequence=models.sequence)
        args["reader"] = _READERS[key]
    return args


def read_stage(path: str, models: Models) -> dict:
    """In the worker: the solve read again from its video, saved as ``<stem>.video.npz``."""
    from mlcube.moves.offline import reread

    path = Path(path)
    record = SolveRecord.load(path)
    t0 = time.perf_counter()
    args = _offline_args(models)
    if (progress := progress_for(path, "reading")) is not None:
        args["progress"] = progress
    trace = reread(record, path.parent, tta=TTA, **args)
    target = video_trace_path(path)
    part = path.with_name(f".{path.stem}.video.part.npz")  # numpy insists on the ending
    try:
        trace.save(part)
        os.replace(part, target)
    finally:
        part.unlink(missing_ok=True)
    seconds = round(time.perf_counter() - t0, 1)
    return {"frames": int(len(trace.times)), "seconds": seconds, "models": trace.models}


def heal_stage(path: str, models: Models, note: str | None = None, retry: bool = False) -> dict:
    """In the worker: the solve healed from the best trace it has (``best_trace``); the
    changes to its record (``outcome``).

    With a video whose stickers were read (``moves.stickers``) the solve is healed twice, from the
    moves read again from it and from the moves as read live, against the same colours: each
    hears some moves the other does not. When the better answer explains less than ``FITS`` of
    the video, or there is none, it is healed ``OTHERWISE`` too. The answer that explains most is
    kept (``_sureness``). When none reaches solved, and for a video without stickers, the live
    trace is healed from alone, with the colours seen live.

    ``retry`` (asked for after a failed healing): when that does not reach solved either, each
    of ``RETRIES`` is tried on what is left until one does. The same healing of the same trace
    gives the same answer; these change what it assumes. A retry of an ``unsure`` solve looks for
    a surer healing: every attempt is made until one is verified, else the best is kept (the
    usual one when none beats it). All attempts report into one ``Progress``: the bar is the
    whole stage's and never goes back, however many are made (``_attempt``)."""
    from mlcube.moves.heal import Settings, heal, learned_algorithms

    path = Path(path)
    record = SolveRecord.load(path)
    trace, source = best_trace(path, record, models)
    t0 = time.perf_counter()
    live = both = None
    if source == "video" and record.trace and (path.parent / record.trace).is_file():
        live = _live(path, record, models)
        both = with_stickers(live, trace)
    settings = Settings(learned=learned_algorithms(path.parent))
    # (what it is called, what it changes in the settings, trace, its source, made when there is
    # an answer already: "always", if it explains the video "poorly", or "never")
    attempts = [("", {}, trace, source, "always")]
    if both is not None:
        attempts.append(("from the live moves", {}, both, "live", "always"))
        attempts += [(name, changes, trace, source, "poorly") for name, changes in OTHERWISE]
    if live is not None:
        attempts.append(("from the live reading", {}, live, "live", "never"))
    usual = len(attempts)
    for name, changes in RETRIES if retry else ():
        if both is None:
            attempts.append((name, changes, trace, source, "never"))
        for what, one in (("from the live moves", both), ("from the live reading", live)):
            if one is not None:
                attempts.append((f"{name} · {what}", changes, one, "live", "never"))
    surer = retry and (record.healing or {}).get("status") == "unsure"

    def runs(again: str, best) -> bool:
        """Whether an attempt is made, ``best`` being the best healing so far."""
        if not _solves(best) or surer:
            return True
        return again == "always" or (again == "poorly" and _sureness(best)[1] < FITS)

    healing, healed_from, setting = None, source, None
    progress, done = progress_for(path, "healing"), 0.0  # one for the whole stage
    for k, (name, changes, attempt_trace, attempt_source, again) in enumerate(attempts):
        if not runs(again, healing):
            continue
        # Its share of the bar: what is left, by the attempts that are to come as far as is
        # known now. Some room is kept for those that may turn out to be needed.
        later = [x[-1] for x in attempts[k + 1 :]]
        known = k > 0 or surer  # before the first attempt an answer is hoped for
        sure = [x for x in later if (runs(x, healing) if known else x == "always")]
        end = 1.0 if len(sure) == len(later) else 1.0 - (1.0 - done) * ROOM
        share = (done, done + (end - done) / (1 + len(sure)))
        done = share[1]
        told = {} if progress is None else {"progress": _attempt(progress, share, name,
                                            _solves(healing), not later)}  # fmt: skip
        result = heal(record, attempt_trace, replace(settings, **changes), **told)
        if k == 0 or _sureness(result) > _sureness(healing):
            healing, healed_from = result, attempt_source
            setting = name if k >= usual else None
        if _solves(result) and result.verified:
            break
    if setting:
        retried = f"healed on retry: {setting}"
        note = f"{note}; {retried}" if note else retried
    out = outcome(record, healing, models, healed_from, note)
    out["healing"]["seconds"] = round(time.perf_counter() - t0, 1)
    if retry:
        out["healing"]["retried"] = True
    return out


def _attempt(progress: Progress, share: tuple[float, float], name: str, answered: bool,
             last: bool) -> Callable:  # fmt: skip
    """The ``progress`` of one attempt: it fills its ``share`` of the stage's. The step it tells
    (``CHECKING`` first in the text: ``HealQueue.progress_of``) is checking once there is an
    answer (``answered``: the attempts after it look for a better one), not at the end of each
    attempt, as another may follow (unless it is the ``last``)."""
    begin, end = share

    def report(fraction: float, text: str = "") -> None:
        text = f"{text} · {name}" if name else text
        if text.startswith(CHECKING):
            text = text if answered or last else text.replace(CHECKING, "weighing", 1)
        elif answered:
            text = f"{CHECKING} · {text}"
        progress(begin + (end - begin) * min(max(fraction, 0.0), 1.0), text)

    return report


def _solves(healing) -> bool:
    return healing is not None and bool(healing.solves)


def _sureness(healing) -> tuple[bool, float, float]:
    """Orders healings: verified ones first, then by how much of the video they explain
    (``heal.explained``, to a hundredth; 0 without the video's stickers), then by confidence;
    below all, unsolved ones."""
    if not _solves(healing):
        return False, -1.0, -1.0
    shown = (healing.stats or {}).get("explained", 0.0)
    return healing.verified, round(shown, 2), healing.confidence


# ---- progress from the worker ----------------------------------------------------------------
_PROGRESS = None  # in the worker: where progress reports go (``HealQueue``'s queue), if anywhere


class Progress:
    """A stage's ``progress(fraction, text)``, for ``reread`` and ``heal``: puts ``(solve id,
    stage, made, fraction, text)`` into ``sink`` at most every ``every`` seconds, at once when the
    text says another kind of step ("verifying" after "stretch 41 of 96") and at the end. The
    fraction never goes back. ``made`` (wall clock when this stage made it) tells a late report
    of an earlier run of the same stage from this run's. A report that cannot be sent is
    dropped: progress never stops a stage. Reports are small, so that a pipe write of one is
    never cut by SIGSTOP."""

    def __init__(self, sid: str, stage: str, sink, every: float = PROGRESS_EVERY,
                 clock: Callable[[], float] = time.monotonic):  # fmt: skip
        self.sid, self.stage, self.sink, self.every, self.clock = sid, stage, sink, every, clock
        self.fraction, self._sent, self._kind, self.made = 0.0, -math.inf, None, time.time()

    def __call__(self, fraction: float, text: str = "") -> None:
        self.fraction = min(max(float(fraction), self.fraction), 1.0)
        text, now = str(text)[:100], self.clock()
        kind = re.sub(r"\d+", "#", text)
        if now - self._sent < self.every and kind == self._kind and self.fraction < 1.0:
            return
        self._sent, self._kind = now, kind
        try:
            report = (self.sid[:60], self.stage, self.made, round(self.fraction, 4), text)
            self.sink.put_nowait(report)
        except Exception:  # noqa: BLE001 (a full or closed queue: the stage goes on)
            pass


def progress_for(path: str | Path, stage: str) -> Progress | None:
    """In the worker: the ``progress`` for a stage of the solve at ``path``; None when the app is
    not listening."""
    return None if _PROGRESS is None else Progress(Path(path).stem, stage, _PROGRESS)


def _worker_init(pid, progress=None) -> None:
    """The worker tells its pid (to be stopped during attempts), and runs at a lower priority on
    few threads, so that the app's analysis comes first. ``progress``: the queue the stages'
    progress goes to; the worker does not wait at exit for what it holds to be read."""
    global _PROGRESS
    pid.value = os.getpid()
    if progress is not None:
        progress.cancel_join_thread()
        _PROGRESS = progress
    try:
        os.nice(10)
    except OSError:
        pass
    try:
        import cv2

        cv2.setNumThreads(2)
    except ImportError:
        pass


# ---- the queue -------------------------------------------------------------------------------
@dataclass
class _Item:
    priority: int
    added: float
    read: bool = False  # the video was read again (or tried) for this turn in the queue
    note: str | None = None  # what to say with the healing (reading failed)
    retry: bool = False  # asked for again after a failed healing: try other settings too


@dataclass
class _Run:
    """The stage running, as the app knows it: when it began, how long it was stopped (during
    attempts), the newest progress report, and what came before it for the same solve."""

    began: float
    stages: tuple[str, ...]  # this solve's stages in this turn: ("reading", "healing") or one
    submitted: float = 0.0  # wall clock when it was handed to the worker
    before: float = 0.0  # seconds this solve's stages took before this one, in this turn
    overall: float = 0.0  # the most of the solve's progress shown so far: it never goes back
    stopped: float = 0.0
    stopped_at: float | None = None
    fraction: float = 0.0
    text: str = ""
    checking: bool = False  # the last step was reached: it stays, whatever is tried after
    made: float = 0.0  # when the stage whose reports are taken made its ``Progress``

    def took(self, now: float) -> float:
        held = self.stopped + (now - self.stopped_at if self.stopped_at is not None else 0.0)
        return max(now - self.began - held, 0.0)

    def stop(self, now: float) -> None:
        if self.stopped_at is None:
            self.stopped_at = now

    def resume(self, now: float) -> None:
        if self.stopped_at is not None:
            self.stopped += now - self.stopped_at
            self.stopped_at = None


class HealQueue:
    """Solves waiting to be read again and healed, one at a time (see the module docstring).

        queue = HealQueue(folder, Models.of(turn, sequence))
        queue.scan()                          # tidy the folder, learn how long healing takes
        queue.add(stem)                       # the person asked for it (retry=True: again)
        queue.remove(stem)                    # deleted, DNF or stopped: its worker is ended
        for path, fields in queue.poll():     # now and then: what to write into the records
            ...

    Nothing is queued but what is added. Order: priority, then first added first. While
    ``paused()`` says so no stage starts and the one running is stopped (SIGSTOP), so that it
    takes nothing from a solve under way. ``models`` may be a callable, asked every ``CHECK``
    seconds; ``stale`` says which solves were healed with other models. ``read`` and ``heal``
    are the stages (``read_stage``, ``heal_stage``), run in ``executor`` (default: one spawned
    process, ended and made again when the solve it works on is removed; a given executor's
    stage runs on and its result is dropped). ``progress``: where the stages' progress reports
    arrive (``get_nowait``; default: a queue made with the worker, see ``Progress``).
    """

    CHECK = 60.0  # seconds between asks for the current models
    TIMED = 20  # stage times kept for the time left

    def __init__(
        self,
        folder: str | Path,
        models: Models | Callable[[], Models] = Models(),
        *,
        executor: Executor | None = None,
        read: Callable = read_stage,
        heal: Callable = heal_stage,
        can_read: Callable[[], bool] | None = None,
        paused: Callable[[], bool] | None = None,
        clock: Callable[[], float] = time.monotonic,
        progress=None,
    ):
        self.folder, self.path = Path(folder), Path(folder) / QUEUE_FILE
        self._source = models if callable(models) else None
        self.models = models() if callable(models) else models
        self._executor, self._own = executor, executor is None
        self._read, self._heal = read, heal
        self._can_read = can_read or (lambda: find_spec("mlcube.moves.offline") is not None)
        self.paused = paused or (lambda: False)
        self.clock = clock
        self._lock = threading.RLock()
        self._items: dict[str, _Item] = {}
        self._job: tuple[str, str, Future] | None = None  # (id, stage, future)
        self._dropped: set[str] = set()  # removed while running: the result is not wanted
        self._again: set[str] = set()  # added while running: once more after it
        self._pid = None  # the worker's pid (a shared value), once there is a worker
        self._stopped = False
        self._closed = False  # after ``finish``: nothing more starts
        self._asked = clock()
        self._reports, self._own_reports = progress, progress is None
        self._run: _Run | None = None  # the running stage's progress
        self._spent: dict[str, tuple[float, float]] = {}  # id -> (seconds, overall) of a stage done
        self._times = {k: deque(maxlen=self.TIMED) for k in EXPECT}  # seconds of finished stages
        self.version = 0  # counts changes of what ``state`` and ``waiting`` say
        self.log: list[str] = []  # one line per finished stage, newest last
        self._load()

    # ---- what the app asks ---------------------------------------------------------------------
    def state(self, sid: str) -> str | None:
        """``queued``, ``reading`` or ``healing``; None when not in the queue."""
        with self._lock:
            if self._job is not None and self._job[0] == sid:
                return self._job[1]
            return "queued" if sid in self._items else None

    def waiting(self) -> list[str]:
        with self._lock:
            return sorted(self._items)

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)

    @property
    def busy(self) -> bool:
        """A stage is running and not stopped (read without the lock: for measurements)."""
        return self._job is not None and not self._stopped

    def snapshot(self) -> dict:
        """For the page: ``length`` (solves in the queue, the one worked on included),
        ``current`` and ``stage`` (None when nothing runs), ``paused``, ``progress`` of the solve
        worked on (``progress_of``; None when nothing runs) and ``queued``: the other solves in
        the order they will be worked on, ``{"id", "position" (1: next), "wait" (rough seconds
        until it starts)}``."""
        with self._lock:
            sid, stage = self._job[:2] if self._job is not None else (None, None)
            progress = self.progress_of(self.clock()) if sid is not None else None
            wait, queued = float(progress["left"]) if progress else 0.0, []
            for s in self._order():
                if s != sid:
                    queued.append({"id": s, "position": len(queued) + 1, "wait": round(wait)})
                    wait += self._expect_solve(self._items[s])
            return {"length": len(self._items), "current": sid, "stage": stage,
                    "paused": bool(self._items) and bool(self.paused()),
                    "progress": progress, "queued": queued}  # fmt: skip

    def progress_of(self, now: float) -> dict | None:
        """The running solve's progress: ``stage``, ``step`` (``reading``, ``healing`` or
        ``verifying``), ``stages`` (this solve's, in this turn), ``fraction`` (of the stage),
        ``overall`` (of the solve: time spent over time spent and left; never back), ``text``
        (the stage's own, e.g. "frame 420 of 1800"), ``elapsed`` (seconds worked on it, stops
        not counted) and ``left`` (rough seconds to its end). None when nothing runs."""
        with self._lock:
            run = self._run
            if run is None or self._job is None:
                return None
            stage = self._job[1]
            took = run.took(now)
            left = self._stage_left(stage, run.fraction, took)
            if stage == "reading":
                left += self.expect("healing")
            elapsed = run.before + took
            overall = elapsed / (elapsed + left) if elapsed + left > 0 else 0.0
            run.overall = max(run.overall, min(overall, 0.999))
            run.checking |= stage == "healing" and run.text.startswith(CHECKING)  # nor the step
            return {"stage": stage, "step": "verifying" if run.checking else stage,
                    "stages": list(run.stages), "fraction": round(run.fraction, 3),
                    "overall": round(run.overall, 3), "text": run.text,
                    "elapsed": round(elapsed, 1), "left": round(left)}  # fmt: skip

    def expect(self, stage: str) -> float:
        """Seconds a stage usually takes: the median of the last ``TIMED``, else ``EXPECT``."""
        times = self._times.get(stage)
        return float(median(times)) if times else EXPECT.get(stage, 120.0)

    def _stage_left(self, stage: str, fraction: float, took: float) -> float:
        """Rough seconds left in a stage: what usually remains, then more and more what the rate
        so far says."""
        if fraction >= 1.0:
            return 0.0
        expect = self.expect(stage)
        usual = max(expect * (1.0 - fraction), expect - took, 0.1 * expect)
        if fraction < 0.02 or took < 2.0:
            return usual
        weight = min(fraction / 0.3, 1.0)
        return weight * took * (1.0 - fraction) / fraction + (1.0 - weight) * usual

    def _expect_solve(self, item: _Item) -> float:
        """Rough seconds a waiting solve will take: healing, and reading its video unless it is
        an old solve (no video) or was read already in this turn."""
        reading = 0.0 if item.priority == OLD or item.read else self.expect("reading")
        return reading + self.expect("healing")

    def _order(self) -> list[str]:
        """The solves in the order ``_next`` takes them: priority, then first added first."""
        return sorted(self._items, key=lambda s: (self._items[s].priority, self._items[s].added, s))

    # ---- what the app tells --------------------------------------------------------------------
    def add(self, sid: str, priority: int = NEW, retry: bool = False) -> None:
        """Put a solve in the queue (or move it up); a solve being worked on goes once more.
        ``retry``: healed again after a failed or unsure healing, trying other settings too
        (``heal_stage``)."""
        with self._lock:
            if self._job is not None and self._job[0] == sid:
                self._again.add(sid)
                self._dropped.discard(sid)
                self._items[sid].priority = min(self._items[sid].priority, priority)
                self._items[sid].retry |= retry
            elif sid in self._items:
                self._items[sid].priority = min(self._items[sid].priority, priority)
                self._items[sid].retry |= retry
            else:
                self._items[sid] = _Item(priority, time.time(), retry=retry)
            self._changed()

    def remove(self, sid: str) -> None:
        """Take a solve out (deleted, marked unsolved, or stopped). The worker on it is ended
        at once (with the default executor), so that the next solve starts; nothing of it is
        written."""
        with self._lock:
            if sid not in self._items:
                return
            if self._job is not None and self._job[0] == sid:
                if self._end_job():
                    self._items.pop(sid, None)
                    self._spent.pop(sid, None)
                    self._again.discard(sid)
                    self._tidy(sid)
                else:  # a given executor's stage runs on: its result is dropped
                    self._dropped.add(sid)
                    self._again.discard(sid)
            else:
                del self._items[sid]
                self._spent.pop(sid, None)
            self._changed()

    def _end_job(self) -> bool:
        """End the worker and forget the stage it runs; False when the executor is not ours.
        SIGKILL also ends a worker stopped for an attempt; the next stage gets a new worker
        (and a new progress queue: the old one may hold half a report)."""
        if not self._own or self._executor is None:
            return False
        self._signal(signal.SIGKILL)
        self._job[2].cancel()
        self._executor.shutdown(wait=False, cancel_futures=True)
        self._executor, self._pid, self._job, self._run = None, None, None, None
        self._stopped = False
        self._close_reports()
        return True

    def _tidy(self, sid: str) -> None:
        """What an ended stage may leave: half a video trace, or a whole one of a solve that
        was deleted meanwhile."""
        self.folder.joinpath(f".{sid}.video.part.npz").unlink(missing_ok=True)
        if not (self.folder / f"{sid}.json").exists():
            video_trace_path(self.folder / f"{sid}.json").unlink(missing_ok=True)

    def stale(self, record: SolveRecord) -> bool:
        """Whether a solve was healed (to an end) with other models than the current ones."""
        info = record.healing or {}
        return info.get("status") in DONE and info.get("models") != self.models.name

    def needs(self, path: Path, record: SolveRecord) -> bool:
        """Whether a solve should be healed (again): never healed here, healed with other
        models, or healed without its video when its video can be read now."""
        info = record.healing or {}
        if info.get("status") not in DONE or info.get("models") != self.models.name:
            return True
        unread = not video_trace_path(path).is_file() and not info.get("read_error")
        return unread and has_video(path, record) and self._can_read()

    def scan(self, queue: bool = False) -> int:
        """Tidy the folder (half-written video traces) and learn from the records how long
        healing takes. ``queue``: also queue every solve that ``needs`` healing, ``AGAIN`` for
        timed solves and solves with a video, ``OLD`` for older ones (the app does not: only
        new solves are queued unasked, by the ``heal_mode`` setting). How many were added."""
        from mlcube.analytics.history import SolveHistory

        for part in self.folder.glob(".*.video.part.npz"):  # left by a worker stopped mid-write
            if self._job is None or part.name != f".{self._job[0]}.video.part.npz":
                part.unlink(missing_ok=True)
        added, durations = 0, []
        with self._lock:
            for entry in SolveHistory(self.folder).entries():
                sid, record = entry.path.stem, entry.record
                seconds = (record.healing or {}).get("seconds")
                if isinstance(seconds, (int, float)) and seconds > 0:
                    durations.append((sid, float(seconds)))
                if not queue or sid in self._items or not healable(record):
                    continue
                if not self.needs(entry.path, record):
                    continue
                timed = record.time is not None or has_video(entry.path, record)
                self._items[sid] = _Item(AGAIN if timed else OLD, time.time())
                added += 1
            if durations and not self._times["healing"]:  # how long healing took, newest last
                self._times["healing"].extend(s for _, s in sorted(durations)[-self.TIMED :])
            if added:
                self._changed()
        return added

    def set_models(self, models: Models) -> None:
        """Change the models (what solves are read and healed with from the next stage on;
        ``stale`` then names the solves healed with the old ones). Nothing is queued."""
        with self._lock:
            if models != self.models:
                self.models = models
                self._changed()

    def pause(self) -> None:
        """Stop the running stage now (an attempt begins); ``poll`` lets it go on afterwards."""
        with self._lock:
            if self._job is not None and not self._stopped and self._signal(signal.SIGSTOP):
                self._stopped = True
                if self._run is not None:
                    self._run.stop(self.clock())

    # ---- the work ------------------------------------------------------------------------------
    def poll(self) -> list[tuple[Path, dict]]:
        """Collect a finished stage, start the next one. Returns (record path, changes) of each
        solve finished: ``healed``, ``healing`` and ``hold`` to set in its record."""
        with self._lock:
            if self._closed:
                return []
            if self._source is not None and self.clock() - self._asked >= self.CHECK:
                self._asked = self.clock()
                try:
                    self.set_models(self._source())
                except Exception as err:  # noqa: BLE001 (keep healing with the models it has)
                    log.warning("asking for the models failed: %s", err)
            self._read_progress()
            done = self._collect()
            paused = bool(self.paused())
            if self._stopped and not paused:
                self._signal(signal.SIGCONT)
                self._stopped = False
                if self._run is not None:
                    self._run.resume(self.clock())
            elif paused and self._job is not None:
                self.pause()
            if self._job is None and not paused:
                self._next()
            return done

    def finish(self, timeout: float = 30.0) -> list[tuple[Path, dict]]:
        """Wait up to ``timeout`` for the running stage (the app closes), then stop the worker.
        What is still queued stays in ``queue.json`` for the next start; nothing more starts."""
        with self._lock:
            self._closed = True
            if self._stopped:
                self._signal(signal.SIGCONT)
                self._stopped = False
            job = self._job
        if job is not None:
            try:
                job[2].exception(timeout)
            except TimeoutError:
                pass
        with self._lock:
            done = self._collect()
            if self._job is not None:  # still running: a reading takes minutes
                self._signal(signal.SIGTERM)
                self._job[2].cancel()
                self._job = None
            if self._executor is not None and self._own:
                self._executor.shutdown(wait=False, cancel_futures=True)
                self._executor = None
            self._close_reports()
            self._save()
            return done

    def _collect(self) -> list[tuple[Path, dict]]:
        if self._job is None or not self._job[2].done():
            return []
        sid, stage, future = self._job
        self._job = None
        run, self._run = self._run, None
        took = run.took(self.clock()) if run is not None else 0.0
        path = self.folder / f"{sid}.json"
        try:
            result, err = future.result(), None
        except Exception as e:  # noqa: BLE001 (a broken stage must not stop the queue)
            result, err = None, e
            if isinstance(e, BrokenProcessPool) and self._own:
                self._executor, self._pid = None, None  # a new worker next time
        what = "" if err is None else f": {type(err).__name__}: {err}"
        about = result if stage == "reading" and err is None else ""
        self.log = [*self.log[-49:], f"{sid} {stage} done{what} {about}".rstrip()]
        if err is not None:
            log.warning("%s of %s failed%s", stage, sid, what)
        else:
            self._times[stage].append(took)
        item = self._items.get(sid)
        if stage == "reading" and run is not None:
            self._spent[sid] = (run.before + took, run.overall)
        else:
            self._spent.pop(sid, None)
        if sid in self._dropped or item is None:
            self._dropped.discard(sid)
            self._items.pop(sid, None)
            self._spent.pop(sid, None)
            if not path.exists():  # deleted while its video was read: no trace left behind
                video_trace_path(path).unlink(missing_ok=True)
            self._changed()
            return []
        if stage == "reading":
            item.read = True
            item.note = None if err is None else f"reading the video again failed{what}"
            self._changed()
            return []
        if sid in self._again:
            self._again.discard(sid)
            item.read = False
        else:
            del self._items[sid]
        self._changed()
        if err is not None:
            info = {"status": "failed", "note": f"reconstruction failed{what}", "solves": False,
                    "models": self.models.name, "source": None}  # fmt: skip
            result = {"healed": None, "healing": info}
        if item.note:
            result["healing"]["read_error"] = item.note
        return [(path, result)]

    def _next(self) -> None:
        """Start the first stage of the next solve: reading its video if it has one that was not
        read with these models, else healing."""
        while self._items:
            sid = self._order()[0]
            item, path = self._items[sid], self.folder / f"{sid}.json"
            try:
                record = SolveRecord.load(path)
            except (OSError, ValueError, KeyError, TypeError, AttributeError):
                record = None
            if record is None or not healable(record):  # deleted, or marked unsolved
                del self._items[sid]
                self._changed()
                continue
            stage, args = "healing", (str(path), self.models, item.note)
            kwargs = {"retry": True} if item.retry else {}
            if not item.read and has_video(path, record) and not self._video_read(path):
                if self._can_read():
                    stage, args, kwargs = "reading", (str(path), self.models), {}
            fn = self._read if stage == "reading" else self._heal
            submitted = time.time()
            try:
                self._job = (sid, stage, self._pool().submit(fn, *args, **kwargs))
            except Exception as err:  # noqa: BLE001 (e.g. a pool that broke meanwhile)
                log.warning("could not start %s of %s: %s", stage, sid, err)
                self._executor, self._pid = (None, None) if self._own else (self._executor, None)
                return
            before, overall = self._spent.pop(sid, (0.0, 0.0)) if item.read else (0.0, 0.0)
            stages = ("reading", "healing") if stage == "reading" or item.read else ("healing",)
            self._run = _Run(self.clock(), stages, submitted, before, overall)
            self._changed()
            return

    def _video_read(self, path: Path) -> bool:
        """Whether the solve's video was read again with the current models, every sticker in
        view (``moves.stickers``), and as slow cameras have to be (``off_clock``)."""
        video = video_trace_path(path)
        if not video.is_file():
            return False
        try:
            with np.load(video) as d:
                with_these = read_with(str(d["models"]) if "models" in d else "",
                                       self.models.reading)  # fmt: skip
                stickers = "stickers" in d and str(d["stickers"]) == "pose"  # since 0.3.4
                return with_these and stickers and not off_clock(d["times"])
        except (OSError, ValueError, KeyError):
            return False

    def _pool(self) -> Executor:
        if self._executor is None:
            # A fresh interpreter: forking a process with Core ML and camera threads is unsafe.
            ctx = get_context("spawn")
            self._pid = ctx.Value("i", 0)
            if self._own_reports:  # a new worker, a new queue: nothing half written in it
                self._close_reports()
                self._reports = ctx.Queue()
            reports = self._reports if self._own_reports else None
            self._executor = ProcessPoolExecutor(
                1, mp_context=ctx, initializer=_worker_init, initargs=(self._pid, reports)
            )
        return self._executor

    def _read_progress(self) -> None:
        """Take the progress reports that arrived; the newest of the running stage is kept. The
        reports and the results come through separate pipes: a stage's last reports may come
        after its result, even after the next stage started."""
        reports = self._reports
        if reports is None:
            return
        for _ in range(10_000):
            try:
                sid, stage, made, fraction, text = reports.get_nowait()
            except Empty:
                return
            except (OSError, EOFError, ValueError, TypeError) as err:  # closed, or not a report
                log.debug("progress report lost: %s", err)
                return
            run, job = self._run, self._job
            if run is None or job is None or (sid, stage) != job[:2] or made < run.submitted:
                continue  # another stage's, or an earlier run's that came late
            if made < run.made or (made == run.made and fraction < run.fraction):
                continue  # an earlier attempt's, come late, or behind this one's newest
            run.made, run.fraction, run.text = made, min(float(fraction), 1.0), str(text)

    def _close_reports(self) -> None:
        if self._own_reports and self._reports is not None:
            try:
                self._reports.close()
            except (OSError, ValueError):
                pass
            self._reports = None

    def _signal(self, sig: int) -> bool:
        pid = self._pid.value if self._pid is not None else 0
        if not pid:
            return False
        try:
            os.kill(pid, sig)
            return True
        except OSError:
            return False

    # ---- the file ------------------------------------------------------------------------------
    def _changed(self) -> None:
        self.version += 1
        self._save()

    def _save(self) -> None:
        sid, stage = self._job[:2] if self._job is not None else (None, None)
        items = []
        for s, it in self._items.items():
            row = {"id": s, "priority": it.priority, "added": round(it.added, 3)}
            row |= {"retry": True} if it.retry else {}
            items.append(row | ({"stage": stage} if s == sid else {}))
        data = {"version": QUEUE_VERSION, "models": self.models.name, "items": items}
        part = self.path.with_name(f".{self.path.name}.part")
        try:
            self.folder.mkdir(parents=True, exist_ok=True)
            part.write_text(json.dumps(data, indent=1))
            os.replace(part, self.path)
        except OSError as err:
            log.warning("could not save the healing queue: %s", err)
        finally:
            part.unlink(missing_ok=True)

    def _load(self) -> None:
        """The solves asked for before the app closed. A queue of version 1 held every solve,
        queued by the app itself: it is not taken."""
        try:
            data = json.loads(self.path.read_text())
            if data.get("version") != QUEUE_VERSION:
                log.info("%s was filled by the app itself: starting empty", self.path)
                return
            for row in data["items"]:
                retry = bool(row.get("retry"))
                self._items[str(row["id"])] = _Item(
                    int(row["priority"]), float(row["added"]), retry=retry
                )
        except FileNotFoundError:
            pass
        except (OSError, ValueError, KeyError, TypeError) as err:
            log.warning("%s is not a healing queue (%s): starting empty", self.path, err)


# ---- the OpenCV app's healer -----------------------------------------------------------------
class BackgroundHealer:
    def __init__(self, executor: Executor | None = None, heal=heal_record):
        # A fresh interpreter: forking a process that holds Core ML and camera threads is unsafe.
        self._pool = executor or ProcessPoolExecutor(1, mp_context=get_context("spawn"))
        self._heal = heal
        self._jobs: list[tuple[Path, SolveRecord, Future]] = []

    def submit(self, path: Path, record: SolveRecord) -> None:
        self._jobs.append((path, record, self._pool.submit(self._heal, path, record)))

    @property
    def busy(self) -> bool:
        return bool(self._jobs)

    def done(self) -> list[tuple[Path, SolveRecord]]:
        """Solves healed since the last call. A failed one comes back unhealed, with the error
        as its note: a broken search must not take the app down."""
        out, waiting = [], []
        for path, record, job in self._jobs:
            if not job.done():
                waiting.append((path, record, job))
            elif err := job.exception():
                out.append(
                    (path, replace(record, healing={"note": f"reconstruction failed: {err}"}))
                )
            else:
                out.append((path, job.result()))
        self._jobs = waiting
        return out

    def finish(self, timeout: float = 30.0) -> list[tuple[Path, SolveRecord]]:
        """Wait for what is still running (when the app closes), then stop the process."""
        for _, _, job in self._jobs:
            try:
                job.exception(timeout)
            except TimeoutError:
                job.cancel()
        out = self.done()
        self._pool.shutdown(wait=False, cancel_futures=True)
        return out
