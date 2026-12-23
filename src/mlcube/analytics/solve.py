"""One solve as data (``SolveRecord``) and its speed: move counts, TPS, pauses.

Analytics and replay depend only on ``SolveRecord``, so they are built and tested without
any vision. Times are seconds on the capture clock (the frames' timestamps).

Move count metrics (the WCA / speedcubing conventions):

- HTM (half turn metric): any turn of one outer face by 90 or 180 degrees counts 1. A slice
  turn (M, E, S) counts 2, as it equals two face turns plus a rotation; a wide turn counts 1
  (it is a face turn plus a rotation); rotations count 0.
- QTM (quarter turn metric): face quarter turns count 1, face doubles 2; slices count twice
  that (M 2, M2 4); wide turns like faces; rotations 0.
- STM (slice turn metric): any layer turn, face, wide or slice, by 90 or 180 degrees counts
  1; rotations 0. This is what TPS usually means, and the headline metric here.
- ETM (execution turn metric): every move counts 1, rotations included: what the hands did.

TPS is moves / seconds. ``move_time`` spans the first move's start to the last move's end;
``solve_time`` is the solve's own start and end (timer start and stop) when known. Pauses
are gaps between consecutive moves longer than a threshold (recognition, regrips, lookahead
failures); execution TPS leaves them out of the time.
"""

from __future__ import annotations

import bisect
import json
from dataclasses import dataclass, field
from pathlib import Path

from mlcube.moves.hold import Hold
from mlcube.moves.notation import Move
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import apply_sequence, is_solved

METRICS = ("HTM", "QTM", "STM", "ETM")
HEADLINE = "STM"
PAUSE = 0.3  # seconds: a gap between moves longer than this is a pause
FORMAT_VERSION = 3
PENALTIES = ("", "+2", "DNF")


def move_cost(move: Move, metric: str = HEADLINE) -> int:
    """How much one move counts in ``metric`` (see the module docstring)."""
    if metric == "ETM":
        return 1
    if metric not in METRICS:
        raise ValueError(f"unknown metric {metric!r}; one of {', '.join(METRICS)}")
    if move.is_rotation:
        return 0
    if metric == "STM":
        return 1
    layers = 2 if move.is_slice else 1
    if metric == "HTM":
        return layers
    return layers * (2 if move.turns == 2 else 1)  # QTM


def move_count(moves: list[TimedMove] | list[Move], metric: str = HEADLINE) -> int:
    return sum(move_cost(m.move if isinstance(m, TimedMove) else m, metric) for m in moves)


@dataclass(frozen=True)
class Pause:
    """A gap between two consecutive moves longer than the pause threshold."""

    after: int  # index of the move before the gap
    start: float  # end of that move
    end: float  # start of the next move

    @property
    def duration(self) -> float:
        return self.end - self.start


def pauses(moves: list[TimedMove], threshold: float = PAUSE) -> list[Pause]:
    """Gaps longer than ``threshold``. Overlapping moves (corner cutting) have no gap."""
    out = []
    for i, (a, b) in enumerate(zip(moves, moves[1:], strict=False)):
        if b.start - a.end > threshold:
            out.append(Pause(i, a.end, b.start))
    return out


def tps(moves: list[TimedMove], seconds: float | None, metric: str = HEADLINE) -> float | None:
    """Moves in ``metric`` per second; None when there is no time to divide by."""
    if not seconds or seconds <= 0:
        return None
    return move_count(moves, metric) / seconds


@dataclass(frozen=True)
class SolveStats:
    """Speed summary of one solve. TPS values are None when their time is unknown or zero."""

    htm: int
    qtm: int
    stm: int
    etm: int
    move_time: float  # first move start -> last move end, seconds (0 with no moves)
    solve_time: float | None  # the record's start -> end, when both are known
    tps: float | None  # STM over move_time (headline)
    tps_etm: float | None  # ETM over move_time
    solve_tps: float | None  # STM over solve_time
    solve_tps_etm: float | None
    pauses: list[Pause]
    pause_time: float  # total of the pauses
    longest_pause: float  # 0 with no pauses
    execution_tps: float | None  # STM over move_time minus pauses
    execution_tps_etm: float | None


def _moves_out(moves: list[TimedMove]) -> list[dict]:
    return [{"move": str(m.move), "start": m.start, "end": m.end} for m in moves]


def _moves_in(rows: list[dict]) -> list[TimedMove]:
    return [TimedMove(Move.parse(m["move"]), m["start"], m["end"]) for m in rows]


@dataclass
class SolveRecord:
    """Everything analytics and replay need about one solve."""

    moves: list[TimedMove] = field(default_factory=list)  # in solver notation, in time order
    start: float | None = None  # solve start (timer start / first move), seconds
    end: float | None = None  # solve end (solved / timer stop)
    start_state: str | None = None  # 54-char facelets (Kociemba URFDLB) before the first move
    view: str = "facing"  # camera placement the moves were decoded with
    video: str | None = None  # path of the recorded clip, if any
    hold: Hold | None = None  # how the cube was held at ``start_state``, before the first move
    solved: bool | None = None  # the solver says the cube was solved at the end (None: not said)
    healed: list[TimedMove] | None = None  # ``moves`` corrected so that they solve the cube
    healing: dict | None = None  # how sure that is, and the details (``moves.heal``)
    trace: str | None = None  # file of the ``SolveTrace``, next to this record
    # The timer (``docs/design/timer-app.md``); ``start``/``end`` are its start and stop then.
    time: float | None = None  # official seconds, without the penalty; None: tracked only
    penalty: str = ""  # "", "+2" or "DNF"
    scramble: str | None = None
    session: str | None = None  # None: the "legacy" session
    inspection: float | None = None  # seconds of inspection used
    video_start: float | None = None  # capture time of the video's first frame
    start_check: dict | None = None  # how the start state was checked (mode, status, note)

    def __post_init__(self) -> None:
        if self.penalty not in PENALTIES:
            raise ValueError(f"penalty must be one of {PENALTIES}, got {self.penalty!r}")

    @property
    def result(self) -> float | None:
        """The time that counts: with +2 added; inf for a DNF; None if not timed."""
        if self.time is None:
            return None
        if self.penalty == "DNF":
            return float("inf")
        return self.time + (2.0 if self.penalty == "+2" else 0.0)

    @property
    def best_moves(self) -> list[TimedMove]:
        """The healed moves if there are any, else the moves as read."""
        return self.moves if self.healed is None else self.healed

    @property
    def held_state(self) -> str | None:
        """The cube before the first of the best moves, as facelets seen by the solver."""
        return self._held(self.best_moves)

    def hold_for(self, moves: list[TimedMove]) -> Hold | None:
        """How the cube was held before the first of ``moves``; None if unknown. Healed moves
        are named from the hold healing found, which may correct ``hold``, the one the colours
        suggested; ``hold`` is kept as it was seen, so that healing again starts from that."""
        found = (self.healing or {}).get("hold")
        if found and self.healed is not None and moves == self.healed:
            return Hold.parse(found)
        return self.hold

    def _held(self, moves: list[TimedMove]) -> str | None:
        if self.start_state is None:
            return None
        return (self.hold_for(moves) or Hold()).orient(self.start_state)

    def solves(self, moves: list[TimedMove] | None = None) -> bool | None:
        """Whether ``moves`` (default: the best ones) solve the cube; None if unknown."""
        moves = self.best_moves if moves is None else moves
        held = self._held(moves)
        return None if held is None else is_solved(apply_sequence(held, [m.move for m in moves]))

    @property
    def move_time(self) -> float:
        if not self.moves:
            return 0.0
        return max(m.end for m in self.moves) - self.moves[0].start

    @property
    def solve_time(self) -> float | None:
        if self.start is None or self.end is None:
            return None
        return self.end - self.start

    def count(self, metric: str = HEADLINE) -> int:
        return move_count(self.moves, metric)

    def stats(self, pause_threshold: float = PAUSE) -> SolveStats:
        gaps = pauses(self.moves, pause_threshold)
        pause_time = sum(p.duration for p in gaps)
        executing = self.move_time - pause_time
        return SolveStats(
            htm=self.count("HTM"),
            qtm=self.count("QTM"),
            stm=self.count("STM"),
            etm=self.count("ETM"),
            move_time=self.move_time,
            solve_time=self.solve_time,
            tps=tps(self.moves, self.move_time, "STM"),
            tps_etm=tps(self.moves, self.move_time, "ETM"),
            solve_tps=tps(self.moves, self.solve_time, "STM"),
            solve_tps_etm=tps(self.moves, self.solve_time, "ETM"),
            pauses=gaps,
            pause_time=pause_time,
            longest_pause=max((p.duration for p in gaps), default=0.0),
            execution_tps=tps(self.moves, executing, "STM"),
            execution_tps_etm=tps(self.moves, executing, "ETM"),
        )

    # ---- JSON ------------------------------------------------------------------------------

    def to_dict(self) -> dict:
        return {
            "version": FORMAT_VERSION,
            "start": self.start,
            "end": self.end,
            "start_state": self.start_state,
            "view": self.view,
            "video": self.video,
            "hold": None if self.hold is None else str(self.hold),
            "solved": self.solved,
            "trace": self.trace,
            "moves": _moves_out(self.moves),
            "healed": None if self.healed is None else _moves_out(self.healed),
            "healing": self.healing,
            "time": self.time,
            "penalty": self.penalty,
            "scramble": self.scramble,
            "session": self.session,
            "inspection": self.inspection,
            "video_start": self.video_start,
            "start_check": self.start_check,
        }

    @classmethod
    def from_dict(cls, d: dict) -> SolveRecord:
        if d.get("version", FORMAT_VERSION) > FORMAT_VERSION:
            raise ValueError(f"SolveRecord version {d['version']} is newer than this code")
        return cls(
            moves=_moves_in(d["moves"]),
            start=d.get("start"),
            end=d.get("end"),
            start_state=d.get("start_state"),
            view=d.get("view", "facing"),
            video=d.get("video"),
            hold=Hold.parse(d["hold"]) if d.get("hold") else None,
            solved=d.get("solved"),
            healed=None if d.get("healed") is None else _moves_in(d["healed"]),
            healing=d.get("healing"),
            trace=d.get("trace"),
            time=d.get("time"),
            penalty=d.get("penalty", ""),
            scramble=d.get("scramble"),
            session=d.get("session"),
            inspection=d.get("inspection"),
            video_start=d.get("video_start"),
            start_check=d.get("start_check"),
        )

    def to_json(self, **kw) -> str:
        return json.dumps(self.to_dict(), **kw)

    @classmethod
    def from_json(cls, text: str) -> SolveRecord:
        return cls.from_dict(json.loads(text))

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json(indent=1))

    @classmethod
    def load(cls, path: str | Path) -> SolveRecord:
        return cls.from_json(Path(path).read_text())


class LiveTPS:
    """TPS for a live display: feed moves as the decoder emits them, read the rates.

    ``rolling`` counts moves that ended in the last ``window`` seconds (over less time just
    after the start, so the first moves do not read low); ``overall`` is everything since the
    first move started, or since ``start`` (e.g. the timer start) if given. Pass the current
    capture time as ``now``; the decoder emits moves about 0.1 s after they end, so the newest
    moves arrive slightly late. Without ``now`` the latest move's end is used.
    """

    def __init__(
        self, window: float = 3.0, metric: str = HEADLINE, start: float | None = None
    ) -> None:
        self.window = window
        self.metric = metric
        self.reset(start)

    def reset(self, start: float | None = None) -> None:
        self.start = start
        self._ends: list[float] = []  # move end times, sorted
        self._weights: list[int] = []  # move cost in the metric, same order
        self._total = 0
        self._first: float | None = None  # earliest move start

    def add(self, move: TimedMove) -> None:
        w = move_cost(move.move, self.metric)
        i = bisect.bisect_right(self._ends, move.end)
        self._ends.insert(i, move.end)
        self._weights.insert(i, w)
        self._total += w
        self._first = move.start if self._first is None else min(self._first, move.start)

    def extend(self, moves: list[TimedMove]) -> None:
        for m in moves:
            self.add(m)

    @property
    def count(self) -> int:
        return self._total

    def _now(self, now: float | None) -> float | None:
        return now if now is not None else (self._ends[-1] if self._ends else None)

    def _begin(self) -> float | None:
        return self.start if self.start is not None else self._first

    def rolling(self, now: float | None = None) -> float:
        now, begin = self._now(now), self._begin()
        if now is None or begin is None:
            return 0.0
        span = min(self.window, now - begin)
        if span <= 0:
            return 0.0
        lo = bisect.bisect_right(self._ends, now - self.window)
        hi = bisect.bisect_right(self._ends, now)
        return sum(self._weights[lo:hi]) / span

    def overall(self, now: float | None = None) -> float:
        now, begin = self._now(now), self._begin()
        if now is None or begin is None or now <= begin:
            return 0.0
        hi = bisect.bisect_right(self._ends, now)
        return sum(self._weights[:hi]) / (now - begin)
