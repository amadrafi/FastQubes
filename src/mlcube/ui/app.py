"""The live app's loop, free of camera and window code so tests and clip runs drive it.

Modes: SCAN (show the cube around; faces accumulate) -> DONE (state found; the result stays
on screen) -> SOLVE (turn tracking: the turn model reads every frame, the move decoder turns
the stream into moves in notation, with live TPS). Leaving SOLVE ends the solve: its
``SolveRecord`` is saved and healed in the background. h opens REPLAY, the past solves.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

import cv2
import numpy as np

from mlcube.analytics.solve import LiveTPS, SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.detection.cube import CubeDetection, CubeTracker
from mlcube.detection.face_reader import FaceReader
from mlcube.moves.hold import HOLDS, Hold, Sighting
from mlcube.moves.reader import MoveReader
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import DEFAULT_VIEW, SolverView
from mlcube.state.accumulator import FaceReading, ScanProgress
from mlcube.state.cube import FACES, SOLVED
from mlcube.ui.overlay import (
    CompletionSignal,
    draw_hint,
    draw_keys,
    draw_moves,
    draw_net,
    draw_reading,
    draw_status,
    ui_scale,
)
from mlcube.viz import CYAN, GREEN, ORANGE, RED, WHITE, draw_cube, label

if TYPE_CHECKING:
    from mlcube.analytics.history import SolveHistory
    from mlcube.ui.replay import HistoryScreen


class Mode(Enum):
    SCAN = "SCAN"
    DONE = "DONE"
    SOLVE = "SOLVE"
    REPLAY = "REPLAY"


COLOURS = dict(zip(FACES, ("white", "red", "green", "yellow", "orange", "blue"), strict=True))


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> CubeDetection | None: ...


class Accumulator(Protocol):
    """``mlcube.state.accumulator.ScanAccumulator``'s API (a fake in tests)."""

    def add(self, reading: FaceReading) -> str | None: ...
    def progress(self) -> ScanProgress: ...
    def result(self) -> dict: ...
    def reset(self) -> None: ...


class Facing(Protocol):
    """``mlcube.moves.facing.FacingTracker``'s API: how the cube is held, from its colours."""

    def update(
        self, frame: np.ndarray, cube: CubeDetection | None, timestamp: float
    ) -> Sighting | None: ...
    def start_hold(self, before: float | None = None) -> tuple[Hold, float] | None: ...


class Healer(Protocol):
    """``mlcube.ui.healer.BackgroundHealer``'s API: repairs solves without holding up the app."""

    def submit(self, path: Path, record: SolveRecord) -> None: ...
    def done(self) -> list[tuple[Path, SolveRecord]]: ...


class StageTimes:
    """Smoothed milliseconds per pipeline stage, and frames per second."""

    def __init__(self, smoothing: float = 0.1):
        self.k = smoothing
        self.ms: dict[str, float] = {}
        self.fps = 0.0
        self._last: float | None = None

    @contextmanager
    def stage(self, name: str):
        t0 = time.perf_counter()
        yield
        ms = (time.perf_counter() - t0) * 1000
        self.ms[name] = ms if name not in self.ms else (1 - self.k) * self.ms[name] + self.k * ms

    def tick(self) -> None:
        now = time.perf_counter()
        if self._last is not None:
            fps = 1.0 / max(now - self._last, 1e-6)
            self.fps = fps if self.fps == 0 else (1 - self.k) * self.fps + self.k * fps
        self._last = now

    def text(self) -> str:
        parts = "  ".join(f"{k} {v:4.1f}" for k, v in self.ms.items())
        return f"{self.fps:4.1f} FPS   ms: {parts}"


class TurnTracking:
    """SOLVE mode: frames in, moves in the solver's notation and TPS out.

    ``reader`` turns frames into moves (``mlcube.moves.reader``); moves arrive about 0.1 s after
    they end. Frames without a cube are passed on too, so that the reader knows about the gap.
    ``facing`` watches which colours are up and towards the solver. ``reread`` reads the whole
    solve again at the end, from the trace (``moves.reader.read_trace``): with every frame in
    view at once it gets more right than the live reading.
    """

    def __init__(
        self,
        start_state: str | None,
        reader: MoveReader | None,
        view: SolverView = DEFAULT_VIEW,
        window: float = 3.0,
        facing: Facing | None = None,
        reread: Callable[[SolveTrace, SolverView], list[TimedMove]] | None = None,
    ):
        self.start_state, self.reader, self.view = start_state, reader, view
        self.facing, self.reread = facing, reread
        self._trace: SolveTrace | None = None
        self.sightings: list[Sighting] = []
        self.live = LiveTPS(window)
        self.moves: list[TimedMove] = []
        self.now: float | None = None

    def update(self, frame: np.ndarray, cube: CubeDetection | None, timestamp: float) -> None:
        self.now = timestamp
        if self.reader is not None:
            self._add(self.reader.update(frame, cube, timestamp))
        if self.facing is not None:
            sighting = self.facing.update(frame, cube, timestamp)
            if sighting is not None:
                self.sightings.append(sighting)

    def _add(self, moves: list[TimedMove]) -> None:
        self.moves += moves
        self.live.extend(moves)

    def held(self, sure: float = 0.8) -> tuple[str | None, str | None]:
        """(up, front) centres now, each None unless the colours say so clearly. The top is
        nearly always seen; the front needs the side under the fingers."""
        if not self.sightings:
            return None, None
        p = np.exp(self.sightings[-1].hold_logp)
        ups = {f: sum(q for h, q in zip(HOLDS, p, strict=True) if h.up == f) for f in FACES}
        up = max(ups, key=ups.get)
        best = HOLDS[int(np.argmax(p))]
        return (up if ups[up] > sure else None), (best.front if p.max() > sure else None)

    @property
    def tps(self) -> float | None:
        """TPS (STM) from the first move to now; None before two moves."""
        return self.live.overall(self.now) if len(self.moves) >= 2 else None

    @property
    def rolling_tps(self) -> float:
        return self.live.rolling(self.now)

    def finish(self) -> SolveRecord:
        """Decide the frames the reader still holds and return the solve."""
        if self.reader is not None:
            self._add(self.reader.flush())
        self._trace = self.reader.trace() if hasattr(self.reader, "trace") else None
        moves = list(self.moves)
        if self.reread is not None and self._trace is not None and len(self._trace.times):
            moves = self.reread(self._trace, self.view)
        first = moves[0].start if moves else None
        start_hold = self.facing.start_hold(before=first) if self.facing is not None else None
        return SolveRecord(
            moves=moves,
            start=moves[0].start if moves else None,
            end=max(m.end for m in moves) if moves else None,
            start_state=self.start_state,
            view=self.view.name,
            hold=start_hold[0] if start_hold else None,
        )

    def trace(self) -> SolveTrace | None:
        """What the models saw, for healing and training (after ``finish``); None if the reader
        keeps nothing."""
        if self._trace is not None:
            self._trace.sightings = list(self.sightings)
        return self._trace


def scan_palette(progress: ScanProgress | None) -> np.ndarray | None:
    """(6, 3) LAB colour of each face's stickers (FACES order) in this light, from the scan."""
    if progress is None or progress.state is None or not progress.facelet_seen.any():
        return None
    lab = cv2.cvtColor(progress.facelet_bgr[None], cv2.COLOR_BGR2LAB)[0].astype(float)
    state, rows = np.array(list(progress.state)), []
    for f in FACES:
        own = lab[(state == f) & progress.facelet_seen]
        if not len(own):
            return None
        rows.append(np.median(own, axis=0))
    return np.array(rows)


def solve_report(record: SolveRecord) -> list[str]:
    """Terminal lines for a finished solve: moves, counts, TPS and pauses."""
    if not record.moves:
        return ["Solve: no moves decoded."]
    st = record.stats()
    pauses = f"{len(st.pauses)} pauses, longest {st.longest_pause:.2f} s"
    return [
        f"Moves    : {' '.join(str(m.move) for m in record.moves)}",
        f"Count    : {st.stm} STM, {st.etm} ETM, {st.htm} HTM, {st.qtm} QTM",
        f"Time     : {st.move_time:.2f} s first move to last ({pauses})",
        f"TPS      : {st.tps or 0:.2f} STM, {st.tps_etm or 0:.2f} ETM, "
        f"{st.execution_tps or 0:.2f} STM without pauses",
    ]


def solution_report(result: dict) -> list[str]:
    """Terminal lines for a finished scan: the state and a kociemba solution."""
    state = result["state"]
    lines = [f"State    : {state}"]
    if result.get("rotations"):
        lines.append(f"Rotations: {result['rotations']}")
    if state == SOLVED:  # kociemba answers a solved cube with a 13-move identity
        return [*lines, "Solution : (already solved)"]
    try:
        import kociemba

        lines.append(f"Solution : {kociemba.solve(state)}")
    except ImportError:
        lines.append('(pip install -e ".[solver]" for a solution)')
    except ValueError as err:
        lines.append(f"Solver rejected the state: {err}")
    return lines


class CubeApp:
    """One ``process`` call per frame returns the frame with the overlay drawn on it."""

    KEYS = "r reset | d debug | SPACE solve mode | h past solves | q quit"

    def __init__(
        self,
        detector: Detector,
        accumulator: Accumulator,
        reader: FaceReader | None = None,
        tracker: CubeTracker | None = None,
        signal: CompletionSignal | None = None,
        report: Callable[[str], None] = print,
        auto_solve: float | None = None,
        make_reader: Callable[[SolverView], MoveReader] | None = None,
        view: SolverView = DEFAULT_VIEW,
        make_facing: Callable[..., Facing] | None = None,
        reread: Callable[[SolveTrace, SolverView], list[TimedMove]] | None = None,
        history: SolveHistory | None = None,
        screen: HistoryScreen | None = None,
        healer: Healer | None = None,
        save: bool = True,
        video: str | None = None,
    ):
        self.detector, self.accumulator = detector, accumulator
        self.reader = reader or FaceReader()
        self.tracker = tracker or CubeTracker()
        self.signal = signal or CompletionSignal()
        self.report = report
        self.auto_solve = auto_solve  # seconds after the scan to enter SOLVE by itself
        self.make_reader, self.view = make_reader, view  # one fresh reader per solve
        self.make_facing = make_facing  # (start state, view, palette) -> a fresh tracker
        self.reread = reread
        self.history, self.screen, self.healer = history, screen, healer
        self.save, self.video = save, video  # whether to save solves; the clip they come from
        self.solves: list[SolveRecord] = []  # finished solves, oldest first
        self.last_solve: Path | None = None  # where the newest one was saved
        self.verdict = ""  # one line about the newest solve
        self._spent = False  # the scanned state has been solved: scan again before the next
        self._before_replay = Mode.SCAN
        self.times = StageTimes()
        self.debug = False
        self.mode = Mode.SCAN
        self.progress: ScanProgress | None = None  # frozen once the scan is done
        self.turns: TurnTracking | None = None
        self.result: dict | None = None
        self.readings = 0
        self._scan_start: float | None = None
        self._last: tuple | None = None  # image, cube, reading, timestamp of the last update
        self.camera_note: tuple[str, tuple] | None = None  # live: camera rate, its colour

    # ---------- control ----------
    def reset(self) -> None:
        self.end_solve()
        self.accumulator.reset()
        self.signal.reset()
        self.mode, self.progress, self.turns, self.result = Mode.SCAN, None, None, None
        self.readings, self._scan_start = 0, None
        self._spent, self.verdict = False, ""
        self.report("Reset: scanning.")

    def key(self, k: int) -> bool:
        """Handle a key code. False means quit."""
        if self.mode is Mode.REPLAY:
            if not self.screen.key(k):
                self.mode = self._before_replay
            return True
        if k in (ord("q"), 27):
            return False
        if k == ord("r"):
            self.reset()
        elif k == ord("d"):
            self.debug = not self.debug
        elif k == ord("h") and self.mode is not Mode.SOLVE:
            self.open_replay()
        elif k == ord("n") and self.solves and self.mode is not Mode.SOLVE:
            self.not_solved()
        elif k == ord(" ") and self.mode is Mode.DONE and self._spent:
            self.report("That scan has been solved: press r and scan the cube again.")
        elif k == ord(" ") and self.mode is Mode.DONE and self.progress.state:
            self.start_solve()
        elif k == ord(" ") and self.mode is Mode.SOLVE:
            self.end_solve()
        return True

    def start_solve(self, start_state: str | None = None) -> None:
        """Track turns from the scanned state (or from ``start_state``, e.g. none at all)."""
        if start_state is None and self.progress is not None:
            start_state = self.progress.state
        self.mode = Mode.SOLVE
        reader = self.make_reader(self.view) if self.make_reader else None
        facing = None
        if reader is not None and self.make_facing is not None:
            facing = self.make_facing(start_state, self.view, scan_palette(self.progress))
        self.turns = TurnTracking(start_state, reader, self.view, facing=facing, reread=self.reread)
        if reader is None:
            self.report("Solve mode: no turn model loaded (--turn-model), moves are not read.")
        else:
            self.report(f"Solve mode: tracking turns ({self.view.name} view).")

    def end_solve(self) -> SolveRecord | None:
        """Leave SOLVE: the solve's record, also kept in ``solves``."""
        if self.mode is not Mode.SOLVE or self.turns is None:
            return None
        record = self.turns.finish()
        record.video = self.video
        record.solved = True if record.start_state else None  # n says otherwise
        self.solves.append(record)
        for line in solve_report(record):
            self.report(line)
        if self.history is not None and self.save and record.moves:
            self.last_solve = self.history.add(record, self.turns.trace())
            self.report(f"Saved    : {self.last_solve}  (h: watch it)")
            if self.healer is not None and record.solved:
                self.healer.submit(self.last_solve, record)
                self.verdict = "checking the moves against the solved cube ..."
        self._spent = self.progress is not None
        self.mode = Mode.DONE if self.progress is not None else Mode.SCAN
        self.turns = None
        return record

    def not_solved(self) -> None:
        """The solver stopped before the cube was solved: nothing to heal the moves with."""
        record = self.solves[-1]
        record.solved, record.healed, record.healing = False, None, None
        if self.last_solve is not None:
            self.history.update(self.last_solve, record)
        self.verdict = "noted: not solved"
        self.report("Noted: the cube was not solved at the end of that solve.")

    def open_replay(self) -> None:
        if self.screen is None:
            self.report("No folder of past solves (--solves).")
            return
        self._before_replay, self.mode = self.mode, Mode.REPLAY
        self.screen.open(self.last_solve)

    def _collect_healed(self) -> None:
        for path, healed in self.healer.done() if self.healer is not None else ():
            if path == self.last_solve:
                if not self.solves[-1].solved:  # n was pressed in the meantime
                    continue
                self.solves[-1] = healed
            self.history.update(path, healed)
            info = healed.healing or {}
            self.verdict = info.get("note") or "the moves could not be matched to a solved cube"
            self.report(f"Healing  : {self.verdict}")

    # ---------- per frame ----------
    def process(self, image: np.ndarray, timestamp: float) -> np.ndarray:
        """Analyse one frame and return it with the overlay drawn on it."""
        self.update(image, timestamp)
        return self.render()

    def update(self, image: np.ndarray, timestamp: float) -> None:
        """Analyse one frame. Live, every frame needs this, but only some get shown."""
        self.times.tick()
        self._collect_healed()
        if self.mode is Mode.REPLAY:
            self._last = (image, None, None, timestamp)
            return
        with self.times.stage("detect"):
            cube = self.tracker.update(self.detector.detect(image))
        reading = None
        if self.mode is Mode.SCAN:
            if self._scan_start is None:
                self._scan_start = timestamp
            with self.times.stage("face"):
                reading = self.reader.read(image, cube, timestamp)
            with self.times.stage("scan"):
                if reading is not None:
                    self.accumulator.add(reading)
                    self.readings += 1
                progress = self.accumulator.progress()
            self.progress = progress
            if progress.done:
                self._finish(timestamp)
        elif self.mode is Mode.DONE and self._solve_due(timestamp):
            self.start_solve()
        if self.mode is Mode.SOLVE:
            assert self.turns is not None
            with self.times.stage("turns"):
                self.turns.update(image, cube, timestamp)
        self._last = (image, cube, reading, timestamp)

    def render(self) -> np.ndarray:
        """The last analysed frame with the overlay drawn on it."""
        assert self._last is not None, "call update() first"
        image, cube, reading, timestamp = self._last
        if self.mode is Mode.REPLAY:
            return self.screen.render(image.shape[1], image.shape[0], time.monotonic())
        with self.times.stage("draw"):
            display = image.copy()
            self._draw(display, cube, reading, timestamp)
        return display

    def _solve_due(self, now: float) -> bool:
        since = self.signal.since
        ready = self.progress is not None and self.progress.state is not None
        return (
            ready
            and not self._spent
            and self.auto_solve is not None
            and since is not None
            and (now - since >= self.auto_solve)
        )

    def _finish(self, timestamp: float) -> None:
        self.mode = Mode.DONE
        self.signal.update(True, timestamp)
        try:
            self.result = self.accumulator.result()
        except (RuntimeError, ValueError) as err:
            self.result = {"state": self.progress.state if self.progress else None}
            self.report(f"(no full result: {err})")
        took = timestamp - (timestamp if self._scan_start is None else self._scan_start)
        self.report(f"\nScan complete in {took:.1f} s from {self.readings} face readings.")
        if self.result.get("state"):
            for line in solution_report(self.result):
                self.report(line)

    # ---------- drawing ----------
    def _draw(self, img, cube, reading, now) -> None:
        if self.debug and self.mode is Mode.SCAN:
            self._draw_debug(img)
        if cube is not None:
            draw_cube(img, cube, lost=self.tracker.lost_frames > 0)
        if reading is not None:
            draw_reading(img, reading)

        p = self.progress
        if self.mode is Mode.SCAN:
            if cube is None:
                hint = "show the cube to the camera"
            elif p is not None and p.message:
                hint = p.message
            else:
                hint = "hold one face towards the camera"
            draw_hint(img, hint)
        elif self.mode is Mode.DONE:
            if self._spent:
                draw_hint(img, "h: watch the solve   r: next scan   n: it was not solved", GREEN)
            else:
                draw_hint(img, "SPACE: track turns   r: scan again", GREEN)
        if self.mode is Mode.SOLVE and self.turns is not None:
            if p is not None:
                draw_net(img, p, title="START STATE")
            draw_moves(img, self.turns.moves, self.turns.tps)
            up, front = self.turns.held()
            held = f"{COLOURS[up]} up   " if up else ""
            held += f"{COLOURS[front]} to you   " if up and front else ""
            hint = f"{held}{self.turns.rolling_tps:.1f} TPS last 3 s"
            if self.make_reader is None:
                hint = "no turn model: pass --turn-model"
            draw_hint(img, hint + "   SPACE: end solve", CYAN)
        else:
            if p is not None:
                draw_net(img, p, highlight=self.mode is Mode.DONE)
            self.signal.draw(img, now)

        mode_col = {Mode.SCAN: ORANGE, Mode.DONE: GREEN, Mode.SOLVE: CYAN}[self.mode]
        status = f"{self.mode.value}"
        if self.mode is Mode.SCAN:
            status += f"   {'face' if reading is not None else 'cube' if cube else 'no cube'}"
            status += f"   {self.readings} readings"
        lines = [(status, mode_col), (self.times.text(), WHITE)]
        if self.verdict and self.mode is not Mode.SOLVE:
            lines.append((self.verdict, GREEN))
        draw_status(img, lines + ([self.camera_note] if self.camera_note else []))
        draw_keys(img, self.KEYS)

    def _draw_debug(self, img) -> None:
        """Search area, junction spots and every face candidate (orange: rejected, why)."""
        dbg = self.reader.debug
        s = ui_scale(img)
        x1, y1, x2, y2 = dbg.roi
        if x2 > x1:
            cv2.rectangle(img, (x1, y1), (x2, y2), (120, 120, 120), 1)
        for c in dbg.candidates:
            col = GREEN if not c.reason else ORANGE
            cv2.polylines(img, [c.corners.astype(np.int32)], True, col, 1, cv2.LINE_AA)
            if c.reason:
                x, y = c.corners.max(0).astype(int)
                label(img, c.reason, (x - int(140 * s), y), col, 0.45 * s)
        for x, y in dbg.spots:
            cv2.circle(img, (int(x), int(y)), max(2, int(5 * s)), RED, -1, cv2.LINE_AA)
