"""The live app's loop, free of camera and window code so tests and clip runs drive it.

Modes: SCAN (show the cube around; faces accumulate) -> DONE (state found; the result stays
on screen) -> SOLVE (turn tracking: the turn model reads every frame, the move decoder turns
the stream into moves in notation, with live TPS). Leaving SOLVE ends the solve and gives its
``SolveRecord``.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from contextlib import contextmanager
from enum import Enum
from typing import Protocol

import cv2
import numpy as np

from mlcube.analytics.solve import LiveTPS, SolveRecord
from mlcube.detection.cube import CubeDetection, CubeTracker
from mlcube.detection.face_reader import FaceReader
from mlcube.moves.decoder import TurnDecoder, to_moves
from mlcube.moves.turns import TimedMove, TurnEstimate
from mlcube.moves.view import DEFAULT_VIEW, SolverView
from mlcube.state.accumulator import FaceReading, ScanProgress
from mlcube.state.cube import SOLVED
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


class Mode(Enum):
    SCAN = "SCAN"
    DONE = "DONE"
    SOLVE = "SOLVE"


class Detector(Protocol):
    def detect(self, frame: np.ndarray) -> CubeDetection | None: ...


class Accumulator(Protocol):
    """``mlcube.state.accumulator.ScanAccumulator``'s API (a fake in tests)."""

    def add(self, reading: FaceReading) -> str | None: ...
    def progress(self) -> ScanProgress: ...
    def result(self) -> dict: ...
    def reset(self) -> None: ...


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


class TurnModelLike(Protocol):
    def predict(self, frame: np.ndarray, det: CubeDetection, timestamp: float) -> TurnEstimate: ...


class TurnTracking:
    """SOLVE mode: frames in, moves in the solver's notation and TPS out.

    Per frame with a cube, the turn model gives a ``TurnEstimate``; the decoder (angle
    unwrapping over time) turns the stream into layer turns, and ``view`` (where the camera is
    relative to the solver) names them. Frames without a cube are skipped; the decoder sees the
    gap in the timestamps. Moves arrive about 0.1 s after they end (decoder latency).
    """

    def __init__(
        self,
        start_state: str | None,
        model: TurnModelLike | None,
        view: SolverView = DEFAULT_VIEW,
        window: float = 3.0,
    ):
        self.start_state, self.model, self.view = start_state, model, view
        self.decoder = TurnDecoder()
        self.live = LiveTPS(window)
        self.moves: list[TimedMove] = []
        self.now: float | None = None

    def update(self, frame: np.ndarray, cube: CubeDetection | None, timestamp: float) -> None:
        self.now = timestamp
        if self.model is None or cube is None:
            return
        self._add(self.decoder.update(self.model.predict(frame, cube, timestamp)))

    def _add(self, turns) -> None:
        moves = to_moves(turns, self.view)
        self.moves += moves
        self.live.extend(moves)

    @property
    def tps(self) -> float | None:
        """TPS (STM) from the first move to now; None before two moves."""
        return self.live.overall(self.now) if len(self.moves) >= 2 else None

    @property
    def rolling_tps(self) -> float:
        return self.live.rolling(self.now)

    def finish(self) -> SolveRecord:
        """Decide the frames still in the decoder and return the solve."""
        self._add(self.decoder.flush())
        return SolveRecord(
            moves=list(self.moves),
            start=self.moves[0].start if self.moves else None,
            end=max(m.end for m in self.moves) if self.moves else None,
            start_state=self.start_state,
            view=self.view.name,
        )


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

    KEYS = "r reset | d debug | SPACE solve mode | q quit"

    def __init__(
        self,
        detector: Detector,
        accumulator: Accumulator,
        reader: FaceReader | None = None,
        tracker: CubeTracker | None = None,
        signal: CompletionSignal | None = None,
        report: Callable[[str], None] = print,
        auto_solve: float | None = None,
        turn_model: TurnModelLike | None = None,
        view: SolverView = DEFAULT_VIEW,
    ):
        self.detector, self.accumulator = detector, accumulator
        self.reader = reader or FaceReader()
        self.tracker = tracker or CubeTracker()
        self.signal = signal or CompletionSignal()
        self.report = report
        self.auto_solve = auto_solve  # seconds after the scan to enter SOLVE by itself
        self.turn_model, self.view = turn_model, view
        self.solves: list[SolveRecord] = []  # finished solves, oldest first
        self.times = StageTimes()
        self.debug = False
        self.mode = Mode.SCAN
        self.progress: ScanProgress | None = None  # frozen once the scan is done
        self.turns: TurnTracking | None = None
        self.result: dict | None = None
        self.readings = 0
        self._scan_start: float | None = None

    # ---------- control ----------
    def reset(self) -> None:
        self.end_solve()
        self.accumulator.reset()
        self.signal.reset()
        self.mode, self.progress, self.turns, self.result = Mode.SCAN, None, None, None
        self.readings, self._scan_start = 0, None
        self.report("Reset: scanning.")

    def key(self, k: int) -> bool:
        """Handle a key code. False means quit."""
        if k in (ord("q"), 27):
            return False
        if k == ord("r"):
            self.reset()
        elif k == ord("d"):
            self.debug = not self.debug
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
        self.turns = TurnTracking(start_state, self.turn_model, self.view)
        if self.turn_model is None:
            self.report("Solve mode: no turn model loaded (--turn-model), moves are not read.")
        else:
            self.report(f"Solve mode: tracking turns ({self.view.name} view).")

    def end_solve(self) -> SolveRecord | None:
        """Leave SOLVE: the solve's record, also kept in ``solves``."""
        if self.mode is not Mode.SOLVE or self.turns is None:
            return None
        record = self.turns.finish()
        self.solves.append(record)
        for line in solve_report(record):
            self.report(line)
        self.mode = Mode.DONE if self.progress is not None else Mode.SCAN
        self.turns = None
        return record

    # ---------- per frame ----------
    def process(self, image: np.ndarray, timestamp: float) -> np.ndarray:
        self.times.tick()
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

        with self.times.stage("draw"):
            display = image.copy()
            self._draw(display, cube, reading, timestamp)
        return display

    def _solve_due(self, now: float) -> bool:
        since = self.signal.since
        ready = self.progress is not None and self.progress.state is not None
        return (
            ready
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
            draw_hint(img, "SPACE: track turns   r: scan again", GREEN)
        if self.mode is Mode.SOLVE and self.turns is not None:
            if p is not None:
                draw_net(img, p, title="START STATE")
            draw_moves(img, self.turns.moves, self.turns.tps)
            hint = f"{self.view.name} view   {self.turns.rolling_tps:.1f} TPS last 3 s"
            if self.turn_model is None:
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
        draw_status(img, [(status, mode_col), (self.times.text(), WHITE)])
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
