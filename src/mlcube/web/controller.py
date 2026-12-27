"""The timer app's solve flow, free of camera and HTTP code so that tests drive it.

``TimerApp.update(frame, timestamp)`` takes every camera frame, in order, on the analysis thread;
the page's actions (``input``, ``scramble``, settings, sessions, solves) come from the server's
threads. One attempt, as ``docs/design/timer-app.md`` has it:

1. Waiting (idle or stopped): the cube is found in each frame and ``FacingTracker`` reads the face
   on top. ``scramble`` mode checks it against the scramble (``web.check.StartCheck``); when it
   fits no hold a scan starts (``FaceReader`` + ``ScanAccumulator``), and a finished scan is the
   start state. ``scan`` mode scans every attempt and compares the scan with the scramble. A side
   turned (``TurnWatch``) means the cube is still being scrambled: the scan starts again.
2. The attempt begins (inspection, else the hold): the video starts (``web.recorder``). Holding
   resets the facing tracker, so that the hold at the first move comes from the start state.
3. The timer runs: ``TurnTracking`` reads the moves (the turn model runs only now).
4. The stop: the record (format 3) and its trace are saved, the moves read again from the trace,
   and the next scramble comes up. Healing is asked for on the solve's page (``heal``), or for
   every new solve by the ``heal_mode`` setting: the solve joins the healing queue
   (``ui.healer.HealQueue``), is read again from its video and healed, ``verified`` / ``unsure`` /
   ``failed``, in a process that is stopped while an attempt is under way and ended when the
   solve is deleted, marked DNF or its healing stopped.

The timer itself (``web.timer``) runs on ``time.monotonic()`` when the page's event arrives; its
events are applied to the frames by capture time, so the frames before the start never reach
the turn tracker and the frames after the stop are not in the video, however far the analysis
lags. Saving runs on a thread of its own so the analysis never waits for it.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
import threading
import time
from collections import deque
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, replace
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np

from mlcube.analytics.history import LEGACY, Entry, Sessions, SolveHistory
from mlcube.analytics.solve import PENALTIES, SolveRecord, move_count
from mlcube.analytics.transfer import import_solves, too_many_videos
from mlcube.moves.view import SolverView
from mlcube.state.cube import FACES
from mlcube.state.inference import CORNER_FACELETS, EDGE_FACELETS
from mlcube.ui.app import COLOURS, StageTimes, TurnTracking, scan_palette
from mlcube.ui.healer import NEW, WAITING, healable, video_trace_path
from mlcube.web.check import StartCheck, TurnWatch
from mlcube.web.recorder import frame_marks, frame_times_path, load_times, prune_videos
from mlcube.web.settings import SettingsStore
from mlcube.web.timer import ATTEMPT, CANCEL, HOLD, START, STOP, Result, Timer

log = logging.getLogger(__name__)

PICTURE_WIDTH = 960
_ID = re.compile(r"^solve_\d{8}_\d{6}(?:_\d+)?$")
_SLOT = {i: FACES[i // 9] for i in range(54)}
# Sticker colours for the page's cube (official Rubik's shades), by face letter.
HEX = {
    "U": "#ffffff",
    "R": "#b71234",
    "F": "#009b48",
    "D": "#ffd500",
    "L": "#ff5800",
    "B": "#0046ad",
}


def differing_pieces(a: str, b: str) -> list[str]:
    """The pieces (named by their slot, e.g. "URF", "UF") whose stickers differ in two states."""
    out = []
    for piece in CORNER_FACELETS + EDGE_FACELETS:
        if any(a[i] != b[i] for i in piece):
            out.append("".join(_SLOT[i] for i in piece))
    return out


def _hex(bgr) -> str:
    b, g, r = (int(v) for v in bgr)
    return f"#{r:02x}{g:02x}{b:02x}"


def _when(path: Path) -> datetime:
    try:
        return datetime.strptime(path.stem[6:21], "%Y%m%d_%H%M%S")
    except ValueError:
        return datetime.fromtimestamp(path.stat().st_mtime)


def _rel(moves, t0: float) -> list[dict]:
    return [{"move": str(m.move), "start": m.start - t0, "end": m.end - t0} for m in moves]


def _default_scrambler() -> tuple[Callable[[], str], Callable[[str], str]]:
    from mlcube.analytics.scramble import new_scramble, scramble_state

    return new_scramble, scramble_state


class TimerApp:
    """The timer, its solves and the camera's part in them; see the module docstring.

    ``folder``: the solves (records, traces, videos), ``sessions.json`` and ``settings.json``.
    ``detector``: the learned box detector. ``make_reader(view)``: a fresh move reader per solve
    (None: moves are not read); ``reread(trace, view)``: the moves read again at the end.
    ``make_facing(start_state, view, palette)``: a ``FacingTracker``. ``face_reader`` and
    ``make_accumulator()``: the scan (None: no scans). ``queue``: a ``HealQueue`` of this folder
    (None: no healing); a solve is queued when its healing is asked for (``heal``).
    ``make_recorder(path, fps)``: a ``Recorder`` (None: no videos). ``new_scramble()`` and
    ``scramble_state(text)``: default ``mlcube.analytics.scramble``. ``fps``: the camera's rate,
    for the videos. ``clock``: the clock key events are timed on (frames carry the same one).
    """

    LOST = 1.0  # seconds without a frame: the camera is lost (and events are applied anyway)

    def __init__(
        self,
        folder: str | Path,
        detector,
        *,
        make_reader: Callable | None = None,
        reread: Callable | None = None,
        make_facing: Callable | None = None,
        face_reader=None,
        make_accumulator: Callable | None = None,
        queue=None,
        make_recorder: Callable | None = None,
        new_scramble: Callable[[], str] | None = None,
        scramble_state: Callable[[str], str] | None = None,
        view: SolverView | None = None,
        fps: float = 60.0,
        clock: Callable[[], float] = time.monotonic,
        tracker=None,
    ):
        from mlcube.detection.cube import CubeTracker

        self.folder = Path(folder)
        self.detector, self.tracker = detector, tracker or CubeTracker()
        self.make_reader, self.reread, self.make_facing = make_reader, reread, make_facing
        self.face_reader, self.make_accumulator = face_reader, make_accumulator
        self.queue, self.make_recorder = queue, make_recorder
        if new_scramble is None or scramble_state is None:
            new_scramble, scramble_state = _default_scrambler()
        self._new_scramble, self._state_of = new_scramble, scramble_state
        self.view, self.fps, self.clock = view or SolverView("overhead"), fps, clock
        self.history = SolveHistory(self.folder)
        self.sessions = Sessions(self.folder)
        self.settings = SettingsStore(self.folder / "settings.json")
        self.timer = Timer(self.settings.values["inspection"], self.settings.values["hold_time"])
        self.times = StageTimes()
        # Per analysed frame: (ms, what it did: "solve", "scan" or "wait", video recording, a
        # healing stage running meanwhile, capture time).
        self.frame_ms: deque[tuple[float, str, bool, bool, float]] = deque(maxlen=200_000)
        self.source: Callable[[], dict] | None = None  # the runner's counts (dropped frames)
        self.camera = None  # a ``capture.webcam.CameraSwitch``; None: it cannot be changed
        self.errors: list[str] = []

        self._lock = threading.RLock()  # what the server's threads share with the analysis
        self._files = threading.RLock()  # solve files: read, change, write
        self._heal_lock = threading.Lock()
        self._work = threading.Lock()  # the analysis objects below (``update``, ``poll``)
        self._jpeg_lock = threading.Lock()
        self._finisher = ThreadPoolExecutor(1, thread_name_prefix="finisher")

        # Shared (under ``_lock``).
        self._events: list[tuple[float, str, Result | None]] = []
        self._scrambles: list[tuple[str, str]] = []  # (text, state)
        self._index = -1
        self._refresh = True  # the start check must begin again (scramble, mode, escape)
        self._check_view = {"mode": "", "status": "waiting", "note": "", "scan": None}
        self._scanning = False
        self._live: dict = {"moves": [], "tps": None, "up": None, "front": None}
        self._stamps: deque[float] = deque(maxlen=240)
        self._last_wall: float | None = None  # clock time the last frame was analysed
        self.last_solve: str | None = None
        self._queue_seen = -1  # the queue's version when the page was last told
        self.solves_version = 0
        self._session = self.sessions.current
        self._picture: tuple | None = None  # (seq, image, box, lost)
        self._jpeg: tuple[int, bytes] | None = None
        self._seq = 0
        self._summaries: dict[str, tuple] = {}  # id -> (file key, summary without "healing")
        self._breakdowns: dict[str, tuple] = {}  # id -> (file key, analytics.breakdown)

        # The analysis thread's own (under ``_work``).
        self.facing = None
        self.check: StartCheck | None = None
        self.watch = TurnWatch()
        self.accumulator = None
        self.scan: tuple[str, object, str, str] | None = None  # state, progress, status, note
        self.turns: TurnTracking | None = None
        self.recorder = None
        self.palette: np.ndarray | None = None  # sticker colours from the last scan
        self._attempt: dict | None = None
        self._ring: deque[tuple[np.ndarray, float]] = deque(maxlen=4)
        self._scan_shown = -1.0
        self._attempts = 0

        self._push_scramble(self._new_scramble())
        if self.queue is not None:
            self.queue.paused = lambda: self.timer.in_attempt  # read without the lock: a hint
            self.queue.scan()

    # ================================================================ per frame (analysis thread)
    def update(self, image: np.ndarray, timestamp: float) -> None:
        """Analyse one camera frame (capture ``timestamp``, on ``clock``)."""
        t0 = time.perf_counter()
        with self._work:
            self.times.tick()
            self._apply_events(timestamp)
            self._maybe_refresh()
            with self.times.stage("detect"):
                cube = self.tracker.update(self.detector.detect(image))
            if self.recorder is not None:
                self.recorder.write(image, timestamp)
            if self.turns is not None:
                with self.times.stage("turns"):
                    self.turns.update(image, cube, timestamp)
                self._publish_solve()
            else:
                with self.times.stage("watch"):
                    self._watch(image, cube, timestamp)
            self._ring.append((image, timestamp))
            now = self.clock()
            with self._lock:
                self.timer.tick(now)
                self._seq += 1
                box = None if cube is None else tuple(int(v) for v in cube.box)
                self._picture = (self._seq, image, box, self.tracker.lost_frames > 0)
                self._stamps.append(timestamp)
                self._last_wall = now
            kind = "solve" if self.turns else "scan" if self._scanning else "wait"
            recording = self.recorder is not None
            healing = self.queue is not None and self.queue.busy
        ms = 1000 * (time.perf_counter() - t0)
        self.frame_ms.append((ms, kind, recording, healing, timestamp))

    def poll(self) -> None:
        """Called now and then by the server: moves the healing queue on and, when the camera has
        stopped sending frames, applies the timer's events without them."""
        now = self.clock()
        with self._lock:
            self.timer.tick(now)
            lost = self._last_wall is None or now - self._last_wall > self.LOST
        self._advance_queue()
        if not lost or not self._work.acquire(blocking=False):
            return
        try:
            self._apply_events(now)
            self._maybe_refresh()
        finally:
            self._work.release()

    # ---------------------------------------------------------------- the timer's events
    def _apply_events(self, t: float) -> None:
        """The events that happened before this frame was captured, in order."""
        with self._lock:
            due = [e for e in self._events if e[0] <= t]
            self._events = [e for e in self._events if e[0] > t]
        for when, name, result in due:
            try:
                if name == ATTEMPT:
                    self._begin(when)
                elif name == HOLD and self.facing is not None:
                    self.facing.reset()
                elif name == START:
                    self._start()
                elif name == STOP:
                    self._stop(result)
                elif name == CANCEL:
                    self._cancel()
            except Exception as err:  # noqa: BLE001 (the timer must keep working)
                self._error(f"{name}: {type(err).__name__}: {err}")

    def _begin(self, when: float) -> None:
        with self._lock:
            text, state = self._scrambles[self._index]
            self._live = {**self._live, "moves": [], "tps": None}
        self._attempts += 1
        self._attempt = {"scramble": text, "state": state, "session": self._session}
        if self.facing is None and self.make_facing is not None:  # the next scramble is not in
            self.facing = self.make_facing(state, self.view, self.palette)
        if self.make_recorder is not None:
            path = self.folder / f".attempt_{os.getpid()}_{self._attempts}.mp4"
            self.folder.mkdir(parents=True, exist_ok=True)
            self.recorder = self.make_recorder(path, self._rate())
            for image, ts in self._ring:  # frames analysed before the event was known
                if ts >= when:
                    self.recorder.write(image, ts)

    def _rate(self) -> float:
        """Frames a second for the next video: ``fps`` when the camera delivers it, else the
        usual rate nearest to what it does deliver (many webcams stop at 30), so that the video
        plays at the speed of the solve."""
        with self._lock:
            gaps = np.diff(list(self._stamps)[-60:])
        if len(gaps) < 10 or not (gap := float(np.median(gaps))) > 0 or 1 / gap >= 0.9 * self.fps:
            return self.fps
        return float(min((10, 15, 20, 24, 25, 30, 50), key=lambda r: abs(r - 1 / gap)))

    def _start(self) -> None:
        if self._attempt is None:
            self._begin(self.clock())
        state, check = self._start_choice()
        self._attempt.update(start_state=state, start_check=check)
        self.accumulator = None if self.scan is None else self.accumulator
        with self._lock:
            self._scanning = False
        reader = self.make_reader(self.view) if self.make_reader is not None else None
        self.turns = TurnTracking(state, reader, self.view, facing=self.facing, reread=None)

    def _start_choice(self) -> tuple[str, dict]:
        """The start state of the solve beginning now, and how it was checked."""
        mode, scramble = self.settings.values["start_mode"], self._attempt["state"]
        if self.scan is not None:
            state, _, status, note = self.scan
            return state, {"mode": mode, "status": status, "note": note}
        if (
            mode == "scramble"
            and self.check is not None
            and self.check.status in ("ok", "mismatch")
        ):
            note = self.check.note
            if self.check.status == "mismatch":
                note = "the top face did not match the scramble; started before the scan was done"
            return scramble, {"mode": mode, "status": self.check.status, "note": note}
        why = "the scan" if mode == "scan" or self.accumulator is not None else "the check"
        return scramble, {"mode": mode, "status": "unchecked", "note": f"started before {why}"}

    def _stop(self, result: Result | None) -> None:
        turns, recorder, attempt, facing = self.turns, self.recorder, self._attempt, self.facing
        self.turns = self.recorder = self._attempt = self.facing = None
        if result is None or attempt is None:
            if recorder is not None:
                recorder.cancel()
            return
        if "start_state" not in attempt:  # stopped without a start seen (no frames)
            attempt["start_state"], attempt["start_check"] = self._start_choice_for(attempt)
        record = turns.finish() if turns is not None else SolveRecord()
        trace = turns.trace() if turns is not None else None
        job = {"record": record, "trace": trace, "facing": facing, "recorder": recorder}
        self._finisher.submit(self._save, job, result, attempt)

    def _start_choice_for(self, attempt: dict) -> tuple[str, dict]:
        mode = self.settings.values["start_mode"]
        return attempt["state"], {"mode": mode, "status": "unchecked", "note": "no frames"}

    def _cancel(self) -> None:
        if self.recorder is not None:
            self.recorder.cancel()
        self.recorder, self._attempt = None, None

    # ---------------------------------------------------------------- waiting: check and scan
    def _maybe_refresh(self) -> None:
        with self._lock:
            due = self._refresh and self._attempt is None and self.turns is None
            if not due:
                return
            self._refresh = False
            state = self._scrambles[self._index][1]
        self._new_check(state)

    def _new_check(self, state: str) -> None:
        """Start checking ``state`` (the current scramble's) afresh."""
        mode = self.settings.values["start_mode"]
        self.check = StartCheck(state) if mode == "scramble" else None
        self.watch, self.scan = TurnWatch(), None
        self.facing = self.make_facing(state, self.view, self.palette) if self.make_facing else None
        self.accumulator = None
        with self._lock:
            self._check_view["scan"] = None
            self._scanning = False
        if mode == "scan":
            self._start_scan()
        if self.accumulator is not None:
            self._publish_check(mode, "scanning", "show each face to the camera")
        else:
            self._publish_check(mode, "waiting", "show the cube to the camera")

    def _start_scan(self) -> None:
        if self.make_accumulator is None or self.face_reader is None:
            return
        self.accumulator = self.make_accumulator()
        self.scan = None
        with self._lock:
            self._scanning = True

    def _stop_scan(self) -> None:
        self.accumulator = None
        with self._lock:
            self._scanning = False

    def _watch(self, image, cube, t: float) -> None:
        """Waiting or before the start: how the cube is held, the check, the scan."""
        mode = self.settings.values["start_mode"]
        sighting = self.facing.update(image, cube, t) if self.facing is not None else None
        if sighting is not None:
            if self._attempt is None and len(self.facing.sightings) > 400:
                del self.facing.sightings[:-200]  # waiting a long time: keep the recent ones
            up, front = TurnTracking.held(SimpleNamespace(sightings=[sighting]))
            with self._lock:
                self._live["up"] = COLOURS.get(up) if up else None
                self._live["front"] = COLOURS.get(front) if front else None
            if sighting.up_logp is not None:
                self._judge(mode, t, sighting.up_logp)
        if self.accumulator is not None and self.scan is None:
            with self.times.stage("scan"):
                self._scan_frame(image, cube, t)

    def _judge(self, mode: str, t: float, up_logp: np.ndarray) -> None:
        turned = self.watch.add(up_logp)
        if turned and (self.scan is not None or self.accumulator is not None):
            # The cube was turned: a scan of it, done or not, is of another cube now.
            if self.scan is not None and self.make_facing is not None:
                with self._lock:
                    scramble = self._scrambles[self._index][1]
                self.facing = self.make_facing(scramble, self.view, self.palette)
            self.scan = None
            if mode == "scan":
                self._start_scan()
                self._publish_check(mode, "scanning", "the cube was turned: scanning again")
            else:
                self._stop_scan()
        if mode != "scramble" or self.check is None or self.scan is not None:
            return
        self.check.add(t, up_logp)
        if self.check.status == "mismatch" and self.accumulator is None:
            self._start_scan()
        elif self.check.status != "mismatch" and self.accumulator is not None:
            self._stop_scan()
        status = "scanning" if self.accumulator is not None else self.check.status
        self._publish_check(mode, status, self.check.note)

    def _scan_frame(self, image, cube, t: float) -> None:
        reading = self.face_reader.read(image, cube, t)
        if reading is not None:
            self.accumulator.add(reading)
        progress = self.accumulator.progress()
        if progress.done and progress.state:
            self._scanned(progress)
        elif t - self._scan_shown >= 0.1 or reading is not None:
            self._scan_shown = t
            with self._lock:
                self._check_view = {**self._check_view, "scan": self._scan_json(progress)}

    def _scanned(self, progress) -> None:
        """A finished scan: the start state of the next solve, compared with the scramble."""
        with self._lock:
            scramble = self._scrambles[self._index][1]
            self._scanning = False
        state, mode = progress.state, self.settings.values["start_mode"]
        diff = differing_pieces(state, scramble)
        if diff:
            shown = ", ".join(diff[:6]) + (" ..." if len(diff) > 6 else "")
            status, note = (
                "mismatch",
                f"scanned: {len(diff)} pieces differ from the scramble ({shown})",
            )
        else:
            status, note = "ok", "scanned: matches the scramble"
        self.scan = (state, progress, status, note)
        palette = scan_palette(progress)
        self.palette = palette if palette is not None else self.palette
        if self.make_facing is not None:
            self.facing = self.make_facing(state, self.view, self.palette)
        self._publish_check(mode, status, note, self._scan_json(progress))

    @staticmethod
    def _scan_json(progress) -> dict:
        return {
            "facelets": [
                _hex(c) if seen else None
                for c, seen in zip(progress.facelet_bgr, progress.facelet_seen, strict=True)
            ],
            "faces": dict(progress.face_readings),
            "message": progress.message,
            "done": bool(progress.done),
        }  # fmt: skip

    def _publish_check(self, mode: str, status: str, note: str, scan: dict | None = None) -> None:
        with self._lock:
            keep = self._check_view.get("scan") if self.accumulator is not None else None
            self._check_view = {"mode": mode, "status": status, "note": note, "scan": scan or keep}

    def _publish_solve(self) -> None:
        turns = self.turns
        up, front = turns.held()
        with self._lock:
            self._live = {
                "moves": [str(m.move) for m in turns.moves],
                "tps": turns.tps,
                "up": COLOURS.get(up) if up else None,
                "front": COLOURS.get(front) if front else None,
            }

    # ---------------------------------------------------------------- saving (finisher thread)
    def _save(self, job: dict, result: Result, attempt: dict) -> None:
        try:
            self._push_scramble(self._new_scramble())  # the next one comes up at once
        except Exception as err:  # noqa: BLE001
            self._error(f"no new scramble: {type(err).__name__}: {err}")
        try:
            record, trace, recorder = job["record"], job["trace"], job["recorder"]
            if self.reread is not None and trace is not None and len(trace.times):
                try:
                    self._reread(record, trace, job["facing"])
                except Exception as err:  # noqa: BLE001 (the moves as read live stay)
                    self._error(f"reading the moves again failed: {type(err).__name__}: {err}")
            video = recorder.close() if recorder is not None else None
            if recorder is not None and recorder.error:
                self._error(f"video: {recorder.error}")
            if recorder is not None and getattr(recorder, "dropped", 0):
                self._error(  # healing then reads the live trace, not the video (healer.covers)
                    f"video: {recorder.dropped} of {recorder.dropped + recorder.frames} frames "
                    "dropped: the encoder fell behind (the computer was busy)"
                )
            record = replace(
                record,
                start=result.start,
                end=result.stop,
                start_state=attempt["start_state"],
                view=self.view.name,
                video=None,
                solved=True,
                time=result.time,
                penalty=result.penalty,
                scramble=attempt["scramble"],
                session=attempt["session"],
                inspection=result.inspection,
                video_start=recorder.start if video else None,
                start_check=attempt["start_check"],
            )
            with self._files:
                path = self.history.add(record, trace)
                if video is not None:
                    final = path.with_suffix(".mp4")
                    os.replace(video, final)
                    if hasattr(recorder, "save_times"):  # each frame's capture time
                        recorder.save_times(final)
                    record.video = final.name
                    self.history.update(path, record)
            self._heal_new(path.stem, record)  # before the pruning: it spares what waits
            self._prune()
            with self._lock:
                self.last_solve = path.stem
                self.solves_version += 1
        except Exception as err:  # noqa: BLE001
            log.exception("saving the solve failed")
            self._error(f"saving the solve failed: {type(err).__name__}: {err}")

    def _heal_new(self, sid: str, record: SolveRecord) -> None:
        """Queue a solve just saved when the ``heal_mode`` setting says so; a DNF is not."""
        if self.queue is None or self.get_settings()["heal_mode"] != "auto":
            return
        if record.penalty != "DNF" and healable(record):
            with self._heal_lock:
                self.queue.add(sid, NEW)

    def _prune(self) -> None:
        """Keep the videos within the ``video_gb`` setting (0: all are kept)."""
        limit = self.get_settings()["video_gb"]
        if limit:
            waiting = set(self.queue.waiting()) if self.queue is not None else set()
            with self._files:
                prune_videos(self.folder, limit * 1e9, waiting)

    def _reread(self, record: SolveRecord, trace, facing) -> None:
        """The whole solve read again from its trace (``TurnTracking.finish``'s last step, here
        so that the analysis does not wait for it), and the hold before its first move."""
        record.moves = self.reread(trace, self.view)
        first = record.moves[0].start if record.moves else None
        hold = facing.start_hold(before=first) if facing is not None else None
        record.hold = hold[0] if hold else record.hold

    def _advance_queue(self, done: list | None = None) -> None:
        """Finished solves into their records; the page is told when the queue changed."""
        if self.queue is None:
            return
        with self._heal_lock:
            done = self.queue.poll() if done is None else done
            version = self.queue.version
        for path, fields in done:
            path = Path(path)
            with self._files:
                try:
                    current = SolveRecord.load(path)
                except (OSError, ValueError):
                    continue  # deleted meanwhile
                if current.solved is False:  # a DNF meanwhile
                    continue
                for key, value in fields.items():
                    setattr(current, key, value)
                self.history.update(path, current)
        if done or version != self._queue_seen:
            self._queue_seen = version
            with self._lock:
                self.solves_version += 1

    def _error(self, text: str) -> None:
        log.error(text)
        with self._lock:
            self.errors = [*self.errors[-19:], text]

    # ================================================================ the page's actions
    def input(self, action: str, now: float | None = None) -> list[str]:
        """``press``, ``release`` or ``escape``, timed when it arrives. Escape while waiting
        starts the start check (or the scan) again."""
        now = self.clock() if now is None else now
        with self._lock:
            if action == "press":
                events = self.timer.press(now)
            elif action == "release":
                events = self.timer.release(now)
            elif action == "escape":
                events = self.timer.escape(now)
                if not events and not self.timer.in_attempt:
                    self._refresh = True
            else:
                raise ValueError(f"unknown action {action!r}")
            for e in events:
                self._events.append((now, e, self.timer.result if e == STOP else None))
            attempt = self.timer.in_attempt
        if attempt and self.queue is not None:
            self.queue.pause()  # at once: the next poll may be a quarter second away
        return events

    def scramble(self, action: str) -> dict:
        """``next`` (a new one after the last) or ``prev``; not during an attempt."""
        if action not in ("next", "prev"):
            raise ValueError(f"unknown action {action!r}")
        with self._lock:
            if self.timer.in_attempt:
                raise ValueError("the scramble cannot change during an attempt")
            at_end = self._index == len(self._scrambles) - 1
        if action == "next" and at_end:
            self._push_scramble(self._new_scramble())
        else:
            with self._lock:
                step = 1 if action == "next" else -1
                self._index = min(max(self._index + step, 0), len(self._scrambles) - 1)
                self._refresh = True
        return self.snapshot()["scramble"]

    def _push_scramble(self, text: str) -> None:
        state = self._state_of(text)
        with self._lock:
            self._scrambles.append((text, state))
            self._index = len(self._scrambles) - 1
            self._refresh = True

    def get_settings(self) -> dict:
        with self._lock:
            return dict(self.settings.values)

    def set_settings(self, changes: dict) -> dict:
        if not isinstance(changes, dict):
            raise ValueError("settings must be an object")
        with self._lock:
            before = dict(self.settings.values)
            if self.timer.in_attempt and {"camera", "view"} & set(changes):
                raise ValueError("the camera cannot be changed during a solve")
            values = self.settings.update(changes)
            self.timer.inspection, self.timer.hold_time = values["inspection"], values["hold_time"]
            if "view" in changes and values["view"] != self.view.name:
                self.view = SolverView(values["view"])
                self._refresh = True
            if values["start_mode"] != before["start_mode"]:
                self._refresh = True
            if "camera" in changes and self.camera is not None:
                self.camera.select(values["camera"] if values["camera"] is not None else 0)
            return dict(values)

    def cameras(self) -> dict:
        """The cameras to choose from, and the one that is open (``name``; None: none is)."""
        if self.camera is None:
            return {"cameras": [], "name": None}
        return {"cameras": self.camera.names(), "name": self.camera.name}

    # ---------------------------------------------------------------- sessions
    def list_sessions(self) -> dict:
        sessions = self.sessions.list()
        return {
            "current": self.sessions.current,
            "sessions": [{"id": s["id"], "name": s["name"], "count": s["count"]} for s in sessions],
        }

    def create_session(self, name: str) -> str:
        with self._files:
            sid = self.sessions.create(name)
        self._sessions_changed()
        return sid

    def change_session(self, sid: str, body: dict) -> None:
        """``{"name"}`` renames, ``{"current": true}`` selects."""
        with self._files:
            if "name" in body:
                self.sessions.rename(sid, body["name"])
            if body.get("current"):
                self.sessions.select(sid)
            if "name" not in body and not body.get("current"):
                raise ValueError('give "name" or "current": true')
        self._sessions_changed()

    def delete_session(self, sid: str) -> None:
        with self._files:
            paths = [e.path for e in self.history.entries(sid)]
            self.sessions.delete(sid)
        for path in paths:
            self._forget(path)
        self._sessions_changed()

    def _forget(self, path: Path) -> None:
        """What else a deleted solve left: its frame times, the trace read from its video and its
        place in the queue."""
        video_trace_path(path).unlink(missing_ok=True)
        frame_times_path(path.with_suffix(".mp4")).unlink(missing_ok=True)
        if self.queue is not None:
            with self._heal_lock:
                self.queue.remove(path.stem)

    def import_solves(self, folder: str) -> dict:
        """Copies in the solves of another folder that are not here (``analytics.transfer``).
        When its videos do not fit in ``video_gb``, all are kept from now on (``kept_all``):
        else the next solve would delete them."""
        with self._files:
            got = import_solves(folder, self.folder)
        got["kept_all"] = too_many_videos(got, self.folder, self.get_settings()["video_gb"])
        if got["kept_all"]:
            self.set_settings({"video_gb": 0})
        self._sessions_changed()
        return got

    def storage(self) -> dict:
        """Where the solves are and the space their files take, in bytes; of it the videos'."""
        total = videos = 0
        try:
            files = list(self.folder.iterdir())
        except FileNotFoundError:  # no solve saved yet
            files = []
        for path in files:
            try:
                size = path.stat().st_size if path.is_file() else 0
            except FileNotFoundError:  # deleted meanwhile
                continue
            total += size
            videos += size if path.suffix == ".mp4" else 0
        return {"folder": str(self.folder.resolve()), "bytes": total, "video_bytes": videos}

    def open_folder(self) -> None:
        """Shows the solves' folder in Finder."""
        folder = self.folder.resolve()
        folder.mkdir(parents=True, exist_ok=True)
        done = subprocess.run(
            ["/usr/bin/open", str(folder)], capture_output=True, text=True, timeout=10
        )
        if done.returncode:
            raise RuntimeError(done.stderr.strip() or f"could not open {folder}")

    def _sessions_changed(self) -> None:
        current = self.sessions.current
        with self._lock:
            self._session = current
            self.solves_version += 1

    # ---------------------------------------------------------------- solves
    def solve_path(self, sid: str) -> Path:
        """The record of a solve id; KeyError if there is none."""
        if not _ID.match(sid or ""):
            raise KeyError(f"no solve {sid!r}")
        path = self.folder / f"{sid}.json"
        if not path.exists():
            raise KeyError(f"no solve {sid!r}")
        return path

    def solves(self, session: str | None = None) -> dict:
        """``{"solves": [summary] newest first, "stats", "session"}``."""
        from mlcube.analytics.stats import session_stats

        session = session or self._session
        with self._files:
            entries = self.history.entries(session)
            summaries = [self._summary(e) for e in entries]
        results = [e.record.result for e in reversed(entries)]
        return {"solves": summaries, "stats": session_stats(results), "session": session}

    def _summary(self, entry: Entry) -> dict:
        from mlcube.ui.replay import outcome

        path, record = entry.path, entry.record
        sid = path.stem
        key = self._file_key(path)
        cached = self._summaries.get(sid)
        if cached is None or cached[0] != key:
            best = record.best_moves
            stm = move_count(best, "STM")
            if record.time:
                tps = stm / record.time
            else:
                tps = replace(record, moves=best).stats().tps
            video = bool(record.video) and Path(record.video).name == record.video
            video = video and (path.parent / record.video).exists()
            summary = {
                "id": sid,
                "when": entry.when.isoformat(timespec="seconds"),
                "time": record.time,
                "penalty": record.penalty,
                "moves": stm,
                "tps": tps,
                "solved": outcome(record, best).solved,
                "healed": record.healed is not None,
                "video": video,
                "session": record.session or LEGACY,
                "status": (record.healing or {}).get("status"),
            }
            self._summaries[sid] = cached = (key, summary)
        waiting = self.queue.state(sid) if self.queue is not None else None
        status = waiting or cached[1]["status"]
        return {
            **cached[1],
            "status": status,
            "healing": status in WAITING,
            "can_heal": self.queue is not None and healable(record),
            "heal_stale": self.queue is not None and self.queue.stale(record),
        }

    def analytics(self, session: str | None = None) -> dict:
        """A session's timed solves for the analytics page, oldest first, each with its running
        ao5 and ao12 and what it was made of (``analytics.breakdown``; null without moves that
        solve the cube), and pictures of the last-layer cases among them."""
        from mlcube.analytics.breakdown import SKIP, picture
        from mlcube.analytics.stats import running

        session = session or self._session
        with self._files:
            entries = [e for e in self.history.entries(session) if e.record.time is not None]
            summaries = [self._summary(e) for e in entries]
            keys = [self._file_key(e.path) for e in entries]
        entries.reverse()
        summaries.reverse()
        keys.reverse()
        results = [e.record.result for e in entries]
        averages = {n: running(results, n) for n in (5, 12)}
        solves, cases = [], {"oll": {}, "pll": {}}
        for i, (entry, summary, key) in enumerate(zip(entries, summaries, keys, strict=True)):
            parts = self._breakdown(entry, key) if summary["solved"] else None
            for kind, seen in cases.items():
                name = parts and parts[kind]
                if name and name != SKIP and name not in seen:
                    seen[name] = picture(kind, name)
            solves.append(
                {
                    **{
                        k: summary[k]
                        for k in ("id", "when", "time", "penalty", "status", "can_heal")
                    },
                    "inspection": entry.record.inspection,
                    "ao5": averages[5][i],
                    "ao12": averages[12][i],
                    "parts": parts,
                }
            )
        return {"session": session, "solves": solves, "cases": cases}

    @staticmethod
    def _file_key(path: Path) -> tuple[int, int]:
        """Changes with the file: what was worked out from it is good for as long as it stays."""
        st = path.stat()
        return st.st_mtime_ns, st.st_size

    def _breakdown(self, entry: Entry, key: tuple) -> dict | None:
        """``analytics.breakdown`` of a solve, worked out once for each version of its record."""
        from mlcube.analytics.breakdown import breakdown
        from mlcube.ui.replay import outcome

        sid = entry.path.stem
        cached = self._breakdowns.get(sid)
        if cached is None or cached[0] != key:
            record = entry.record
            held = outcome(record, record.best_moves).start  # the hold found, if none is recorded
            self._breakdowns[sid] = cached = (key, breakdown(record, held))
        return cached[1]

    def solve_detail(self, sid: str) -> dict:
        from mlcube.analytics.cfop import stages
        from mlcube.analytics.doubts import doubts
        from mlcube.ui.replay import outcome

        path = self.solve_path(sid)
        with self._files:
            record = SolveRecord.load(path)
            summary = self._summary(Entry(path, _when(path), record))
        best = record.best_moves
        t0 = _zero(record)
        result = outcome(record, best)
        held = result.start if result.start is not None else record.held_state
        stats = asdict(replace(record, moves=best).stats())
        stats["pauses"] = [
            {"after": p["after"], "start": p["start"] - t0, "end": p["end"] - t0,
             "duration": p["end"] - p["start"]} for p in stats["pauses"]
        ]  # fmt: skip
        offset = None
        if record.start is not None and record.video_start is not None:
            offset = record.start - record.video_start
        times = load_times(path.with_name(record.video)) if summary["video"] else None
        frames = None
        if times is not None and len(times) > 1 and record.start is not None:
            frames = {"count": len(times), "marks": frame_marks(times, record.start)}
        queue = self.queue
        return {
            **summary,
            "heal_why_not": None if queue is None or healable(record) else _unhealable(record),
            "record": record.to_dict(),
            "held_state": held,
            "moves": _rel(best, t0),
            "read": _rel(record.moves, t0),
            "changes": (record.healing or {}).get("changes"),
            "outcome": {"solved": result.solved, "out_of_place": result.misplaced},
            "stages": stages(held, best, t0) if held and result.solved else None,
            "doubts": doubts(record, t0),
            "stats": stats,
            "video": f"/video/{record.video}" if summary["video"] else None,
            "video_offset": offset,
            "video_frames": frames,
            "scramble": record.scramble,
            "start_check": record.start_check,
        }

    def set_penalty(self, sid: str, penalty: str) -> None:
        """A manual DNF says the cube was not solved: its healing is dropped, and stopped if
        under way. Taking it back makes it healable again (healing is asked for: ``heal``)."""
        if penalty not in PENALTIES:
            raise ValueError(f"penalty must be one of {PENALTIES}")
        path = self.solve_path(sid)
        drop = False
        with self._files:
            record = SolveRecord.load(path)
            if record.penalty == penalty:
                return
            record.penalty = penalty
            if penalty == "DNF":
                record.solved, record.healed, record.healing = False, None, None
                drop = True
            elif record.solved is False:
                record.solved = True
            self.history.update(path, record)
        if self.queue is not None and drop:
            with self._heal_lock:
                self.queue.remove(sid)
        with self._lock:
            if sid == self.last_solve and self.timer.result is not None:
                self.timer.result = replace(self.timer.result, penalty=penalty)
            self.solves_version += 1

    def mark(self, sid: str, start: float, said: str) -> None:
        """What the person said of a moment in doubt (``analytics.doubts``): "right", "wrong" or
        "" to take it back."""
        from mlcube.analytics.doubts import mark

        path = self.solve_path(sid)
        with self._files:
            record = SolveRecord.load(path)
            mark(record, _zero(record), start, said)
            self.history.update(path, record)
        with self._lock:
            self.solves_version += 1

    def heal(self, sid: str, action: str = "start") -> None:
        """``start``: queue the solve's healing (the page's Reconstruct, Retry and Reconstruct
        again; after a failed healing, or an unsure one with the current models, it tries other
        settings too, ``ui.healer.heal_stage``). ``stop``: take it out of the queue, ending the
        healing under way."""
        if action not in ("start", "stop"):
            raise ValueError(f"unknown action {action!r}")
        if self.queue is None:
            raise ValueError("reconstruction is off")
        path = self.solve_path(sid)
        if action == "stop":
            with self._heal_lock:
                self.queue.remove(sid)
        else:
            with self._files:
                record = SolveRecord.load(path)
            if not healable(record):
                raise ValueError(_unhealable(record))
            status = (record.healing or {}).get("status")
            retry = status == "failed" or (status == "unsure" and not self.queue.stale(record))
            with self._heal_lock:
                self.queue.add(sid, NEW, retry=retry)
        self._advance_queue()  # starts it now if nothing runs; the page is told

    def delete_solve(self, sid: str) -> None:
        path = self.solve_path(sid)
        with self._files:
            self.history.delete(path)
        self._forget(path)
        with self._lock:
            self._summaries.pop(sid, None)
            self._breakdowns.pop(sid, None)
            if self.last_solve == sid:
                self.last_solve = None
            self.solves_version += 1

    def video_path(self, name: str) -> Path:
        """A solve's video file by name; KeyError unless it is one beside the records."""
        if not re.fullmatch(r"solve_\d{8}_\d{6}(?:_\d+)?\.mp4", name or ""):
            raise KeyError(name)
        path = self.folder / name
        if not path.is_file():
            raise KeyError(name)
        return path

    # ================================================================ reading the state
    def snapshot(self) -> dict:
        """The state snapshot of the contract (plus ``live.dropped``, ``live.ms``, ``errors``)."""
        now = self.clock()
        with self._lock:
            t = self.timer
            t.tick(now)
            phase = t.phase
            if phase == "idle" and self._scanning:  # stopped stays: the last time stays shown
                phase = "scanning"
            used = t.inspection_used(now)
            text, state = self._scrambles[self._index]
            recent = (
                [s for s in self._stamps if self._stamps[-1] - s <= 1.0] if self._stamps else []
            )
            fps = (len(recent) - 1) / max(recent[-1] - recent[0], 1e-6) if len(recent) > 1 else 0.0
            if self._last_wall is None:
                camera = "starting"
            elif now - self._last_wall > self.LOST:
                camera = "lost"
            else:
                camera = "ok" if fps >= 0.9 * self.fps else "slow"
            source = self.source() if self.source is not None else {}
            queue = self.queue
            return {
                "phase": phase,
                "timer": {
                    "elapsed": round(t.elapsed(now), 3),
                    "inspection": None if used is None else round(used, 3),
                    "inspection_penalty": t.penalty_now(now) if t.in_attempt else "",
                    "result": None if t.result is None else t.result.to_dict(),
                },
                "scramble": {"text": text, "state": state, "can_prev": self._index > 0},
                "check": dict(self._check_view),
                "live": {
                    **self._live,
                    "fps": round(fps, 1),
                    "camera": camera,
                    "camera_error": getattr(self.camera, "error", None),
                    "dropped": source.get("dropped", 0),
                    "ms": {k: round(v, 1) for k, v in self.times.ms.items()},
                },
                "last_solve": self.last_solve,
                "healing": queue.waiting() if queue is not None else [],
                "queue": queue.snapshot() if queue is not None else None,
                "settings": dict(self.settings.values),
                "session": self._session,
                "errors": list(self.errors),
            }

    def jpeg(self, width: int = PICTURE_WIDTH, quality: int = 80) -> tuple[int, bytes] | None:
        """The newest frame, ``width`` px wide with the cube's box, as JPEG: (frame number,
        bytes); None before the first frame. Encoded once per frame however many watch."""
        with self._lock:
            picture = self._picture
        if picture is None:
            return None
        with self._jpeg_lock:
            if self._jpeg is not None and self._jpeg[0] == picture[0]:
                return self._jpeg
            seq, image, box, lost = picture
            scale = width / image.shape[1]
            small = cv2.resize(
                image, (width, round(image.shape[0] * scale)), interpolation=cv2.INTER_AREA
            )
            if box is not None:
                x1, y1, x2, y2 = (round(v * scale) for v in box)
                colour = (0, 165, 255) if lost else (80, 220, 80)
                cv2.rectangle(small, (x1, y1), (x2, y2), colour, 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, quality])
            self._jpeg = (seq, buf.tobytes()) if ok else self._jpeg
            return self._jpeg

    def settle(self) -> None:
        """Wait until the solves stopped so far are saved (healing may still run)."""
        self._finisher.submit(lambda: None).result()

    def close(self, timeout: float = 30.0) -> None:
        """Save a solve that was stopped, wait for the stage of healing under way (up to
        ``timeout``; what is still queued waits for the next start), drop an attempt still
        under way."""
        with self._work:
            self._apply_events(self.clock())
        self._finisher.shutdown(wait=True)
        with self._work:
            if self.recorder is not None:
                self.recorder.cancel()
                self.recorder = None
        if self.queue is not None:
            with self._heal_lock:
                done = self.queue.finish(timeout)
            self._advance_queue(done)


def _zero(record: SolveRecord) -> float:
    """The capture time a solve's times are told from: the timer's start, else the first move."""
    if record.start is not None:
        return record.start
    return record.best_moves[0].start if record.best_moves else 0.0


def _unhealable(record: SolveRecord) -> str:
    """Why a solve cannot be healed (``healer.healable`` says no)."""
    if record.solved is False:
        return "the solve is marked not solved (DNF)"
    if record.start_state is None:
        return "the solve has no start state"
    return "the solve has no moves and no trace"


def cube_model() -> dict:
    """``GET /api/cube``: stickers, colours and every move's axis, layers and permutation."""
    from mlcube.state.cube import _MOVE_AXES, _NRM, _POS, move_permutation

    return {
        "faces": FACES,
        "colours": dict(HEX),
        "positions": _POS.tolist(),
        "normals": _NRM.tolist(),
        "moves": {
            base: {
                "axis": list(axis),
                "layers": list(layers),
                "perm": move_permutation(base).tolist(),
            }
            for base, (axis, layers) in _MOVE_AXES.items()
        },
    }
