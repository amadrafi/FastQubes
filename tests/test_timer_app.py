"""The timer app's solve flow with stand-ins for the camera's models: timing, video, records,
the start check, scans, healing, penalties, sessions and what the page reads."""

import json
import math
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.detection.cube import CubeDetection
from mlcube.moves.hold import HOLD_INDEX, Hold, Sighting
from mlcube.moves.notation import parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.accumulator import ScanProgress
from mlcube.state.cube import FACES, SOLVED, apply_move, apply_sequence
from mlcube.ui.healer import HealQueue
from mlcube.web.controller import TimerApp, cube_model, differing_pieces

FPS = 60.0
SCRAMBLES = ["R U F2", "L D' B", "F R2 U'", "B2 L U", "D R' F", "U2 B L'", "R' D2 F'", "L2 U B'"]
HOLD = Hold("U", "F")


def _state(text):
    return apply_sequence(SOLVED, text)


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


class Detector:
    def __init__(self):
        self.present = True

    def detect(self, image):
        return CubeDetection((800, 400, 1100, 700), None, 0.9) if self.present else None


def _read(top: str, p: float = 0.95) -> np.ndarray:
    logp = np.full((9, 6), math.log((1 - p) / 5))
    for k, c in enumerate(top):
        logp[k, FACES.index(c)] = math.log(p)
    return logp


class Facing:
    """Reads the top of ``cube.state`` (held as ``HOLD``) 12 times a second."""

    made: list = []

    def __init__(self, cube, start_state, view, palette):
        self.cube, self.start_state, self.view, self.palette = cube, start_state, view, palette
        self.sightings, self.resets, self._next = [], 0, -1.0
        Facing.made.append(self)

    def update(self, frame, cube, timestamp):
        if cube is None or timestamp < self._next or self.cube.state is None:
            return None
        self._next = timestamp + 1 / 12
        logp = np.full(24, math.log(0.05 / 23))
        logp[HOLD_INDEX[HOLD]] = math.log(0.95)
        s = Sighting(timestamp, logp, _read(HOLD.orient(self.cube.state)[:9]))
        self.sightings.append(s)
        return s

    def reset(self):
        self.resets += 1
        self.sightings = []

    def start_hold(self, before=None):
        self.before = before
        return HOLD, 0.95


class Cube:
    """The cube in front of the camera (scan frame)."""

    def __init__(self, state=None):
        self.state = state


class MoveReader:
    """Moves from a script, by capture time: each comes out once its end has passed."""

    def __init__(self, script, seen):
        self.script, self.seen, self.times = list(script), seen, []

    def update(self, frame, cube, timestamp):
        self.seen.append(timestamp)
        self.times.append(timestamp)
        out = [m for m in self.script if m.end <= timestamp]
        self.script = [m for m in self.script if m.end > timestamp]
        return out

    def flush(self):
        out, self.script = self.script, []
        return out

    def trace(self):
        n = len(self.times)
        return SolveTrace(np.array(self.times), np.full((n, 55), 1 / 55, np.float32))


class Recorder:
    made: list = []

    def __init__(self, path, fps):
        self.path, self.fps, self.frames, self.start, self.error = path, fps, [], None, None
        self.cancelled = self.closed = False
        Recorder.made.append(self)

    def write(self, image, timestamp):
        self.start = timestamp if self.start is None else self.start
        self.frames.append(timestamp)
        return True

    def close(self):
        self.closed = True
        self.path.write_bytes(b"video")
        return self.path

    def cancel(self):
        self.cancelled = True

    def save_times(self, video):
        np.save(video.with_name(f"{video.stem}.frames.npy"), np.array(self.frames))


class Accumulator:
    """A scan that finishes after ``need`` readings with ``state``."""

    def __init__(self, state, need=40):
        self.state, self.need, self.n = state, need, 0

    def add(self, reading):
        self.n += 1

    def progress(self):
        done = self.n >= self.need
        return ScanProgress(
            face_readings=dict.fromkeys(FACES, self.n),
            facelet_bgr=np.full((54, 3), 200, np.uint8),
            facelet_seen=np.arange(54) < 9 * min(self.n, 6),
            facelet_confidence=np.ones(54),
            oriented=done,
            state=self.state if done else None,
            done=done,
            message="scan complete" if done else "show the red face",
        )


class FaceReader:
    def read(self, image, cube, timestamp):
        return object() if cube is not None else None


def _heal(path, models, note=None, retry=False):
    """The heal stage: keeps the first move, verified; a solve with a ``.fails`` file beside it
    is not healed unless retried."""
    record = SolveRecord.load(path)
    if Path(path).with_suffix(".fails").exists() and not retry:
        info = {"note": "could not be matched", "status": "failed", "models": models.name}
        return {"healed": None, "healing": info}
    info = {"note": "healed", "changes": [], "status": "verified", "models": models.name}
    return {"healed": record.moves[:1], "healing": info | {"retried": retry}, "hold": record.hold}


def _queue(folder):
    return HealQueue(folder, executor=ThreadPoolExecutor(1), heal=_heal, can_read=lambda: False)


@pytest.fixture
def make(tmp_path):
    Facing.made, Recorder.made = [], []

    def build(**kw):
        clock, cube, seen = Clock(), Cube(), []
        script = kw.pop("script", [])
        scan_state = kw.pop("scan_state", None)
        texts = iter(SCRAMBLES)
        app = TimerApp(
            tmp_path / "solves",
            Detector(),
            make_reader=lambda view: MoveReader(script, seen),
            reread=kw.pop("reread", None),
            make_facing=lambda *a: Facing(cube, *a),
            face_reader=FaceReader(),
            make_accumulator=lambda: Accumulator(scan_state or cube.state),
            queue=_queue(tmp_path / "solves") if kw.pop("queue", False) else None,
            make_recorder=kw.pop("make_recorder", Recorder),
            new_scramble=lambda: next(texts),
            scramble_state=_state,
            fps=FPS,
            clock=clock,
            **kw,
        )
        app.cube, app.clock_, app.seen = cube, clock, seen
        return app

    return build


IMAGE = np.zeros((1080, 1920, 3), np.uint8)


def _run(app, until: float):
    """Frames at 60 fps captured before ``until`` (on the app's clock), which is then the time."""
    clock = app.clock_
    while (t := round(clock.t + 1 / FPS, 6)) < until:
        clock.t = t
        app.update(IMAGE, t)
    clock.t = max(clock.t, until)


def _at(app, t: float, action: str):
    _run(app, t)
    return app.input(action, t)


def _moves(text: str, t0: float, step: float = 0.4) -> list[TimedMove]:
    return [
        TimedMove(m, t0 + i * step, t0 + i * step + 0.2) for i, m in enumerate(parse_sequence(text))
    ]


# ------------------------------------------------------------------ a timed solve
def test_a_solve_is_timed_tracked_recorded_and_saved(make):
    app = make(script=_moves("R U R' U'", 2.0))
    app.cube.state = _state(SCRAMBLES[0])
    _run(app, 0.5)
    assert app.snapshot()["check"]["status"] == "ok"
    _at(app, 1.0, "press")
    _run(app, 1.4)
    assert app.snapshot()["phase"] == "ready"
    _at(app, 1.5, "release")
    _run(app, 1.6)
    assert app.snapshot()["phase"] == "running"
    _at(app, 5.0, "press")
    _run(app, 5.5)
    app.settle()
    # the turn tracker saw only frames from the start to the stop
    assert min(app.seen) >= 1.5 and max(app.seen) < 5.0
    rec = Recorder.made[0]
    assert rec.closed and not rec.cancelled
    assert rec.start == pytest.approx(1.0, abs=0.02) and max(rec.frames) < 5.0
    snap = app.snapshot()
    assert snap["phase"] == "stopped"
    assert snap["timer"]["result"] == {"time": pytest.approx(3.5), "penalty": ""}
    sid = snap["last_solve"]
    record = SolveRecord.load(app.folder / f"{sid}.json")
    assert record.time == pytest.approx(3.5) and record.penalty == ""
    assert (record.start, record.end) == (1.5, 5.0)
    assert record.scramble == SCRAMBLES[0] and record.start_state == _state(SCRAMBLES[0])
    assert record.session == app.sessions.current and record.inspection is None
    assert record.solved is True and record.hold == HOLD
    assert record.video == f"{sid}.mp4" and (app.folder / record.video).exists()
    times = np.load(app.folder / f"{sid}.frames.npy")  # each frame's capture time
    assert times.tolist() == rec.frames and times[0] == record.video_start
    assert record.video_start == rec.start
    assert record.start_check == {
        "mode": "scramble",
        "status": "ok",
        "note": record.start_check["note"],
    }
    assert [str(m.move) for m in record.moves] == ["R", "U", "R'", "U'"]
    assert record.trace and (app.folder / record.trace).exists()
    # the next scramble is up, and its check starts afresh
    assert snap["scramble"]["text"] == SCRAMBLES[1] and snap["scramble"]["can_prev"]
    assert snap["live"]["moves"] == ["R", "U", "R'", "U'"]


def test_events_apply_by_capture_time_when_the_analysis_lags(make):
    """The press arrives while frames captured before it are still queued: they are not part
    of the solve, and frames captured after the stop are not either."""
    app = make()
    app.cube.state = _state(SCRAMBLES[0])
    _run(app, 1.0)
    app.input("press", 1.0)
    app.input("release", 1.5)  # the timer starts at 1.5 ...
    app.clock_.t = 4.0
    app.input("press", 4.0)  # ... and stops at 4.0, before any of those frames is analysed
    t = 1.0
    while t < 4.5:
        t = round(t + 1 / FPS, 6)
        app.update(IMAGE, t)
    app.settle()
    assert min(app.seen) >= 1.5 and max(app.seen) < 4.0
    assert Recorder.made[0].start >= 1.0 and max(Recorder.made[0].frames) < 4.0
    record = SolveRecord.load(app.folder / f"{app.snapshot()['last_solve']}.json")
    assert record.time == pytest.approx(2.5)


def test_reread_moves_are_kept_and_the_hold_found_before_their_first_move(make):
    reread_moves = _moves("F R U", 2.5)
    app = make(script=_moves("R U", 2.0), reread=lambda trace, view: reread_moves)
    app.cube.state = _state(SCRAMBLES[0])
    _at(app, 1.0, "press")
    _at(app, 1.5, "release")
    _at(app, 4.0, "press")
    _run(app, 4.2)
    app.settle()
    record = SolveRecord.load(app.folder / f"{app.snapshot()['last_solve']}.json")
    assert [str(m.move) for m in record.moves] == ["F", "R", "U"]
    assert Facing.made[0].before == reread_moves[0].start


def test_frames_the_encoder_dropped_are_reported(make):
    class Dropping(Recorder):  # the real recorder counts frames its full queue threw away
        def close(self):
            self.dropped, self.frames = 600, len(self.frames)
            return super().close()

    app = make(script=_moves("R U", 2.0), make_recorder=Dropping)
    app.cube.state = _state(SCRAMBLES[0])
    _run(app, 0.5)
    _at(app, 1.0, "press")
    _run(app, 1.4)
    _at(app, 1.5, "release")
    _at(app, 4.0, "press")
    _run(app, 4.5)
    app.settle()
    assert any("frames dropped" in e for e in app.snapshot()["errors"])


def test_early_release_throws_the_video_away(make):
    app = make()
    _at(app, 1.0, "press")
    _at(app, 1.1, "release")
    _run(app, 1.3)
    app.settle()
    assert Recorder.made[0].cancelled
    assert app.snapshot()["phase"] == "idle" and app.snapshot()["last_solve"] is None
    assert not list(app.folder.glob("solve_*.json"))


def test_holding_resets_the_facing_tracker(make):
    app = make()
    app.cube.state = _state(SCRAMBLES[0])
    _run(app, 0.5)
    facing = app.facing
    _at(app, 1.0, "press")
    _run(app, 1.2)
    assert facing.resets == 1


def test_inspection_penalty_is_recorded(make):
    app = make()
    app.set_settings({"inspection": True})
    app.cube.state = _state(SCRAMBLES[0])
    _at(app, 1.0, "press")
    _at(app, 1.1, "release")  # inspection starts: so does the video
    _run(app, 3.0)
    snap = app.snapshot()
    assert snap["phase"] == "inspecting" and snap["timer"]["inspection"] == pytest.approx(1.9)
    _at(app, 16.2, "press")
    assert app.snapshot()["timer"]["inspection_penalty"] == "+2"
    _at(app, 16.6, "release")
    _at(app, 20.6, "press")
    _run(app, 20.8)
    app.settle()
    record = SolveRecord.load(app.folder / f"{app.snapshot()['last_solve']}.json")
    assert record.penalty == "+2" and record.inspection == pytest.approx(15.5)
    assert record.time == pytest.approx(4.0) and record.solved is True
    assert Recorder.made[0].start == pytest.approx(1.1, abs=0.02)


def test_without_frames_a_stop_is_still_saved(make):
    app = make()
    _at(app, 1.0, "press")
    _at(app, 1.5, "release")
    app.clock_.t = 4.0
    app.input("press", 4.0)
    app.clock_.t = 6.0  # the camera stopped: no frame since 1.5
    app.poll()
    app.settle()
    record = SolveRecord.load(app.folder / f"{app.snapshot()['last_solve']}.json")
    assert record.time == pytest.approx(2.5)


# ------------------------------------------------------------------ the start check and scans
def test_a_cube_that_is_not_the_scramble_is_scanned(make):
    other = _state("L2 F D'")
    app = make(scan_state=other)
    app.cube.state = other
    _run(app, 0.3)
    assert app.snapshot()["check"]["status"] == "waiting"
    _run(app, 2.0)  # 1.5 s of readings that fit no hold: scan
    snap = app.snapshot()
    assert snap["check"]["status"] == "scanning" and snap["phase"] == "scanning"
    assert "does not match" in snap["check"]["note"]
    _run(app, 3.0)  # the scan finishes
    snap = app.snapshot()
    assert snap["phase"] == "idle" and snap["check"]["status"] == "mismatch"
    assert snap["check"]["scan"]["done"] and "pieces differ" in snap["check"]["note"]
    assert Facing.made[-1].start_state == other  # the scanned state is held from now
    _at(app, 3.5, "press")
    _at(app, 4.0, "release")
    _at(app, 6.0, "press")
    _run(app, 6.2)
    app.settle()
    record = SolveRecord.load(app.folder / f"{app.snapshot()['last_solve']}.json")
    assert record.start_state == other
    assert record.start_check["mode"] == "scramble" and record.start_check["status"] == "mismatch"


def test_finishing_the_scramble_during_the_scan_drops_it(make):
    scramble = _state(SCRAMBLES[0])
    almost = apply_move(scramble, "F'")  # one turn short
    app = make()
    app.cube.state = almost
    _run(app, 2.0)
    assert app.snapshot()["check"]["status"] == "scanning"
    app.cube.state = scramble  # the last turn
    _run(app, 2.6)
    snap = app.snapshot()
    assert snap["phase"] == "idle" and snap["check"]["status"] in ("waiting", "ok")
    _run(app, 3.0)
    assert app.snapshot()["check"]["status"] == "ok"


def test_starting_before_the_check_is_unchecked(make):
    app = make()
    _at(app, 0.1, "press")
    _at(app, 0.5, "release")
    _at(app, 2.0, "press")
    _run(app, 2.2)
    app.settle()
    record = SolveRecord.load(app.folder / f"{app.snapshot()['last_solve']}.json")
    assert record.start_check["status"] == "unchecked"
    assert record.start_state == _state(SCRAMBLES[0])


def test_scan_mode_scans_every_attempt(make):
    app = make()
    app.set_settings({"start_mode": "scan"})
    app.cube.state = _state(SCRAMBLES[0])
    _run(app, 0.05)
    assert app.snapshot()["phase"] == "scanning"
    assert app.snapshot()["check"]["status"] == "scanning"
    _run(app, 1.0)
    snap = app.snapshot()
    assert snap["phase"] == "idle" and snap["check"]["status"] == "ok"
    assert snap["check"]["note"] == "scanned: matches the scramble"
    _at(app, 1.5, "press")
    _at(app, 2.0, "release")
    _at(app, 3.0, "press")
    _run(app, 3.2)
    app.settle()
    record = SolveRecord.load(app.folder / f"{app.snapshot()['last_solve']}.json")
    assert record.start_check["mode"] == "scan" and record.start_check["status"] == "ok"
    _run(app, 3.3)
    snap = app.snapshot()  # the next attempt scans again; the last time stays on show
    assert snap["phase"] == "stopped" and snap["check"]["status"] == "scanning"


def test_a_turn_during_a_scan_starts_it_again(make):
    app = make()
    app.set_settings({"start_mode": "scan"})
    app.cube.state = _state(SCRAMBLES[0])
    _run(app, 0.4)  # part of the way through the scan
    first = app.accumulator
    app.cube.state = apply_move(app.cube.state, "F")  # still scrambling: a side turned
    _run(app, 0.7)
    snap = app.snapshot()
    assert app.accumulator is not first and snap["phase"] == "scanning"
    assert snap["check"]["note"] == "the cube was turned: scanning again"
    _run(app, 2.0)
    snap = app.snapshot()
    assert snap["check"]["status"] == "mismatch" and "pieces differ" in snap["check"]["note"]


def test_escape_while_waiting_starts_the_check_again(make):
    app = make()
    app.set_settings({"start_mode": "scan"})
    app.cube.state = _state(SCRAMBLES[0])
    _run(app, 1.0)
    assert app.snapshot()["phase"] == "idle"
    _at(app, 1.1, "escape")
    _run(app, 1.15)
    assert app.snapshot()["phase"] == "scanning"


def test_differing_pieces():
    a = _state("R")
    assert differing_pieces(a, a) == []
    diff = differing_pieces(SOLVED, a)
    assert len(diff) == 8 and "URF" in diff and "UR" in diff


# ------------------------------------------------------------------ healing, penalties, deletion
def _solve(app, t0: float, length: float = 2.0):
    _at(app, t0, "press")
    _at(app, t0 + 0.5, "release")
    _at(app, t0 + 0.5 + length, "press")
    _at(app, t0 + 0.6 + length, "release")
    _run(app, t0 + 0.8 + length)
    app.settle()
    return app.snapshot()["last_solve"]


def _healed(app, rounds: int = 200):
    """Frames and the server's polls until the healing queue is empty."""
    for _ in range(rounds):
        _run(app, app.clock_.t + 0.05)
        app.poll()
        if not app.snapshot()["healing"]:
            return
    raise AssertionError("the queue did not empty")


def test_healing_runs_when_asked_for_and_keeps_a_penalty_set_meanwhile(make):
    app = make(script=_moves("R U F", 1.2), queue=True)
    app.cube.state = _state(SCRAMBLES[0])
    sid = _solve(app, 0.5)
    for _ in range(5):
        app.poll()
    assert app.snapshot()["healing"] == [] and app.solves()["solves"][0]["status"] is None
    detail = app.solve_detail(sid)
    assert detail["can_heal"] and not detail["heal_stale"] and detail["heal_why_not"] is None
    version = app.solves_version
    app.heal(sid)
    assert app.snapshot()["healing"] == [sid] and app.solves_version > version
    assert app.solves()["solves"][0]["status"] in ("queued", "healing")
    app.set_penalty(sid, "+2")
    _healed(app)
    record = SolveRecord.load(app.solve_path(sid))
    assert record.healing["note"] == "healed" and record.healed is not None
    assert record.healing["status"] == "verified" and record.penalty == "+2"
    summary = app.solves()["solves"][0]
    assert summary["healed"] is True and summary["status"] == "verified"
    assert summary["can_heal"] is True and summary["heal_stale"] is False
    assert summary["healing"] is False and app.snapshot()["queue"]["length"] == 0


def test_manual_dnf_is_not_healed_and_taking_it_back_makes_it_healable(make):
    app = make(script=_moves("R U F", 1.2), queue=True)
    app.cube.state = _state(SCRAMBLES[0])
    sid = _solve(app, 0.5)
    app.heal(sid)
    app.set_penalty(sid, "DNF")  # while it waits to be healed
    record = SolveRecord.load(app.solve_path(sid))
    assert record.solved is False and record.penalty == "DNF" and record.healing is None
    assert app.snapshot()["timer"]["result"]["penalty"] == "DNF"
    _healed(app)  # a stage that a given executor runs goes on (a real worker is ended)
    assert SolveRecord.load(app.solve_path(sid)).healing is None  # the heal that ran is dropped
    detail = app.solve_detail(sid)
    assert not detail["can_heal"] and "DNF" in detail["heal_why_not"]
    assert app.solves()["solves"][0]["can_heal"] is False  # the list knows without the detail
    with pytest.raises(ValueError, match="DNF"):
        app.heal(sid)
    app.set_penalty(sid, "")
    assert SolveRecord.load(app.solve_path(sid)).solved is True
    assert app.snapshot()["healing"] == [] and app.solve_detail(sid)["can_heal"]
    app.heal(sid)
    _healed(app)
    assert SolveRecord.load(app.solve_path(sid)).healing["note"] == "healed"
    with pytest.raises(ValueError):
        app.set_penalty(sid, "+3")


def test_the_queue_waits_while_an_attempt_is_under_way(make):
    app = make(script=_moves("R U F", 1.2), queue=True)
    app.cube.state = _state(SCRAMBLES[0])
    sid = _solve(app, 0.5)
    _at(app, app.clock_.t + 0.1, "press")  # the next attempt begins before healing is asked
    app.heal(sid)
    app.poll()
    waiting = [{"id": sid, "position": 1, "wait": 0}]
    assert app.snapshot()["queue"] == {"length": 1, "current": None, "stage": None, "paused": True,
                                       "progress": None, "queued": waiting}  # fmt: skip
    _at(app, app.clock_.t + 0.1, "escape")
    _healed(app)
    assert SolveRecord.load(app.solve_path(sid)).healing["status"] == "verified"


def test_nothing_is_healed_unless_asked_and_what_was_asked_survives_a_restart(make):
    app = make(script=_moves("R U F", 1.2))
    app.cube.state = _state(SCRAMBLES[0])
    sid = _solve(app, 0.5)
    app.close()
    # a queue the old app filled with every solve itself is not taken
    old = {"version": 1, "models": "x", "items": [{"id": sid, "priority": 2, "added": 1.0}]}
    (app.folder / "queue.json").write_text(json.dumps(old))
    again = make(queue=True)
    assert again.snapshot()["healing"] == []
    again.queue.paused = lambda: True  # asked for, then the app closes before it starts
    again.heal(sid)
    again.close()
    third = make(queue=True)
    assert third.snapshot()["healing"] == [sid]
    _healed(third)
    assert SolveRecord.load(third.solve_path(sid)).healing["status"] == "verified"
    assert make(queue=True).snapshot()["healing"] == []


def test_automatic_healing_queues_every_new_solve_but_not_the_old_ones(make):
    app = make(script=_moves("R U F", 1.2), queue=True)
    app.cube.state = _state(SCRAMBLES[0])
    old = _solve(app, 0.5)  # not asked yet: as manual
    assert app.snapshot()["settings"]["heal_mode"] is None and app.snapshot()["healing"] == []
    app.set_settings({"heal_mode": "auto"})
    assert app.snapshot()["healing"] == []
    new = _solve(app, app.clock_.t + 1.0)
    assert new != old and app.snapshot()["healing"] == [new]
    _healed(app)
    assert SolveRecord.load(app.solve_path(new)).healing["status"] == "verified"
    assert SolveRecord.load(app.solve_path(old)).healing is None
    app.set_settings({"heal_mode": "manual"})
    _solve(app, app.clock_.t + 1.0)
    assert app.snapshot()["healing"] == []


def test_automatic_healing_leaves_out_a_dnf_and_works_without_a_queue(make):
    app = make(queue=True)
    app.set_settings({"inspection": True, "heal_mode": "auto"})
    app.cube.state = _state(SCRAMBLES[0])
    _at(app, 1.0, "press")
    _at(app, 1.1, "release")  # inspection starts
    _at(app, 18.6, "press")
    _at(app, 19.0, "release")  # after 17 s: a DNF
    _at(app, 21.0, "press")
    _run(app, 21.2)
    app.settle()
    sid = app.snapshot()["last_solve"]
    assert SolveRecord.load(app.solve_path(sid)).penalty == "DNF"
    assert app.snapshot()["healing"] == []
    off = make()  # healing is off
    assert off.get_settings()["heal_mode"] == "auto"
    off.set_settings({"inspection": False})
    off.cube.state = _state(SCRAMBLES[0])
    assert _solve(off, 0.5) and off.errors == []


def test_a_failed_healing_can_be_retried_and_healing_stopped(make):
    app = make(script=_moves("R U F", 1.2), queue=True)
    app.cube.state = _state(SCRAMBLES[0])
    sid = _solve(app, 0.5)
    (app.folder / f"{sid}.fails").touch()
    app.heal(sid)
    _healed(app)
    record = SolveRecord.load(app.solve_path(sid))
    assert record.healing["status"] == "failed" and app.solve_detail(sid)["can_heal"]
    app.heal(sid)  # Retry: other settings too
    assert app.queue._items[sid].retry
    _healed(app)
    record = SolveRecord.load(app.solve_path(sid))
    assert record.healing["status"] == "verified" and record.healing["retried"] is True
    app.queue.paused = lambda: True
    app.heal(sid)  # healed: asked again, then stopped before it starts
    assert app.snapshot()["healing"] == [sid] and not app.queue._items[sid].retry
    app.heal(sid, "stop")
    assert app.snapshot()["healing"] == []
    # unsure: tried with other settings too, unless healed with older models (Heal again)
    for models, retry in ((app.queue.models.name, True), ("older", False)):
        record.healing = {"status": "unsure", "models": models}
        record.save(app.solve_path(sid))
        app.heal(sid)
        assert app.queue._items[sid].retry is retry
        app.heal(sid, "stop")
    with pytest.raises(ValueError):
        app.heal(sid, "pause")
    with pytest.raises(KeyError):
        app.heal("solve_20990101_000000")


def test_delete_removes_record_trace_and_video(make):
    app = make(script=_moves("R", 1.2), queue=True)
    app.cube.state = _state(SCRAMBLES[0])
    sid = _solve(app, 0.5)
    assert {p.name.removeprefix(sid) for p in app.folder.glob(f"{sid}.*")} == {
        ".json", ".npz", ".mp4", ".frames.npy"}  # fmt: skip
    (app.folder / f"{sid}.video.npz").write_bytes(b"trace read again")
    app.queue.paused = lambda: True
    app.heal(sid)
    version = app.solves_version
    app.delete_solve(sid)
    assert not list(app.folder.glob(f"{sid}.*"))
    assert app.snapshot()["healing"] == []
    assert app.solves_version > version and app.snapshot()["last_solve"] is None
    with pytest.raises(KeyError):
        app.solve_detail(sid)
    with pytest.raises(KeyError):
        app.solve_path("../settings")


# ------------------------------------------------------------------ sessions, lists, details
def test_sessions_and_the_solve_list(make):
    app = make()
    app.cube.state = _state(SCRAMBLES[0])
    first = _solve(app, 0.5, 2.0)
    sid = app.create_session("OH")
    assert app.snapshot()["session"] == sid
    second = _solve(app, 5.0, 3.0)
    third = _solve(app, 10.0, 4.0)
    listing = app.list_sessions()
    assert listing["current"] == sid
    counts = {s["id"]: s["count"] for s in listing["sessions"]}
    assert counts[sid] == 2 and sum(counts.values()) == 3
    out = app.solves()
    assert [s["id"] for s in out["solves"]] == [third, second]  # newest first
    assert out["stats"]["count"] == 2 and out["stats"]["best"] == pytest.approx(3.0)
    summary = out["solves"][0]
    assert set(summary) >= {"id", "when", "time", "penalty", "moves", "tps", "solved", "healed",
                            "healing", "video"}  # fmt: skip
    assert summary["video"] is True and summary["healing"] is False
    other = app.solves(listing["sessions"][0]["id"])
    assert [s["id"] for s in other["solves"]] == [first]
    app.change_session(sid, {"name": "One hand"})
    assert {s["name"] for s in app.list_sessions()["sessions"]} >= {"One hand"}
    app.change_session(listing["sessions"][0]["id"], {"current": True})
    assert app.snapshot()["session"] == listing["sessions"][0]["id"]
    app.delete_session(sid)
    assert not (app.folder / f"{second}.json").exists()
    assert not (app.folder / f"{second}.mp4").exists()


def test_solve_detail_has_what_the_page_needs(make):
    app = make(script=_moves("R U R' U'", 1.5))
    app.cube.state = _state(SCRAMBLES[0])
    sid = _solve(app, 0.5, 3.0)
    d = app.solve_detail(sid)
    for key in ("id", "when", "time", "penalty", "moves", "tps", "solved", "healed", "healing",
                "video", "record", "held_state", "read", "changes", "outcome", "stages", "stats",
                "video_offset", "scramble", "start_check"):  # fmt: skip
        assert key in d, key
    assert d["moves"][0] == {"move": "R", "start": pytest.approx(0.5), "end": pytest.approx(0.7)}
    assert d["read"] == d["moves"]
    assert d["video"] == f"/video/{sid}.mp4"
    assert d["video_offset"] == pytest.approx(0.5, abs=0.02)
    marks = d["video_frames"]["marks"]  # the video's first and last frame, on the timer's clock
    assert marks[0] == [0, pytest.approx(-0.5, abs=0.02)]
    assert marks[-1][0] == d["video_frames"]["count"] - 1
    assert d["held_state"] == HOLD.orient(_state(SCRAMBLES[0]))
    assert d["outcome"] == {"solved": False, "out_of_place": d["outcome"]["out_of_place"]}
    assert d["stages"] is None  # the moves do not solve this cube
    assert d["stats"]["stm"] == 4 and isinstance(d["stats"]["pauses"], list)
    assert d["record"]["scramble"] == SCRAMBLES[0]
    assert app.video_path(f"{sid}.mp4").exists()
    with pytest.raises(KeyError):
        app.video_path("../solves/x.mp4")


def test_solve_detail_stages_when_the_moves_solve(make):
    scramble = "R U R' U'"
    texts = iter([scramble, *SCRAMBLES])
    app = make(script=_moves("U R U' R'", 1.5))
    app._new_scramble = lambda: next(texts)
    app.scramble("next")
    app.cube.state = _state(scramble)
    sid = _solve(app, 0.5, 3.0)
    d = app.solve_detail(sid)
    assert d["solved"] is True and d["outcome"]["solved"] is True
    assert d["stages"] is not None and d["stages"][-1]["name"] == "PLL"


def test_analytics_has_every_timed_solve_and_what_it_was_made_of(make):
    scramble = "R U R' U'"
    texts = iter([scramble, *SCRAMBLES])
    app = make(script=_moves("U R U' R'", 1.5))
    app._new_scramble = lambda: next(texts)
    app.scramble("next")
    app.cube.state = _state(scramble)
    solved = _solve(app, 0.5, 3.0)
    other = _solve(app, 5.0, 2.0)  # no moves heard: nothing to break down
    out = app.analytics()
    assert out["session"] == app.snapshot()["session"]
    first, second = out["solves"]  # oldest first
    assert (first["id"], second["id"]) == (solved, other)
    assert first["time"] == pytest.approx(3.0) and first["ao5"] is None
    assert len(first["parts"]["stages"]) == 7 and first["parts"]["pll"] == "skip"
    assert second["parts"] is None and second["can_heal"] is False  # healing is off here
    assert app.analytics("nothing") == {
        "session": "nothing",
        "solves": [],
        "cases": {"oll": {}, "pll": {}},
    }
    app.set_penalty(solved, "DNF")  # the record changed: worked out again
    assert app.analytics()["solves"][0]["penalty"] == "DNF"
    app.delete_solve(solved)
    assert [s["id"] for s in app.analytics()["solves"]] == [other]


# ------------------------------------------------------------------ the rest of the page's actions
def test_scrambles_next_and_previous(make):
    app = make()
    first = app.snapshot()["scramble"]
    assert first["text"] == SCRAMBLES[0] and not first["can_prev"]
    assert first["state"] == _state(SCRAMBLES[0])
    assert app.scramble("next")["text"] == SCRAMBLES[1]
    assert app.scramble("prev")["text"] == SCRAMBLES[0]
    assert app.scramble("next")["text"] == SCRAMBLES[1]  # the same one again
    assert app.scramble("next")["text"] == SCRAMBLES[2]
    _at(app, 0.5, "press")
    with pytest.raises(ValueError):
        app.scramble("next")
    with pytest.raises(ValueError):
        app.scramble("sideways")


def test_settings_reach_the_timer_and_the_file(make):
    app = make()
    out = app.set_settings({"hold_time": 0.6, "solve_display": "timer"})
    assert out["hold_time"] == 0.6 and app.timer.hold_time == 0.6
    assert app.get_settings()["solve_display"] == "timer"
    assert (app.folder / "settings.json").exists()
    with pytest.raises(ValueError):
        app.set_settings({"hold_time": "slow"})


def test_snapshot_has_the_contract_fields(make):
    app = make()
    app.cube.state = _state(SCRAMBLES[0])
    snap = app.snapshot()
    assert snap["live"]["camera"] == "starting"
    _run(app, 1.0)
    snap = app.snapshot()
    assert set(snap) >= {"phase", "timer", "scramble", "check", "live", "last_solve", "healing",
                         "settings", "session"}  # fmt: skip
    assert set(snap["timer"]) == {"elapsed", "inspection", "inspection_penalty", "result"}
    assert set(snap["check"]) == {"mode", "status", "note", "scan"}
    assert set(snap["live"]) >= {"moves", "tps", "up", "front", "fps", "camera"}
    assert snap["live"]["camera"] == "ok" and snap["live"]["fps"] == pytest.approx(60, abs=1)
    assert snap["live"]["up"] == "white" and snap["live"]["front"] == "green"
    app.clock_.t = 3.0
    assert app.snapshot()["live"]["camera"] == "lost"


def test_unknown_input_is_refused(make):
    with pytest.raises(ValueError):
        make().input("jump")


def test_camera_picture(make):
    app = make()
    assert app.jpeg() is None
    _run(app, 0.05)
    seq, data = app.jpeg()
    assert data[:2] == b"\xff\xd8" and app.jpeg()[0] == seq


def test_cube_model():
    model = cube_model()
    assert model["faces"] == "URFDLB" and len(model["positions"]) == 54
    assert set(model["moves"]) >= {"R", "Rw", "M", "x", "y", "z"}
    r = model["moves"]["R"]
    assert r["axis"] == [1, 0, 0] and r["layers"] == [1] and sorted(r["perm"]) == list(range(54))


# ------------------------------------------------------------------ the camera's settings
class Switch:
    """``CameraSwitch``'s part the app uses."""

    def __init__(self):
        self.name, self.error, self.chosen = "Desk", None, []

    def names(self):
        return ["Desk", "Laptop"]

    def select(self, want):
        self.chosen.append(want)


def test_the_camera_and_its_place_are_changed_from_the_page(make):
    app = make()
    assert app.cameras() == {"cameras": [], "name": None}  # a clip: nothing to choose
    app.camera = Switch()
    assert app.cameras() == {"cameras": ["Desk", "Laptop"], "name": "Desk"}
    _run(app, 0.5)
    app.set_settings({"camera": "Laptop"})
    app.set_settings({"camera": None})
    app.set_settings({"hold_time": 0.2})
    assert app.camera.chosen == ["Laptop", 0]
    app.set_settings({"view": "facing"})
    _run(app, 0.6)
    assert app.view.name == "facing" and app.facing.view.name == "facing"
    app.camera.error = "Desk is not connected."
    assert app.snapshot()["live"]["camera_error"] == "Desk is not connected."
    app.input("press", 0.7)
    _run(app, 1.2)
    app.input("release", 1.2)
    _run(app, 1.5)
    with pytest.raises(ValueError, match="during a solve"):
        app.set_settings({"view": "behind", "hold_time": 1.0})
    assert app.get_settings()["view"] == "facing" and app.get_settings()["hold_time"] == 0.2


def test_the_video_is_written_at_the_rate_the_camera_delivers(make):
    app = make()
    for rate, video in ((60, 60), (57, 60), (30, 30), (29, 30), (24.5, 24)):
        app._stamps.clear()
        assert app._rate() == 60  # not known yet: what was asked for
        app._stamps.extend(i / rate for i in range(40))
        assert app._rate() == video


def test_old_videos_go_once_a_limit_is_set(make):
    app = make()
    app.folder.mkdir(exist_ok=True)
    old = [app.folder / f"solve_20250101_00000{i}.mp4" for i in range(2)]
    for path in old:
        path.write_bytes(b"x" * 2000)
    app._prune()
    assert all(p.exists() for p in old)  # 0: all are kept
    app.set_settings({"video_gb": 1e-6})
    app._prune()
    assert not old[0].exists() and old[1].exists()
