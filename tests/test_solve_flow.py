"""After the scan: hold, saving, healing and looking back, with stand-ins for the models."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import numpy as np

from mlcube.analytics.trace import SolveTrace
from mlcube.moves.hold import HOLD_INDEX, Hold, Sighting
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import FACES
from mlcube.ui.app import Mode, scan_palette
from mlcube.ui.healer import BackgroundHealer

from .test_overlay import STATE, _app, _blank

HOLD = Hold("D", "R")


class Reader:
    def __init__(self, view):
        self.todo = [TimedMove(m, i, i + 0.5) for i, m in enumerate(parse_sequence("R U F"))]

    def update(self, frame, cube, timestamp):
        return [self.todo.pop(0)] if self.todo else []

    def flush(self):
        return []

    def trace(self):
        return SolveTrace(np.arange(3.0), np.eye(55)[:3])


class Facing:
    def __init__(self, start_state, view, palette):
        self.start_state, self.palette = start_state, palette

    def update(self, frame, cube, timestamp):
        logp = np.full(24, np.log(0.05 / 23))
        logp[HOLD_INDEX[HOLD]] = np.log(0.95)
        return Sighting(timestamp, logp)

    def start_hold(self, before=None):
        self.before = before
        return HOLD, 0.95


class History:
    def __init__(self, folder):
        self.folder, self.saved, self.traces = folder, {}, {}

    def add(self, record, trace=None):
        path = self.folder / f"solve_{len(self.saved)}.json"
        self.saved[path], self.traces[path] = replace(record), trace
        return path

    def update(self, path, record):
        self.saved[path] = replace(record)


class Screen:
    def __init__(self):
        self.keys, self.opened = [], 0

    def open(self, path=None):
        self.opened += 1

    def key(self, k):
        self.keys.append(k)
        return k != ord("q")

    def render(self, width, height, now):
        return np.full((height, width, 3), 7, np.uint8)


def _healed(path, record):
    return replace(record, healed=record.moves[:2], healing={"confidence": 0.8, "note": "1 fixed"})


def _solved_app(tmp_path, heal=_healed):
    """The app just after a scan and one tracked solve."""
    healer = BackgroundHealer(ThreadPoolExecutor(1), heal)
    app, _, lines = _app(
        make_reader=Reader, make_facing=Facing, history=History(tmp_path), screen=Screen(),
        healer=healer,
    )  # fmt: skip
    t = 0.0
    while app.mode is Mode.SCAN:
        app.process(_blank(), t)
        t += 1
    app.key(ord(" "))
    for _ in range(4):
        app.process(_blank(), t)
        t += 1
    assert app.turns.held() == (HOLD.up, HOLD.front)
    app.key(ord(" "))
    return app, lines


def test_a_solve_is_saved_with_its_hold_and_trace_then_healed(tmp_path):
    app, lines = _solved_app(tmp_path)
    path, record = app.last_solve, app.solves[-1]
    assert record.hold == HOLD and record.solved and record.start_state == STATE
    assert len(app.history.traces[path].sightings) == 4
    for p, healed in app.healer.finish():  # what update() does once the healer is ready
        app.healer.done = lambda p=p, healed=healed: [(p, healed)]
    app.process(_blank(), 99)
    saved = app.history.saved[path]
    assert [str(m.move) for m in saved.healed] == ["R", "U"] and app.solves[-1] == saved
    assert app.verdict == "1 fixed" and any("1 fixed" in line for line in lines)


def test_not_solved_drops_the_healing(tmp_path):
    app, _ = _solved_app(tmp_path)
    app.key(ord("n"))
    assert app.history.saved[app.last_solve].solved is False
    while app.healer.busy:
        app.process(_blank(), 99)
    saved = app.history.saved[app.last_solve]
    assert saved.solved is False and saved.healed is None  # the late result is ignored


def test_a_failing_healer_does_not_stop_the_app(tmp_path):
    def broken(path, record):
        raise RuntimeError("no luck")

    app, _ = _solved_app(tmp_path, broken)
    while app.healer.busy:
        app.process(_blank(), 99)
    assert "no luck" in app.verdict and app.history.saved[app.last_solve].healed is None


def test_a_scan_is_good_for_one_solve(tmp_path):
    app, lines = _solved_app(tmp_path)
    app.key(ord(" "))
    assert app.mode is Mode.DONE and "scan the cube again" in lines[-1]
    app.key(ord("r"))
    assert app.mode is Mode.SCAN


def test_replay_takes_the_keys_and_the_picture_until_it_is_left(tmp_path):
    app, _ = _solved_app(tmp_path)
    app.key(ord("h"))
    assert app.mode is Mode.REPLAY and app.screen.opened == 1
    out = app.process(_blank(), 100)
    assert (out == 7).all() and out.shape == _blank().shape
    assert app.key(ord("r")) and app.mode is Mode.REPLAY  # not a reset
    assert app.key(ord("q")) and app.mode is Mode.DONE  # leaves the screen, not the app
    assert app.screen.keys == [ord("r"), ord("q")]


def test_without_a_folder_h_explains(tmp_path):
    app, _, lines = _app()
    app.key(ord("h"))
    assert app.mode is Mode.SCAN and "--solves" in lines[-1]


def test_palette_is_the_colour_of_each_faces_stickers():
    app, _, _ = _app()
    assert scan_palette(None) is None
    t = 0.0
    while app.mode is Mode.SCAN:
        app.process(_blank(), t)
        t += 1
    p = app.progress
    colours = np.array([[200, 200, 200], [20, 20, 200], [20, 160, 20], [20, 200, 200],
                        [20, 110, 230], [180, 60, 20]], np.uint8)  # fmt: skip
    p = replace(
        p,
        facelet_bgr=colours[[FACES.index(c) for c in p.state]],
        facelet_seen=np.ones(54, bool),
    )
    lab = scan_palette(p)
    assert lab.shape == (6, 3) and lab[0, 0] > 190 and len({tuple(r) for r in lab}) == 6


def test_the_whole_solve_is_read_again_from_its_trace_at_the_end(tmp_path):
    def reread(trace, view):
        assert len(trace.times) == 3
        return [TimedMove(Move("L"), 0.5, 0.6)]

    app, _, _ = _app(make_reader=Reader, history=History(tmp_path), reread=reread)
    app.start_solve(STATE)
    for t in range(4):
        app.process(_blank(), float(t))
    assert [str(m.move) for m in app.turns.moves] == ["R", "U", "F"]  # live
    record = app.end_solve()
    assert [str(m.move) for m in record.moves] == ["L"] and record.start == 0.5
    assert app.history.traces[app.last_solve] is not None
