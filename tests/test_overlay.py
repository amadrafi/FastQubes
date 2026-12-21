from functools import partial

import numpy as np
import pytest

from mlcube.detection.cube import CubeDetection
from mlcube.detection.face_reader import ReaderDebug
from mlcube.moves.notation import parse_sequence
from mlcube.moves.reader import AngleReader
from mlcube.moves.simulate import simulate_solve
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import SolverView
from mlcube.state.accumulator import FaceReading, ScanProgress
from mlcube.state.cube import FACES, SOLVED
from mlcube.ui.app import CubeApp, Mode, solution_report, solve_report
from mlcube.ui.overlay import (
    UNSEEN,
    CompletionSignal,
    draw_moves,
    draw_net,
    draw_reading,
    facelet_kinds,
    format_moves,
    net_layout,
)
from mlcube.viz import GREEN, ORANGE

from .helpers import FACE_BGR, scrambled

STATE = scrambled()
SIZES = [(1080, 1920), (720, 1280)]


def _blank(shape=(720, 1280)) -> np.ndarray:
    return np.full((*shape, 3), 40, np.uint8)


def _progress(seen_faces="F", state=None, done=False, conf=1.0) -> ScanProgress:
    seen = np.zeros(54, bool)
    for f in seen_faces:
        k = FACES.index(f)
        seen[9 * k : 9 * k + 9] = True
    letters = state or STATE
    bgr = np.array([FACE_BGR[c] if s else UNSEEN for c, s in zip(letters, seen, strict=True)])
    return ScanProgress(
        face_readings={f: (5 if f in seen_faces else 0) for f in FACES},
        facelet_bgr=bgr.astype(np.uint8),
        facelet_seen=seen,
        facelet_confidence=np.full(54, conf),
        oriented=state is not None,
        state=state,
        done=done,
        message="show the white face",
    )


def _reading(t: float = 0.0) -> FaceReading:
    colours = STATE[18:27]
    bgr = np.array([FACE_BGR[c] for c in colours], np.uint8)
    corners = np.float32([[500, 200], [800, 220], [780, 520], [490, 500]])
    return FaceReading(bgr.astype(np.float32), np.ones(9, bool), t, corners, bgr)


class FakeAccumulator:
    """``ScanAccumulator``'s API: every reading counts for F; done after ``need``."""

    def __init__(self, state: str = STATE, need: int = 3):
        self.state, self.need = state, need
        self.reset()

    def reset(self) -> None:
        self.count = 0

    def add(self, reading: FaceReading) -> str | None:
        self.count += 1
        return "F"

    def progress(self) -> ScanProgress:
        done = self.count >= self.need
        p = _progress("F" if self.count else "", self.state if done else None, done)
        p.face_readings["F"] = self.count
        return p

    def result(self) -> dict:
        return {"state": self.state, "rotations": {f: 0 for f in FACES}}


class FakeDetector:
    def detect(self, frame):
        box = (450, 150, 850, 560)
        hull = np.array([[450, 150], [850, 150], [850, 560], [450, 560]], np.int32)
        return CubeDetection(box, hull, 0.9)


class FakeReader:
    def __init__(self):
        self.debug = ReaderDebug()

    def read(self, frame, cube, timestamp=0.0):
        return None if cube is None else _reading(timestamp)


def _app(**kw) -> tuple[CubeApp, FakeAccumulator, list[str]]:
    acc, lines = FakeAccumulator(), []
    app = CubeApp(
        FakeDetector(),
        acc,
        reader=FakeReader(),
        report=lines.append,
        signal=CompletionSignal(sound=False),
        **kw,
    )
    return app, acc, lines


# ---------- net ----------
def test_facelet_kinds():
    _, kind = facelet_kinds(_progress("F"))
    assert (kind[18:27] == 2).all() and (np.delete(kind, range(18, 27)) == 0).all()
    # with a state, unseen facelets whose face centre was seen are inferred
    bgr, kind = facelet_kinds(_progress("UF", state=STATE))
    for i in np.nonzero(kind == 1)[0]:
        assert STATE[i] in "UF" and tuple(bgr[i]) == FACE_BGR[STATE[i]]
    assert all(STATE[i] not in "UF" for i in np.nonzero(kind == 0)[0])


@pytest.mark.parametrize("shape", SIZES)
def test_net_shows_seen_inferred_and_unseen(shape):
    img = _blank(shape)
    lay = draw_net(img, _progress("UF", state=STATE))
    x1, y1, x2, y2 = lay.rect
    assert 0 <= x1 < x2 <= shape[1] and 0 <= y1 < y2 <= shape[0]
    _, kind = facelet_kinds(_progress("UF", state=STATE))
    for i, (cx1, cy1, cx2, cy2) in enumerate(lay.cells):
        mid = tuple(img[(cy1 + cy2) // 2, (cx1 + cx2) // 2])
        corner = tuple(img[cy1 + 1, cx1 + 1])
        if kind[i] == 2:  # seen: solid sticker colour
            assert mid == FACE_BGR[STATE[i]] and corner == FACE_BGR[STATE[i]]
        elif kind[i] == 1:  # inferred: colour inset on grey
            assert mid == FACE_BGR[STATE[i]] and corner == UNSEEN
        else:
            assert mid == UNSEEN


def test_net_layout_is_the_standard_unfolding():
    lay = net_layout(_blank())
    u, f, d = lay.faces["U"], lay.faces["F"], lay.faces["D"]
    assert u[0] == f[0] == d[0] and u[1] < f[1] < d[1]  # U above F above D
    row = [lay.faces[k] for k in "LFRB"]
    assert all(a[1] == row[0][1] for a in row) and [a[0] for a in row] == sorted(a[0] for a in row)


def test_low_confidence_outline_and_highlight():
    img = _blank()
    lay = draw_net(img, _progress("F", conf=0.2), highlight=True)
    cx1, cy1, _, _ = lay.cells[22]
    assert tuple(img[cy1, cx1]) == ORANGE
    x1, y1, _, _ = lay.rect
    assert tuple(img[y1, x1 + 10]) == GREEN


# ---------- live face, moves ----------
def test_draw_reading_marks_each_cell_colour():
    img = _blank()
    reading = _reading()
    draw_reading(img, reading)
    m = np.mean(reading.corners, 0).astype(int)  # the centre cell's dot
    assert tuple(img[m[1], m[0]]) == tuple(int(v) for v in reading.bgr[4])


def test_format_moves_wraps_oldest_first():
    moves = [TimedMove(m, i, i + 0.5) for i, m in enumerate(parse_sequence("R U R' U' F2 M'"))]
    assert format_moves(moves, 7) == ["R U R'", "U' F2", "M'"]
    assert format_moves(moves, 8) == ["R U R'", "U' F2 M'"]
    assert format_moves([], 8) == []


@pytest.mark.parametrize("shape", SIZES)
def test_draw_moves(shape):
    moves = [
        TimedMove(m, 0.25 * i, 0.25 * i + 0.2)
        for i, m in enumerate(parse_sequence("R U R' U' " * 6))
    ]
    for ms in ([], moves):
        img = _blank(shape)
        x1, y1, x2, y2 = draw_moves(img, ms, 4.2 if ms else None)
        assert 0 <= x1 < x2 <= shape[1] and 0 <= y1 < y2 <= shape[0]
        assert (img[y1:y2, x1:x2] != 40).any()


# ---------- completion ----------
def test_completion_signal_fires_once_and_flashes():
    sig = CompletionSignal(flash=1.0, sound=False)
    assert not sig.update(False, 9.0)
    assert sig.update(True, 10.0)
    assert not sig.update(True, 10.1)
    early, late = _blank(), _blank()
    sig.draw(early, 10.2)
    sig.draw(late, 12.0)
    assert early[5, 640, 1] > 120  # green border during the flash
    assert tuple(late[5, 640]) == (40, 40, 40)  # flash over
    assert (late[60:130, 400:880] != 40).any()  # banner stays
    sig.reset()
    assert not sig.active


def test_solution_report():
    lines = solution_report({"state": STATE, "rotations": {}})
    assert lines[0].endswith(STATE)
    assert lines[-1].startswith("Solution") or "pip install" in lines[-1]
    assert solution_report({"state": SOLVED})[-1].endswith("(already solved)")
    bad = solution_report({"state": "U" * 54})
    assert "rejected" in bad[-1] or "pip install" in bad[-1]


# ---------- app modes ----------
def test_scan_finishes_freezes_and_resets():
    app, acc, lines = _app()
    img = _blank()
    t = 0.0
    while app.mode is Mode.SCAN and t < 10:  # the tracker confirms the cube on frame 2
        out = app.process(img, t)
        assert out.shape == img.shape and out is not img
        t += 1
    assert app.mode is Mode.DONE and app.signal.active and acc.count == 3
    assert any(line.startswith("State") for line in lines)
    assert any(line.startswith("Solution") for line in lines)
    app.process(img, t)
    assert acc.count == 3  # frozen: no more readings once done
    assert app.progress is not None and app.progress.done

    assert app.key(ord(" ")) and app.mode is Mode.SOLVE
    assert app.turns is not None and app.turns.start_state == STATE
    app.process(img, t + 1)
    assert app.turns.moves == [] and app.turns.tps is None

    assert app.key(ord("r")) and app.mode is Mode.SCAN
    assert acc.count == 0 and not app.signal.active
    assert not app.key(ord("q"))


def test_auto_solve_after_delay():
    app, _, _ = _app(auto_solve=0.5)
    img = _blank()
    modes = [app.process(img, k / 10) is not None and app.mode for k in range(12)]
    first = modes.index(Mode.DONE)  # at t = first / 10
    assert modes[first + 4] is Mode.DONE and modes[first + 5] is Mode.SOLVE  # 0.5 s later


def test_no_cube_no_reading():
    app, acc, _ = _app()
    app.detector = type("D", (), {"detect": lambda self, f: None})()
    app.process(_blank(), 0.0)
    assert acc.count == 0 and app.mode is Mode.SCAN


class ReplayTurnModel:
    """Stands in for the turn model: replays a simulated estimate stream by timestamp."""

    def __init__(self, estimates):
        self.by_time = {round(e.timestamp, 6): e for e in estimates}

    def predict(self, frame, det, timestamp):
        return self.by_time[round(timestamp, 6)]


def test_solve_mode_decodes_moves_and_tps():
    turns, estimates = simulate_solve(12, seed=3, noise="clean")
    view = SolverView("behind")
    app, _, lines = _app(make_reader=partial(AngleReader, ReplayTurnModel(estimates)), view=view)
    img = _blank()
    app.start_solve(STATE)
    for est in estimates:
        app.process(img, est.timestamp)
    assert app.turns is not None and app.turns.tps is not None
    record = app.end_solve()
    assert app.mode is Mode.SCAN and app.solves == [record]
    assert [m.move for m in record.moves] == [view.move(t) for t in turns]
    assert record.start_state == STATE and record.view == "behind"
    assert record.stats().stm == 12
    assert any(line.startswith("TPS") for line in lines)
    assert solve_report(record)[0].startswith("Moves")


def test_solve_mode_without_model_reads_nothing():
    app, _, lines = _app()
    app.start_solve(None)
    app.process(_blank(), 0.0)
    assert app.turns is not None and app.turns.moves == []
    assert any("no turn model" in line for line in lines)
    assert app.end_solve().moves == []
