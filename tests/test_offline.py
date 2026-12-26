import os
import subprocess
import sys

import cv2
import numpy as np
import pytest

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.detection.cube import CubeDetection
from mlcube.moves.hold import Hold
from mlcube.moves.offline import (
    ORDER,
    SCANNED,
    TURNING,
    OfflineReader,
    VideoPass,
    clocked,
    reread,
)
from mlcube.moves.tokens import N_TOKENS, d4_tokens, token_of
from mlcube.moves.turn_model import d4_image
from mlcube.moves.view import SolverView
from mlcube.state.cube import FACES

from .helpers import scrambled
from .test_facing import _frame

VIEW = SolverView("overhead")


class Turns:
    """A turn model whose features say where the brightest pixel of the crop is."""

    size, margin, offsets, name = 24, 1.25, (0.0, 1 / 30, 2 / 30), "turns"

    def features(self, crops):
        crops = np.asarray(crops)
        out = np.zeros((len(crops), 300), np.float32)
        grey = crops[..., 0].reshape(len(crops), -1)
        out[:, 1], out[:, 2] = np.divmod(grey.argmax(1), crops.shape[2])
        out[:, TURNING] = -9.0  # no layer out of line
        return out


class Still:
    """A sequence model that hears nothing."""

    context, name = 7, "still"

    def probabilities(self, x):
        p = np.full((len(x), N_TOKENS), 0.01 / (N_TOKENS - 1))
        p[:, 0] = 0.99
        return p


class Cube:
    def __init__(self, box, missing=()):
        self.box, self.missing, self.calls = box, set(missing), 0

    def detect(self, image):
        self.calls += 1
        if self.calls - 1 in self.missing:
            return None
        hull = np.array([self.box[:2], self.box[2:]], np.int32)
        return CubeDetection(self.box, hull, 0.9)


def test_each_version_of_the_crop_is_mapped_back_to_the_plain_moves():
    """A sequence model that reads a flipped crop as the flipped move: every version must come
    back as the same move (quarter turns are not their own inverse, so the direction counts)."""
    base = np.zeros((24, 24, 9), np.uint8)
    base[3, 7] = 255  # off every symmetry axis: its place tells the crop transform
    move = token_of("R", VIEW)
    turns = Turns()
    where = {tuple(turns.features([d4_image(base, k)])[0, 1:3]): k for k in range(8)}
    assert len(where) == 8

    class Equivariant(Still):
        def probabilities(self, x):
            p = np.full((len(x), N_TOKENS), 1e-4)
            for i, row in enumerate(x):
                p[i, d4_tokens(where[tuple(row[1:3])])[move]] = 1.0
            return p / p.sum(1, keepdims=True)

    n = 5
    feats = np.stack([turns.features([d4_image(base, k) for k in ORDER])] * n)
    scan = VideoPass(np.arange(n) / 60, np.zeros(n, int), feats.astype(np.float16), ORDER,
                     np.zeros(n, np.float32))  # fmt: skip
    reader = OfflineReader(object(), turns, Equivariant())
    assert (reader.versions(scan).argmax(2) == move).all()
    for mode in ("mean", "log"):
        p = reader.probabilities(scan, mode)
        assert (p.argmax(1) == move).all() and np.allclose(p.sum(1), 1, atol=1e-5)


def _video(path, frames, fps=60.0):
    h, w = frames[0].shape[:2]
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
    for f in frames:
        writer.write(f)
    writer.release()


@pytest.fixture(scope="module")
def solve(tmp_path_factory):
    """A saved solve of 60 frames of a still cube, held D up and R in front, whose video starts
    0.5 s before the timer."""
    folder = tmp_path_factory.mktemp("solve")
    state = scrambled()
    image, cube = _frame(Hold("D", "R").orient(state))
    _video(folder / "solve_1.avi", [image] * 60)
    record = SolveRecord(start=100.5, end=101.5, start_state=state, view="overhead",
                         video="solve_1.avi", video_start=100.0)  # fmt: skip
    return folder, record, cube


def test_a_solve_is_read_again_on_its_own_clock(solve):
    folder, record, cube = solve
    reader = OfflineReader(Cube(cube.box), Turns(), Still())
    trace = reread(record, folder, tta=4, reader=reader)
    assert trace.source == "video" and trace.tta == 4 and trace.models == "turns + still"
    # The tracker confirms the cube on the second frame.
    assert trace.times[0] == pytest.approx(100.0 + 1 / 60)
    assert len(trace.times) == 59 and np.allclose(np.diff(trace.times), 1 / 60)
    assert trace.probs.shape == (59, N_TOKENS) and trace.features.shape == (59, 300)
    assert trace.motion.shape == (59,) and trace.motion.max() < 0.01  # nothing moves
    assert len(trace.sightings) > 40  # every still frame, not 12 a second


def test_reading_again_tells_its_progress(solve):
    folder, record, cube = solve
    told = []
    reread(record, folder, tta=1, reader=OfflineReader(Cube(cube.box), Turns(), Still()),
           progress=lambda f, text: told.append((f, text)))  # fmt: skip
    assert told == [
        (0.0, "frame 0 of 60"),
        (pytest.approx(SCANNED / 2), "frame 30 of 60"),
        (SCANNED, "finding the moves and colours"),
    ]


def test_the_frames_capture_times_are_used_when_saved(solve, tmp_path):
    """Frames dropped while recording: the saved capture times put the later ones in place."""
    folder, record, cube = solve
    (tmp_path / record.video).symlink_to(folder / record.video)
    times = 100.0 + np.arange(60) / 60
    times[30:] += 0.5  # 30 frames lost here
    np.save(tmp_path / "solve_1.frames.npy", times)
    trace = reread(record, tmp_path, tta=1, reader=OfflineReader(Cube(cube.box), Turns(), Still()))
    assert np.allclose(trace.times, times[1:])


def test_a_slow_cameras_video_is_read_on_a_60_hz_clock(solve, tmp_path):
    folder, record, cube = solve
    (tmp_path / record.video).symlink_to(folder / record.video)
    np.save(tmp_path / "solve_1.frames.npy", 100.0 + np.arange(60) / 30)
    trace = reread(record, tmp_path, tta=2, reader=OfflineReader(Cube(cube.box), Turns(), Still()))
    n = 2 * 59 - 1  # a mixed frame between every two of the 59
    assert len(trace.times) == len(trace.probs) == len(trace.features) == len(trace.motion) == n
    assert np.allclose(np.diff(trace.times), 1 / 60)
    seen = {round((s.time - 100.0) * 60) for s in trace.sightings}
    assert len(seen) > 40 and all(i % 2 == 0 for i in seen)  # colours of real frames only


def test_the_clock_keeps_stretches_apart_and_shares_out_the_motion():
    times = np.concatenate([np.arange(10) / 30, 0.33 + np.arange(10) / 30])  # no hole between
    segments = np.repeat([0, 1], 10)
    feats = np.arange(20, dtype=np.float16).reshape(20, 1, 1)
    looks = [f"look {i}" for i in range(20)]
    scan = VideoPass(times, segments, feats, (0,), np.full(20, 0.1, np.float32), looks)
    out = clocked(scan)
    assert [int((out.segments == s).sum()) for s in (0, 1)] == [19, 19]
    assert out.features[:19, 0, 0].tolist() == [i / 2 for i in range(19)]
    assert [x for x in out.looks if x] == looks and out.looks[1] is None
    assert out.motion[0] == pytest.approx(0.1) and out.motion[2] == pytest.approx(0.05)
    assert clocked(out) is out


def test_every_sticker_in_view_is_reported_as_held(solve, tmp_path):
    folder, record, cube = solve
    held = Hold("D", "R").orient(record.start_state)
    trace = reread(record, folder, tta=1, reader=OfflineReader(Cube(cube.box), Turns(), Still()))
    s = trace.sightings[-1]
    assert s.hold == Hold("D", "R")
    seen = np.flatnonzero(np.isfinite(s.facelets[:, 0]))
    # The top, and of the back below it the two rows nearest the top (the third is held).
    assert list(seen[:9]) == list(range(9))
    assert set(seen[9:]) == set(range(45, 51))
    assert "".join(FACES[k] for k in s.facelets[seen].argmax(1)) == "".join(held[i] for i in seen)
    trace.save(tmp_path / "solve_1.video.npz")
    back = SolveTrace.load(tmp_path / "solve_1.video.npz")
    assert back.source == "video" and back.tta == 1
    assert np.allclose(back.sightings[-1].facelets, s.facelets, equal_nan=True, atol=1e-2)


def test_a_frame_in_a_turn_gives_no_sighting(solve):
    folder, record, cube = solve

    class Turning(Turns):
        def features(self, crops):
            out = super().features(crops)
            out[:, TURNING] = 9.0
            return out

    trace = reread(record, folder, tta=1, reader=OfflineReader(Cube(cube.box), Turning(), Still()))
    assert len(trace.times) == 59 and trace.sightings == []


def test_a_cube_lost_for_long_starts_a_new_stretch(solve):
    folder, record, cube = solve
    reader = OfflineReader(Cube(cube.box, missing=range(10, 50)), Turns(), Still())
    scan = reader.scan(folder / record.video, t0=100.0, tta=1)
    # Lost from frame 10; the tracker keeps the box 6 frames, the reader 0.5 s more (30 frames);
    # found again at frame 50, confirmed at 51.
    assert list(np.unique(scan.segments)) == [0, 1]
    assert len(scan.times) == (46 - 1) + (60 - 51)
    assert scan.times[scan.segments == 1][0] == pytest.approx(100.0 + 51 / 60)


def test_a_solve_without_video_cannot_be_read_again():
    with pytest.raises(ValueError):
        reread(SolveRecord(), ".", reader=OfflineReader(object(), Turns(), Still()))


def test_only_the_stickers_a_move_carries_are_unsettled_around_it():
    n = 40
    probs = np.zeros((n, N_TOKENS))
    probs[:, 0] = 1.0
    r, y = token_of("R", VIEW), token_of("y", VIEW)
    probs[20, [0, r]] = 0.4, 0.6  # R written down at frame 20
    feats = np.zeros((n, 1, 300), np.float16)
    feats[:, 0, TURNING] = -9
    scan = VideoPass(np.arange(n) / 60, np.zeros(n, int), feats, (0,), np.zeros(n, np.float32))
    reader = OfflineReader(object(), Turns(), Still())
    out = reader.unsettled(scan, probs, VIEW)
    w = reader.STILL_NEAR
    assert not out[: 20 - w].any() and not out[21 + w :].any()
    near = out[20 - w : 21 + w]
    assert (near == near[0]).all() and near[0].sum() == 20  # 12 on the faces about R, 8 on R
    assert near[0][[2, 5, 8]].all() and not near[0][[0, 1, 3, 4, 6, 7]].any()  # U's R column
    probs[30, [0, y]] = 0.4, 0.6  # a whole-cube turn carries all but the centres on its axis
    assert reader.unsettled(scan, probs, VIEW)[30].sum() == 52
    feats[5, 0, TURNING] = 9  # a layer out of line, no move near: anything may be moving
    assert reader.unsettled(scan, probs, VIEW)[5].all()


def test_the_models_are_looked_for_where_the_app_has_them(tmp_path):
    """Installed, they are not beside the code: every video was "read again" in vain once."""
    code = (
        "from mlcube.moves import offline as o; print(o.DETECTOR, o.TURN_MODEL, o.SEQUENCE_MODEL)"
    )
    (tmp_path / "seq_v4.npz").write_bytes(b"")
    env = {**os.environ, "FASTQUBES_MODELS": str(tmp_path), "PYTHONPATH": os.pathsep.join(sys.path)}
    said = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True)
    names = ("cube_det_v3.mlpackage", "turn_v6.mlpackage", "seq_v4.npz")
    assert said.stdout.split() == [str(tmp_path / n) for n in names], said.stderr
