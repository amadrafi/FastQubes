"""An attempt's video: written on its own thread, H.264, given up without a trace."""

import sys
import threading

import cv2
import numpy as np
import pytest

from mlcube.web.recorder import (
    Recorder,
    frame_marks,
    frame_times_path,
    load_times,
    prune_videos,
)


def _frame(i: int) -> np.ndarray:
    img = np.zeros((240, 320, 3), np.uint8)
    cv2.putText(img, str(i), (100, 150), cv2.FONT_HERSHEY_SIMPLEX, 3, (255, 255, 255), 5)
    return img


@pytest.mark.skipif(sys.platform != "darwin", reason="needs the Mac's H.264 encoder")
def test_writes_a_playable_h264_file(tmp_path):
    rec = Recorder(tmp_path / "a.mp4", fps=30)
    for i in range(20):
        assert rec.write(_frame(i), 100.0 + i / 30)
    path = rec.close()
    assert path == tmp_path / "a.mp4" and path.stat().st_size > 0
    assert rec.start == 100.0 and rec.frames == 20 and rec.dropped == 0 and rec.error is None
    cap = cv2.VideoCapture(str(path))
    assert int(cap.get(cv2.CAP_PROP_FOURCC)).to_bytes(4, "little") in (b"avc1", b"h264", b"H264")
    n = 0
    while cap.read()[0]:
        n += 1
    assert n == 20
    assert not rec.write(_frame(0), 200.0)  # closed
    assert np.allclose(rec.times, 100.0 + np.arange(20) / 30)
    final = path.rename(tmp_path / "solve_1.mp4")
    assert rec.save_times(final) == tmp_path / "solve_1.frames.npy" == frame_times_path(final)
    assert np.array_equal(load_times(final), rec.times) and load_times(path) is None


def test_cancel_leaves_no_file(tmp_path):
    rec = Recorder(tmp_path / "b.mp4", fps=30)
    for i in range(5):
        rec.write(_frame(i), i / 30)
    rec.cancel()
    assert not (tmp_path / "b.mp4").exists()


def test_nothing_written_gives_no_file(tmp_path):
    rec = Recorder(tmp_path / "c.mp4", fps=30)
    assert rec.close() is None and not (tmp_path / "c.mp4").exists()


class SlowWriter:
    def __init__(self, gate):
        self.gate, self.written = gate, 0

    def write(self, image):
        self.gate.wait()
        self.written += 1

    def release(self):
        pass


def test_a_slow_encoder_drops_frames_instead_of_waiting(tmp_path):
    gate = threading.Event()
    writer = SlowWriter(gate)
    rec = Recorder(tmp_path / "d.mp4", 30, queue_size=3, opener=lambda *a: writer)
    results = [rec.write(_frame(0), i) for i in range(10)]  # returns at once
    assert results.count(False) == rec.dropped and rec.dropped >= 6
    gate.set()
    rec.close()
    assert writer.written == rec.frames == 10 - rec.dropped
    kept = [t for t, ok in zip(range(10), results, strict=True) if ok]
    assert rec.times.tolist() == kept  # the gaps are the frames dropped


def test_a_broken_encoder_is_reported_not_raised(tmp_path):
    def broken(*args):
        raise RuntimeError("no codec")

    rec = Recorder(tmp_path / "e.mp4", 30, opener=broken)
    rec.write(_frame(0), 0.0)
    rec.write(_frame(1), 0.1)
    assert rec.close() is None
    assert "no codec" in rec.error


def test_the_oldest_videos_go_when_there_are_more_than_the_limit(tmp_path):
    stems = [f"solve_20261220_12000{i}" for i in range(5)]
    for stem in stems:
        (tmp_path / f"{stem}.mp4").write_bytes(b"x" * 100)
        (tmp_path / f"{stem}.json").write_text("{}")
        np.save(tmp_path / f"{stem}.frames.npy", np.zeros(2))
    (tmp_path / "holiday.mp4").write_bytes(b"x" * 1000)  # not ours
    assert prune_videos(tmp_path, 250, keep={stems[0]}) == 2
    left = sorted(p.stem for p in tmp_path.glob("solve_*.mp4"))
    assert left == [stems[0], stems[3], stems[4]]  # the one waiting to be healed, the newest two
    assert not (tmp_path / f"{stems[1]}.frames.npy").exists()
    assert len(list(tmp_path.glob("*.json"))) == 5 and (tmp_path / "holiday.mp4").exists()
    assert prune_videos(tmp_path, 1) == 2  # the newest stays whatever the limit
    assert [p.stem for p in tmp_path.glob("solve_*.mp4")] == [stems[4]]


def test_a_few_marks_say_when_every_frame_was_taken():
    rng = np.random.default_rng(3)
    times = 50 + np.arange(400) / 30 + rng.uniform(-0.003, 0.003, 400)
    times[120:] += 0.5  # the encoder fell behind here: 15 frames lost
    marks = frame_marks(times, 57.0)
    at, seconds = np.array(marks).T
    assert at[0] == 0 and at[-1] == 399 and len(marks) < 12
    assert np.abs(np.interp(np.arange(400), at, seconds) - (times - 57)).max() <= 0.0101
    assert frame_marks(times[:0], 57.0) == []
