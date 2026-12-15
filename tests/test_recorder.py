import numpy as np

from mlcube.capture.recorder import CaptureThread, finish, next_clip_path
from mlcube.capture.video import ClipWriter, VideoFile
from mlcube.capture.webcam import Frame


class FakeCamera:
    def __init__(self, n: int):
        self.n = n

    def frames(self):
        for i in range(self.n):
            yield Frame(np.full((24, 32, 3), i * 10, np.uint8), 100.0 + i / 30, i)


def test_capture_thread_records_every_frame(tmp_path):
    capture = CaptureThread(FakeCamera(12))
    capture.start_clip(ClipWriter(tmp_path / "clip_00.mp4", 30, {"tag": "clip"}))
    capture.start()
    capture.join(timeout=5)
    assert capture.error is None and capture.latest.index == 11
    assert capture.fps == 12  # all within the last second
    summary = finish(capture.stop_clip())
    assert "12 frames" in summary
    assert finish(capture.stop_clip()) is None
    with VideoFile(tmp_path / "clip_00.mp4") as clip:
        assert len(list(clip.frames())) == 12


def test_next_clip_path_never_overwrites(tmp_path):
    assert next_clip_path(tmp_path, "near").name == "near_00.mp4"
    for name in ("near_00.mp4", "near_02.mp4", "near_far_07.mp4", "nearby_09.mp4"):
        (tmp_path / name).touch()
    assert next_clip_path(tmp_path, "near").name == "near_03.mp4"
