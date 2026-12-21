import time

import numpy as np
import pytest

from mlcube.capture import webcam
from mlcube.capture.webcam import Frame, camera_arg, find_camera
from mlcube.ui.live import LiveRunner


class FakeApp:
    """Stands in for ``CubeApp``: analysis takes ``cost`` seconds per frame."""

    def __init__(self, cost: float = 0.0):
        self.cost, self.seen, self.camera_note, self.keys = cost, [], None, []

    def update(self, image, timestamp):
        time.sleep(self.cost)
        self.seen.append(int(image[0, 0, 0]))

    def render(self):
        return np.zeros((4, 4, 3), np.uint8)

    def key(self, k):
        self.keys.append(k)
        return k != ord("q")


class FakeCamera:
    def __init__(self, n: int, fps: float, fail_at: int | None = None):
        self.n, self.fps, self.fail_at = n, fps, fail_at

    def frames(self):
        for i in range(self.n):
            if i == self.fail_at:
                raise RuntimeError("unplugged")
            time.sleep(1 / self.fps)
            yield Frame(np.full((4, 4, 3), i, np.uint8), i / self.fps, i)


def _run(runner, window_cost=0.0):
    runner.start()
    shown = 0
    while runner.running:
        if runner.view() is not None:
            shown += 1
            time.sleep(window_cost)
    runner.stop()
    return shown


def test_a_slow_window_does_not_cost_camera_frames():
    app = FakeApp(cost=0.001)
    runner = LiveRunner(app, FakeCamera(60, fps=200), target_fps=200)
    shown = _run(runner, window_cost=0.03)  # six camera frames per window refresh
    assert app.seen == list(range(60))  # every frame, in order
    assert runner.dropped == 0 and 0 < shown < 30


def test_analysis_that_is_too_slow_drops_the_oldest_and_says_so():
    app = FakeApp(cost=0.02)
    runner = LiveRunner(app, FakeCamera(40, fps=400), backlog=4)
    _run(runner)
    assert runner.dropped > 0 and len(app.seen) + runner.dropped == 40
    assert app.seen == sorted(app.seen) and app.seen[-1] == 39
    runner.analysed += 1  # as if one more frame had come
    runner.view()
    assert "dropped" in app.camera_note[0]


def test_camera_rate_comes_from_the_frame_timestamps():
    runner = LiveRunner(FakeApp(), FakeCamera(90, fps=1000))
    runner.source.fps = 1000
    _run(runner)
    assert runner.camera_fps == pytest.approx(1000, rel=0.02)


def test_camera_errors_reach_the_main_loop_and_keys_reach_the_app():
    runner = LiveRunner(FakeApp(), FakeCamera(10, fps=500, fail_at=3)).start()
    while runner.running:
        time.sleep(0.001)
    with pytest.raises(RuntimeError, match="unplugged"):
        runner.view()
    assert runner.key(ord("d")) and not runner.key(ord("q"))


def test_find_camera_by_index_or_name(monkeypatch):
    names = {0: "Insta360 Link 2C Pro", 1: "FaceTime HD Camera", 2: "Insta360 Virtual Camera"}
    monkeypatch.setattr(webcam, "camera_names", lambda: names)
    assert camera_arg("2") == 2 and camera_arg("link 2c") == "link 2c"
    assert find_camera(1) == 1 and find_camera("link 2c") == 0
    with pytest.raises(RuntimeError, match="several"):
        find_camera("insta360")
    with pytest.raises(RuntimeError, match="no camera"):
        find_camera("logitech")
