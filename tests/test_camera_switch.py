"""The camera that can be changed, unplugged and waited for, with cameras stood in."""

import threading
import time

import numpy as np
import pytest

from mlcube.capture.webcam import CameraSwitch, Frame, find_camera

IMAGE = np.zeros((4, 4, 3), np.uint8)


class Bench:
    """Cameras by name; ``plugged`` are there, ``frames`` is how many each open one sends."""

    def __init__(self, *names):
        self.plugged, self.frames, self.opened, self.closed = list(names), {}, [], []

    def names(self):
        return dict(enumerate(self.plugged))

    def __call__(self, want, width, height, fps):
        name = self.plugged[want] if isinstance(want, int) else want
        if name not in self.plugged:
            raise RuntimeError("matches no camera")
        return Camera(self, name)


class Camera:
    def __init__(self, bench, name):
        self.bench, self.name, self.camera = bench, name, bench.plugged.index(name)

    def open(self):
        if self.bench.frames.get(self.name) == "refused":
            raise RuntimeError("could not open")
        self.bench.opened.append(self.name)

    def close(self):
        self.bench.closed.append(self.name)

    def frames(self):
        n = self.bench.frames.get(self.name)
        if n == 0:
            raise RuntimeError("opened but delivered no frames")
        i = 0
        while n is None or i < n:
            yield Frame(IMAGE, time.monotonic(), 0)
            i += 1


def _switch(bench, want=0):
    return CameraSwitch(want, opener=bench, names=bench.names, retry=0.01)


def test_changing_the_camera_goes_on_with_the_other_one():
    bench = Bench("Desk", "Laptop")
    cam = _switch(bench)
    assert cam.open() and cam.name == "Desk" and cam.names() == ["Desk", "Laptop"]
    frames = cam.frames()
    assert [next(frames).index for _ in range(3)] == [0, 1, 2]
    cam.select("Laptop")
    assert next(frames).index == 3 and cam.name == "Laptop"  # one numbering, no gap
    assert bench.closed == ["Desk"]
    cam.stop()
    assert list(frames) == [] and bench.closed == ["Desk", "Laptop"]


def test_a_missing_camera_is_waited_for_and_says_so():
    bench = Bench("Laptop")
    cam = _switch(bench, "Desk")
    assert not cam.open() and cam.name is None and "Desk is not connected" in cam.error
    threading.Timer(0.05, bench.plugged.append, ("Desk",)).start()
    assert next(cam.frames()).index == 0 and cam.name == "Desk" and cam.error is None


def test_an_unplugged_camera_comes_back():
    bench = Bench("Desk")
    bench.frames["Desk"] = 2
    cam = _switch(bench)
    frames = cam.frames()
    assert [next(frames).index for _ in range(5)] == [0, 1, 2, 3, 4]
    assert bench.opened == ["Desk"] * 3


@pytest.mark.parametrize("fault, words", [("refused", "Privacy & Security"), (0, "no pictures")])
def test_a_camera_that_gives_nothing_says_why(fault, words):
    bench = Bench("Desk", "Laptop")
    bench.frames["Desk"] = fault
    cam = _switch(bench)
    seen = []
    thread = threading.Thread(target=lambda: seen.append(next(cam.frames())))
    thread.start()
    deadline = time.monotonic() + 2
    while not cam.error and time.monotonic() < deadline:
        time.sleep(0.005)
    assert words in cam.error
    cam.select("Laptop")  # what the message says to do
    thread.join(2)
    assert len(seen) == 1 and cam.name == "Laptop" and cam.error is None


def test_the_exact_name_wins_over_a_longer_one(monkeypatch):
    names = {0: "Link 2C Virtual Camera", 1: "Link 2C"}
    monkeypatch.setattr("mlcube.capture.webcam.camera_names", lambda: names)
    assert find_camera("Link 2C") == 1
