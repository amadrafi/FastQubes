"""A clip played as the camera: real time, stamped when due, looping."""

import itertools

import numpy as np

from mlcube.capture.video import ClipWriter
from mlcube.web.clip import LoopedClip


class FakeTime:
    def __init__(self):
        self.t, self.slept = 100.0, 0.0

    def clock(self):
        return self.t

    def sleep(self, s):
        self.t += s
        self.slept += s


def test_plays_in_real_time_and_loops(tmp_path):
    path = tmp_path / "clip_00.mp4"
    writer = ClipWriter(path, fps=50)
    for i in range(5):
        writer.write(np.full((48, 64, 3), 40 * i, np.uint8), 7.0 + i / 50)
    writer.close()
    fake = FakeTime()
    clip = LoopedClip(path, clock=fake.clock, sleep=fake.sleep)
    assert abs(clip.fps - 50) < 0.5
    frames = list(itertools.islice(clip.frames(), 12))
    stamps = np.array([f.timestamp for f in frames])
    assert np.allclose(np.diff(stamps), 1 / 50, atol=1e-6)  # one clock, across the loop too
    assert stamps[0] == 100.0 and fake.t >= stamps[-1]
    assert [f.index for f in frames] == list(range(12))
    assert frames[5].image.mean() < frames[4].image.mean()  # back at the start
    once = list(LoopedClip(path, loop=False, clock=fake.clock, sleep=fake.sleep).frames())
    assert len(once) == 5
