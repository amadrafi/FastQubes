import numpy as np

from mlcube.capture.video import ClipWriter, VideoFile, sidecar_path


def test_clip_round_trip(tmp_path):
    path = tmp_path / "near_00.mp4"
    writer = ClipWriter(path, fps=60, meta={"tag": "near"})
    stamps = [100.0 + i / 50 for i in range(12)]  # camera really ran at 50 fps
    for i, t in enumerate(stamps):
        writer.write(np.full((120, 160, 3), i * 20, np.uint8), t)
    writer.close()

    assert sidecar_path(path).exists()
    with VideoFile(path) as clip:
        frames = list(clip.frames())
        assert clip.meta["tag"] == "near"
        assert clip.meta["frames"] == 12
        assert abs(clip.fps - 50) < 0.5  # measured rate, not the nominal 60
    assert [f.index for f in frames] == list(range(12))
    assert frames[0].timestamp == 0.0
    assert abs(frames[-1].timestamp - 11 / 50) < 1e-6
    assert frames[0].image.shape == (120, 160, 3)
    # brightness ramps up frame by frame, so order survived encoding
    means = [f.image.mean() for f in frames]
    assert means == sorted(means)
