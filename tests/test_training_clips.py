"""The names drill clips go by in the training scripts, and how 30 fps ones are loaded."""

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from cache_turn_features import REPS, TEST, clip_name  # noqa: E402
from train_sequence_model import load  # noqa: E402


def test_the_30_fps_clips_are_not_taken_for_older_ones_of_the_same_name():
    old, new = (
        Path("data/raw/20261216/drill_oll_h_00.mp4"),
        Path("data/raw/30fps/drill_oll_h_00.mp4"),
    )
    assert clip_name(old) == "oll_h_00" and clip_name(new) == "30fps_oll_h_00"
    assert {clip_name(old), clip_name(new)} <= TEST
    assert REPS["oll_h_00"] == 3 and "30fps_oll_h_00" not in REPS  # the new one holds all six


def test_30_fps_clips_are_trained_on_a_60_hz_clock(tmp_path):
    x = np.arange(80, dtype=np.float32).reshape(2, 40, 1)
    about = {"y": np.ones((2, 3), int), "test": False, "kind": "drill"}
    np.savez(tmp_path / "drill_sune_00.npz", x=x, times=np.arange(40) / 60, **about)
    np.savez(tmp_path / "drill_30fps_sune_01~rev.npz", x=x, times=np.arange(40) / 30, **about)
    slow, fast = load(tmp_path)
    assert slow["family"] == fast["family"] == "sune"
    assert slow["base"] == "30fps_sune_01" and slow["name"] == "30fps_sune_01~rev"
    assert fast["x"].shape == (2, 40, 1) and slow["x"].shape == (2, 79, 1)
    assert np.allclose(np.diff(slow["times"]), 1 / 60)
    assert np.allclose(slow["x"][1, :, 0], np.arange(40, 79.5, 0.5))
