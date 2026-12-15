import numpy as np
import pytest

from mlcube.capture.video import ClipWriter
from mlcube.data.algorithms import ALGORITHMS, DRILLS
from mlcube.data.synth_turns import make_script, make_shot
from mlcube.data.turn_sequences import (
    DrillMenu,
    SequenceWriter,
    drill_clip_path,
    drill_meta,
    find_sequences,
    load_drill,
    load_sequence,
)
from mlcube.moves.notation import parse_sequence
from mlcube.state.cube import SOLVED, apply_sequence


def test_sequence_round_trip(tmp_path):
    rng = np.random.default_rng(0)
    script = make_script(rng, moves="R U2 y M'", tps=6, pad=0.1)
    shot = make_shot(rng, script, 64, 48, 30)
    folder = tmp_path / "turns" / "seq_000000"
    writer = SequenceWriter(folder, "seq_000000", 30, {"width": 64, "height": 48})
    for i in range(len(shot.times)):
        writer.add(np.full((48, 64, 3), i * 9 % 256, np.uint8), shot.label(i))
    writer.close(shot.summary("seq_000000"))

    assert find_sequences(tmp_path) == [folder]
    seq = load_sequence(folder)
    assert [str(m.move) for m in seq.moves()] == ["R", "U2", "y", "M'"]
    assert [str(m.move) for m in seq.moves(rotations=False)] == ["R", "U2", "M'"]
    assert [str(m.move) for m in seq.rotations()] == ["y"]
    assert [(m.start, m.end) for m in seq.moves()] == [(m.start, m.end) for m in script.moves]
    assert seq.camera_turns() == [c for _, c in shot.camera_turns()]
    assert seq.start_state == script.start_state
    assert seq.end_state == apply_sequence(seq.start_state, "R U2 y M'")

    frames = list(seq.frames())
    assert len(frames) == len(shot.times) == len(seq.labels)
    for frame, label in frames:
        assert frame.index == label["frame"]
        assert frame.timestamp == label["timestamp"]
    means = [frame.image.mean() for frame, _ in frames]
    assert means == sorted(means)  # frames kept their order through encoding
    with seq.open() as clip:  # an ordinary recorded clip to every other pipeline
        assert clip.meta["synthetic"] and clip.meta["frames"] == len(frames)
        assert abs(clip.fps - 30) < 0.01


def test_sequence_name_cannot_clash_with_ground_truth(tmp_path):
    with pytest.raises(ValueError):
        SequenceWriter(tmp_path, "sequence", 30)


def test_drill_round_trip(tmp_path):
    path = drill_clip_path(tmp_path, "sune")
    assert path.name == "drill_sune_00.mp4"
    meta = drill_meta("sune", DRILLS["sune"], 6, "facing", width=64, height=48)
    writer = ClipWriter(path, 30, meta)
    for i in range(3):
        writer.write(np.zeros((48, 64, 3), np.uint8), i / 30)
    writer.close()

    clip = load_drill(path)
    assert (clip.name, clip.reps, clip.view) == ("sune", 6, "facing")
    assert clip.expected == parse_sequence(ALGORITHMS["sune"]) * 6
    assert apply_sequence(SOLVED, clip.expected) == SOLVED
    assert drill_clip_path(tmp_path, "sune").name == "drill_sune_01.mp4"
    assert drill_clip_path(tmp_path, "R").name == "drill_R_00.mp4"


def test_drill_meta_refuses_bad_notation():
    with pytest.raises(ValueError):
        drill_meta("bad", "R Q", 1, "facing")


def test_load_drill_rejects_other_clips(tmp_path):
    path = tmp_path / "near_00.mp4"
    writer = ClipWriter(path, 30, {"tag": "near"})
    writer.write(np.zeros((48, 64, 3), np.uint8), 0.0)
    writer.close()
    with pytest.raises(ValueError):
        load_drill(path)


def test_drill_menu_keys():
    menu = DrillMenu("sune", 6, "facing")
    assert menu.alg == ALGORITHMS["sune"]
    menu.key(ord("n"))
    assert menu.name != "sune"
    menu.key(ord("p"))
    assert menu.name == "sune"
    menu.key(ord("p"))
    menu.key(ord("n"))
    for _ in range(10):
        menu.key(ord("-"))
    assert menu.reps == 1
    menu.key(ord("+"))
    assert menu.reps == 2
    menu.key(ord("v"))
    assert menu.view == "behind"
    assert not menu.key(ord("x"))
    meta = menu.meta(width=1920)
    assert meta["drill"] == ALGORITHMS["sune"] and meta["reps"] == 2 and meta["view"] == "behind"
    assert meta["tag"] == "drill_sune" and meta["width"] == 1920
    first = DrillMenu(list(DRILLS)[0], 1, "facing")
    first.key(ord("p"))
    assert first.name == list(DRILLS)[-1]  # wraps around
