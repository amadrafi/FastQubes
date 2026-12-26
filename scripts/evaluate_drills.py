"""Score move reading on drill clips through the live pipeline, frame by frame.

    python scripts/evaluate_drills.py --turn-model models/turn_v6.mlpackage \
        --sequence-model models/seq_v3.pt

Uses what the app uses (detector, tracker, ``SequenceReader`` or, without ``--sequence-model``,
``AngleReader``) and compares its moves with those the drill asked for. By default on the clips
that no model was trained on, filmed at 60 fps (name those of ``data/raw/30fps`` to score them).
Accuracy is 1 - edit distance / moves, also by kind of move (how
many of each were read right), and for the moves read again from the whole clip afterwards
(``reader.read_trace``, as a saved solve can be). ``--still``: moves invented while no layer
turns. ``--free``: clips without labels, such as real solves: moves a minute and pairs that undo
each other (R R'), which a solver almost never turns. ``--every 2`` reads the same clips as a
30 fps camera would show them, ``--shutter`` with the blur of its longer exposure.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from cache_turn_features import TEST, clip_name, drill_moves

from mlcube.capture.video import VideoFile
from mlcube.data.turn_sequences import load_drill
from mlcube.detection.cube import CubeTracker
from mlcube.detection.learned import LearnedCubeDetector
from mlcube.moves.metrics import align
from mlcube.moves.notation import Move, format_sequence
from mlcube.moves.reader import AngleReader, SequenceReader, read_trace
from mlcube.moves.sequence import SequenceModel
from mlcube.moves.turn_model import TurnModel
from mlcube.moves.view import SolverView

KINDS = ("face", "slice", "wide", "rotation")


def kind(move: Move) -> str:
    if move.is_rotation:
        return "rotation"
    return "wide" if move.is_wide else "slice" if move.is_slice else "face"


def undo_pairs(moves: list[Move]) -> dict:
    """Moves, and how many of them undo the move before."""
    pairs = sum(b == a.inverse() for a, b in zip(moves, moves[1:], strict=False))
    return {"moves": len(moves), "undo": pairs}


def read_clip(
    clip: Path, reader, detector, spent: list[float], every: int = 1, shutter: bool = False
) -> tuple[list, float]:
    """(moves, seconds) of a clip, frame by frame as the live app would see it. ``every``: only
    every nth frame, as a slower camera; ``shutter``: each the mean of the n up to it, as if
    that camera's shutter stayed open the whole time."""
    tracker, moves, t, since = CubeTracker(), [], 0.0, None
    with VideoFile(clip) as video:
        for frame in video.frames():
            image, t = frame.image, frame.timestamp
            if shutter:
                since = image.astype(np.float32) if since is None else since + image
            if (frame.index + 1) % every:
                continue
            if shutter:
                image, since = (since / every).round().astype(np.uint8), None
            cube = tracker.update(detector.detect(image))
            t0 = time.perf_counter()
            moves += reader.update(image, cube, t)
            spent.append(time.perf_counter() - t0)
    return moves + reader.flush(), t


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="*", help="default: the test clips")
    parser.add_argument("--turn-model", type=Path, required=True)
    parser.add_argument("--sequence-model", type=Path)
    parser.add_argument("--detector", type=Path, default=Path("models/cube_det_v4.mlpackage"))
    parser.add_argument(
        "--still",
        type=Path,
        nargs="*",
        default=[],
        help="clips in which the cube is rotated but no layer turns",
    )
    parser.add_argument("--free", type=Path, nargs="*", default=[], help="unlabelled clips")
    parser.add_argument(
        "--blank",
        type=float,
        default=SequenceReader.BLANK,
        help="weight of nothing against a move (1: the best symbol)",
    )
    parser.add_argument("--undo", type=float, default=SequenceReader.UNDO,
                        help="certainty a move undoing the last needs (0: any)")  # fmt: skip
    parser.add_argument("--every", type=int, default=1,
                        help="read every nth frame only (2: as a 30 fps camera)")  # fmt: skip
    parser.add_argument("--shutter", action="store_true",
                        help="with --every: blur each frame over those left out")  # fmt: skip
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    clips = args.clips or [c for c in sorted(Path("data/raw").glob("2*/drill_*.mp4"))
                           if clip_name(c) in TEST]  # fmt: skip
    SequenceReader.BLANK, SequenceReader.UNDO = args.blank, args.undo
    slower = {"every": args.every, "shutter": args.shutter}
    detector, model = LearnedCubeDetector(args.detector), TurnModel(args.turn_model)
    sequence = SequenceModel(args.sequence_model) if args.sequence_model else None

    def make_reader(view: SolverView):
        model.reset()
        return SequenceReader(model, sequence, view) if sequence else AngleReader(model, view)

    total = errors = again = 0
    rows, spent, still, free = {}, [], {}, {}
    kinds = {k: [0, 0] for k in KINDS}
    for clip in clips:
        drill, name = load_drill(clip), clip_name(clip)
        reader = make_reader(SolverView(drill.view))
        moves, _ = read_clip(clip, reader, detector, spent, **slower)
        truth = drill_moves(clip)
        a = align([m.move for m in moves], truth)
        total, errors = total + a.n_truth, errors + a.errors
        for i, j in a.ops:
            if j is not None:
                kinds[kind(truth[j])][0] += 1
                kinds[kind(truth[j])][1] += i is not None and moves[i].move == truth[j]
        rows[name] = {"moves": a.n_truth, "accuracy": a.accuracy}
        if hasattr(reader, "trace"):
            b = align([m.move for m in read_trace(reader.trace(), reader.view)], truth)
            again += b.errors
            rows[name]["read_again"] = b.accuracy
        tps = (len(moves) / (moves[-1].end - moves[0].start)) if len(moves) > 1 else 0
        print(f"{name:<15} {a.accuracy:4.0%} of {a.n_truth:2d} at {tps:4.1f} TPS | "
              f"{format_sequence([m.move for m in moves])[:90]}", flush=True)  # fmt: skip
    print(f"all: {1 - errors / total:.1%} of {total} moves (read again: {1 - again / total:.1%}); "
          f"reading takes {1000 * np.median(spent):.1f} ms a frame")  # fmt: skip
    print("by kind:", {k: f"{r}/{n}" for k, (n, r) in kinds.items()})
    for clip in args.still:
        moves, seconds = read_clip(clip, make_reader(SolverView("overhead")), detector, spent,
                                   **slower)  # fmt: skip
        false = [m.move for m in moves if not m.move.is_rotation]
        still[clip.stem] = 60 * len(false) / seconds
        print(f"{clip.stem}: {still[clip.stem]:.0f} invented turns a minute | "
              f"{format_sequence([m.move for m in moves])[:90]}")  # fmt: skip
    for clip in args.free:
        reader = make_reader(SolverView("overhead"))
        moves, seconds = read_clip(clip, reader, detector, spent, **slower)
        free[clip.stem] = {"seconds": seconds, "live": undo_pairs([m.move for m in moves])}
        if hasattr(reader, "trace"):
            again_moves = [m.move for m in read_trace(reader.trace(), reader.view)]
            free[clip.stem]["read_again"] = undo_pairs(again_moves)
        print(f"{clip.stem} ({seconds:.0f} s): {free[clip.stem]}")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        result = {"accuracy": 1 - errors / total, "read_again": 1 - again / total,
                  "kinds": kinds, "clips": rows, "still": still, "free": free}  # fmt: skip
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
