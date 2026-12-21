"""Score turn tracking end to end: detector -> turn model -> decoder -> moves.

    python scripts/evaluate_turns.py --model models/turn_v1.mlpackage \
        --sequences data/synth/turns_v1 --first 46 \
        --labelled data/raw/20261121/slow_turns_00.mp4 \
        --still data/raw/20261121/near_02.mp4 --out runs/turn_v1/end_to_end.json

``--sequences``: animated renders with ground truth (``tools/synth/render_turns.py``); reports
how many true turns were decoded right (edit distance, so accuracy counts missed, wrong and
invented turns). ``--first`` skips sequences used for training.
``--labelled``: real clips with hand-labelled turns in ``<clip>.turns.json`` (camera turns and
the time span they cover). R R and R2 count as the same there: the eye cannot tell them apart.
``--still``: real clips in which no layer is turned. Every decoded turn there is false, so the
rate per minute measures the gap between renders and the real camera without hand labels.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mlcube.capture.video import VideoFile
from mlcube.data.turn_sequences import find_sequences, load_sequence
from mlcube.detection.cube import CubeTracker
from mlcube.detection.learned import LearnedCubeDetector
from mlcube.moves.decoder import decode
from mlcube.moves.metrics import align
from mlcube.moves.turn_model import TurnModel
from mlcube.moves.turns import CameraTurn
from mlcube.moves.view import SolverView


def estimates(path: Path, detector, model_path: Path) -> list:
    """The turn model's reading of every frame of a clip that shows a cube."""
    model, tracker, out = TurnModel(model_path), CubeTracker(), []
    with VideoFile(path) as clip:
        for frame in clip.frames():
            cube = tracker.update(detector.detect(frame.image))
            if cube is not None:
                out.append(model.predict(frame.image, cube, frame.timestamp))
    return out


def joined(turns: list[CameraTurn], gap: float = 0.25) -> list[CameraTurn]:
    """Merge neighbouring turns of one layer in one direction into a double."""
    out: list[CameraTurn] = []
    for t in turns:
        p = out[-1] if out else None
        same = p and (p.axis, p.layer, p.quarter_turns) == (t.axis, t.layer, t.quarter_turns)
        if same and abs(t.quarter_turns) == 1 and t.start - p.end < gap:
            out[-1] = CameraTurn(t.axis, t.layer, 2 * t.quarter_turns, p.start, t.end)
        else:
            out.append(t)
    return out


def labelled_score(clip: Path, detector, model: Path) -> dict:
    labels = json.loads(clip.with_suffix(".turns.json").read_text())
    truth = joined([CameraTurn(**t) for t in labels["camera_turns"]])
    est = [e for e in estimates(clip, detector, model) if e.timestamp <= labels["end"]]
    found = joined(decode(est))
    a = align(found, truth)
    view = SolverView(labels["view"])
    row = {"clip": clip.name, "turns": len(truth), "decoded": len(found), "errors": a.errors,
           "accuracy": a.accuracy, "summary": a.summary(),
           "true_moves": " ".join(str(view.move(t)) for t in truth),
           "decoded_moves": " ".join(str(view.move(t)) for t in found)}  # fmt: skip
    print(f"{clip.name}: {row['summary']}\n  true    {row['true_moves']}\n"
          f"  decoded {row['decoded_moves']}")  # fmt: skip
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("models/cube_det_v3.mlpackage"))
    parser.add_argument("--sequences", type=Path)
    parser.add_argument("--first", type=int, default=0, help="first sequence index to use")
    parser.add_argument("--labelled", type=Path, nargs="*", default=[])
    parser.add_argument("--still", type=Path, nargs="*", default=[])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    detector = LearnedCubeDetector(args.detector)
    result: dict = {"model": str(args.model), "sequences": [], "labelled": [], "still": []}

    true = errors = 0
    for folder in find_sequences(args.sequences) if args.sequences else []:
        if int(folder.name.split("_")[-1]) < args.first:
            continue
        seq = load_sequence(folder)
        truth = seq.camera_turns()
        est = estimates(seq.video, detector, args.model)
        a = align(decode(est), truth)
        true, errors = true + len(truth), errors + a.errors
        result["sequences"].append(
            {"name": folder.name, "turns": len(truth), "errors": a.errors, "accuracy": a.accuracy}
        )
        print(f"{folder.name}: {a.summary()}", flush=True)
    if true:
        result["accuracy"] = 1 - errors / true
        print(f"all sequences: {true} turns, {errors} errors, accuracy {result['accuracy']:.1%}")

    result["labelled"] = [labelled_score(c, detector, args.model) for c in args.labelled]
    for path in args.still:
        est = estimates(path, detector, args.model)
        minutes = (est[-1].timestamp - est[0].timestamp) / 60
        turning = float(np.mean([e.turning > 0.5 for e in est]))
        n = len(decode(est))
        row = {"clip": path.name, "false_turns_per_min": n / minutes, "turning_frames": turning}
        result["still"].append(row)
        print(f"{path.name}: {n / minutes:.0f} false turns/min, {turning:.0%} frames turning")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
