"""Time the known moves of drill clips, as training labels for the turn model.

    python scripts/align_drills.py data/raw/20261216/drill_sexy_00.mp4 \
        --model models/turn_v4.mlpackage

A drill clip records which moves were made (``scripts/record_drills.py``); this finds when, by
matching them to the turn model's readings (``mlcube.moves.forced``), and writes
``<clip>.turns.json`` next to the clip, the format ``build_turn_dataset.py --labelled`` reads.
Turns the model saw poorly are marked ``skip`` so that no wrong label is trained on.

The camera view is chosen per clip: tilting the cube far enough (as one does for B turns) puts
another face towards the camera, which is a different view. Hand labels are never overwritten.
Run it again with a better model to label the clips the first one could not.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mlcube.capture.video import VideoFile
from mlcube.data.turn_sequences import load_drill
from mlcube.detection.cube import CubeTracker
from mlcube.detection.learned import LearnedCubeDetector
from mlcube.moves.forced import Alignment, align_moves
from mlcube.moves.turn_model import TurnModel
from mlcube.moves.view import SolverView

TILTED = {"overhead": "facing"}  # what each view becomes when the cube is tilted to the camera


def readings(clip: Path, detector, model: TurnModel) -> tuple[np.ndarray, np.ndarray]:
    """(times, raw turn-model outputs) of every frame with a cube."""
    model.reset()
    tracker, times, outputs = CubeTracker(), [], []
    with VideoFile(clip) as video:
        for frame in video.frames():
            cube = tracker.update(detector.detect(frame.image))
            if cube is not None:
                model.remember(frame.image, frame.timestamp)
                outputs.append(model.raw(model.crop(frame.image, cube))[0])
                times.append(frame.timestamp)
    return np.array(times), np.array(outputs)


def best_view(times, outputs, moves, view: str) -> tuple[str, Alignment]:
    tries = {}
    for name in (view, TILTED.get(view, view)):
        camera = [SolverView(name).to_camera(m) for m in moves]
        tries[name] = align_moves(times, outputs, camera)
    name = min(tries, key=lambda k: tries[k].cost)
    return name, tries[name]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--detector", type=Path, default=Path("models/cube_det_v3.mlpackage"))
    parser.add_argument("--poor", type=float, default=3.0, help="cost per frame to distrust")
    args = parser.parse_args()
    detector, model = LearnedCubeDetector(args.detector), TurnModel(args.model)
    for clip in args.clips:
        out = clip.with_suffix(".turns.json")
        if out.exists() and not json.loads(out.read_text()).get("aligned_with"):
            print(f"{clip.name}: has hand labels, left alone")
            continue
        drill = load_drill(clip)
        times, outputs = readings(clip, detector, model)
        view, a = best_view(times, outputs, drill.expected, drill.view)
        poor = [t for t, c in zip(a.turns, a.turn_cost, strict=True) if c > args.poor]
        labels = {
            "clip": clip.name, "start": float(times[0]), "end": float(times[-1]), "view": view,
            "aligned_with": str(args.model), "cost": round(a.cost, 3),
            "skip": [[t.start - 0.05, t.end + 0.05] for t in poor],
            "camera_turns": [vars(t) for t in a.turns],
        }  # fmt: skip
        out.write_text(json.dumps(labels, indent=1))
        ms = 1000 * np.median([t.end - t.start for t in a.turns])
        print(f"{clip.name}: {view}, cost {a.cost:.2f}, {len(a.turns)} turns of {ms:.0f} ms, "
              f"{len(poor)} poor")  # fmt: skip


if __name__ == "__main__":
    main()
