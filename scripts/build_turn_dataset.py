"""Cache cube crops and camera-aligned turn labels for the turn model.

    python scripts/build_turn_dataset.py data/synth/v1 data/synth/v2 data/synth/v3 \
        --out data/annotated/turn_v1 --holdout v2:0.85 v3:0.85
    python scripts/build_turn_dataset.py data/synth/v1 data/synth/v2 data/synth/v3 \
        --sequences data/synth/turns_v1 --sequence-holdout 46 \
        --still near_01 hands_00 hands_02 --still-holdout near_02 hands_01 \
        --labelled slow_turns_03 --labelled-repeat 4 \
        --aligned data/annotated/seq_v1/aligned.json \
        --clips data/raw/20261121 --out data/annotated/turn_v2

Three sources. Single renders (the positional folders); every frame of animated solves
(``--sequences``); and real clips in which the cube is only rotated, never turned
(``--still``), whose frames are all "not turning". A fourth, ``--labelled``, is real clips with
hand-labelled turns (``<clip>.turns.json``): without real frames that do turn, the network
learns that a real camera means "not turning". Their angle is approximate: a smooth turn
between the labelled start and end (10-15 degrees off if the timing is 30 ms off). That is
enough to teach that a real turn passes through 45 degrees; trained without it, the angle fell
back through 0 halfway and the decoder summed most turns to nothing. Frames just outside a turn
are left out. For these three a sample is the frame plus
the earlier frames at ``--offsets`` seconds, cut with the same square and stored one below the
other in one JPEG.

Decoding a 1280x720 render costs far more than training on a 160 px crop, so each usable
sample is cut once, with extra context (``--context`` x the longer box side, ``--cache``
pixels) so that training can still jitter the crop's scale and position. Training cuts its
input from this cache with the same ``crop_square`` that inference uses on full frames.

Skipped: renders without a cube, boxes smaller than ``--min-box`` pixels, and cubes cut by the
frame edge (less than ``--min-visible`` of the box of the projected cube corners inside it).
Labels: ``mlcube.moves.turns.to_camera_aligned`` of the render's body-frame turn.
``--holdout set:f`` puts samples from index fraction f on of that set into the held-out split.
"""

import argparse
import json
import math
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np

from mlcube.capture.video import VideoFile
from mlcube.data.turn_sequences import find_sequences, load_sequence
from mlcube.moves.turn_model import crop_square, history, square_around
from mlcube.moves.turns import to_camera_aligned, wrap_angle


def label_row(lab: dict, set_name: str, index: int, args) -> dict | None:
    if not lab["has_cube"]:
        return None
    x1, y1, x2, y2 = lab["bbox"]
    if max(x2 - x1, y2 - y1) < args.min_box:
        return None
    corners = np.array(lab["corners"])
    fx1, fy1 = np.minimum(corners.min(0), [x1, y1])
    fx2, fy2 = np.maximum(corners.max(0), [x2, y2])
    w, h = lab["size"]
    vis = (min(fx2, w) - max(fx1, 0)) * (min(fy2, h) - max(fy1, 0)) / ((fx2 - fx1) * (fy2 - fy1))
    if vis < args.min_visible:
        return None
    turn = lab["turn"]
    if turn:
        axis, layer, angle = to_camera_aligned(
            np.array(lab["R"]), np.array(turn["axis"], float), turn["layer"], turn["angle"]
        )
    else:
        axis, layer, angle = -1, 0, 0.0
    return {
        "set": set_name, "index": index, "bbox": [x1, y1, x2, y2],
        "visible": round(float(vis), 3), "turn": turn is not None, "axis": axis,
        "layer": layer, "angle": angle, "fingers": lab.get("fingers", 0),
    }  # fmt: skip


def save_crops(images: list[np.ndarray], row: dict, args) -> dict:
    """Cut every image with the square around the row's box and store them in one file."""
    cx, cy, side = square_around(row["bbox"], args.context)
    crop = np.vstack([crop_square(im, cx, cy, side, args.cache) for im in images])
    row["frames"] = len(images)
    name = f"{row['set']}_{row['index']:06d}.jpg"
    cv2.imwrite(str(args.out / "crops" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    k = args.cache / side  # cache pixels per frame pixel
    x1, y1, x2, y2 = row["bbox"]
    half = args.cache / 2
    row["crop"] = name
    row["cache_box"] = [half - (cx - x1) * k, half - (cy - y1) * k,
                        half + (x2 - cx) * k, half + (y2 - cy) * k]  # fmt: skip
    return row


def work(job) -> dict | None:
    path, args = job
    row = label_row(json.loads(path.read_text()), path.parent.name, int(path.stem), args)
    return row and save_crops([cv2.imread(str(path.with_suffix(".jpg")))], row, args)


class Recent:
    """The last frames of a clip, to pick each sample's earlier frames from."""

    def __init__(self, offsets: list[float]):
        self.offsets, self.times, self.images = offsets, [], []

    def add(self, image: np.ndarray, t: float) -> list[np.ndarray]:
        self.times.append(t)
        self.images.append(image)
        while len(self.times) > 2 and self.times[1] < t - max(self.offsets):
            self.times.pop(0)
            self.images.pop(0)
        return [self.images[i] for i in history(self.times, t, self.offsets)]


def sequence_work(job) -> list[dict]:
    folder, args = job
    index = int(folder.name.split("_")[-1])
    split = "holdout" if index >= args.sequence_holdout else "train"
    rows, recent, tokens = [], Recent(args.offsets), sequence_tokens(folder)
    moving = [json.loads(line)["move"] for line in (folder / "frames.jsonl").open()]
    for frame, lab in load_sequence(folder).frames():
        images = recent.add(frame.image, frame.timestamp)
        row = label_row(lab, folder.name, frame.index, args)
        if row is not None:
            m = moving[frame.index]
            if m is not None and 0.25 <= m["progress"] <= 0.75:
                row["token"] = tokens[m["index"]]
            elif not any(moving[max(0, frame.index - 3) : frame.index + 4]):
                row["token"] = 0
            rows.append({**save_crops(images, row, args), "split": split, "source": "sequence"})
    return rows


def still_rows(clip: Path, split: str, args) -> list[dict]:
    """Every ``--still-every``-th frame with a detected cube, labelled as not turning."""
    from mlcube.detection.cube import CubeTracker
    from mlcube.detection.learned import LearnedCubeDetector

    detector, tracker = LearnedCubeDetector(args.detector), CubeTracker()
    rows, recent = [], Recent(args.offsets)
    with VideoFile(clip) as video:
        for frame in video.frames():
            images = recent.add(frame.image, frame.timestamp)
            cube = tracker.update(detector.detect(frame.image))
            if cube is None or frame.index % args.still_every:
                continue
            row = {"set": clip.stem, "index": frame.index, "bbox": [float(v) for v in cube.box],
                   "visible": 1.0, "turn": False, "axis": -1, "layer": 0, "angle": 0.0,
                   "split": split, "source": "still"}  # fmt: skip
            rows.append(save_crops(images, row, args))
    return rows


def labelled_rows(clip: Path, args) -> list[dict]:
    """Frames of a hand-labelled real clip that are clearly mid-turn or clearly between turns."""
    from mlcube.detection.cube import CubeTracker
    from mlcube.detection.learned import LearnedCubeDetector

    labels = json.loads(clip.with_suffix(".turns.json").read_text())
    turns, skip = labels["camera_turns"], labels.get("skip", [])
    detector, tracker = LearnedCubeDetector(args.detector), CubeTracker()
    rows, recent = [], Recent(args.offsets)
    with VideoFile(clip) as video:
        for frame in video.frames():
            t = frame.timestamp
            images = recent.add(frame.image, t)
            cube = tracker.update(detector.detect(frame.image))
            if cube is None or not labels["start"] <= t <= labels["end"]:
                continue
            if any(a <= t <= b for a, b in skip):
                continue
            inside = [u for u in turns if u["start"] <= t <= u["end"]]
            near = any(u["start"] - 0.05 <= t <= u["end"] + 0.05 for u in turns)
            if len(inside) > 1 or (near and not inside):
                continue
            row = {"set": clip.stem, "index": frame.index, "bbox": [float(v) for v in cube.box],
                   "visible": 1.0, "turn": False, "axis": -1, "layer": 0, "angle": 0.0,
                   "split": "train", "source": "labelled"}  # fmt: skip
            if inside:
                u = inside[0]
                x = (t - u["start"]) / (u["end"] - u["start"])
                angle = u["quarter_turns"] * math.pi / 2 * x * x * (3 - 2 * x)
                row.update(turn=True, axis=u["axis"], layer=u["layer"], angle=wrap_angle(angle))
            rows.append(save_crops(images, row, args))
    return rows * args.labelled_repeat


def aligned_rows(clip: Path, moves: list[dict], args) -> list[dict]:
    """Frames of a drill clip whose move is known from ``align_tokens.py``: the middle of each
    move, and frames well away from any. Only the ``token`` is labelled (elsewhere it
    would be a guess), so wide moves and rotations, which no layer angle describes, count too."""
    from mlcube.detection.cube import CubeTracker
    from mlcube.detection.learned import LearnedCubeDetector

    detector, tracker = LearnedCubeDetector(args.detector), CubeTracker()
    sure = [m for m in moves if m["score"] >= 0.2]
    rows, recent = [], Recent(args.offsets)
    with VideoFile(clip) as video:
        for frame in video.frames():
            images = recent.add(frame.image, frame.timestamp)
            cube = tracker.update(detector.detect(frame.image))
            if cube is None:
                continue
            near = min(moves, key=lambda m: abs(m["t"] - frame.timestamp))
            away = abs(near["t"] - frame.timestamp)
            if away <= 0.021 and near in sure:
                token = near["token"]
            elif away >= 0.12:
                token = 0
            else:
                continue
            row = {"set": clip.stem, "index": frame.index, "bbox": [float(v) for v in cube.box],
                   "visible": 1.0, "turn": False, "axis": -1, "layer": 0, "angle": 0.0,
                   "token": token, "token_only": token != 0,
                   "split": "train", "source": "drill"}  # fmt: skip
            rows.append(save_crops(images, row, args))
    return rows * args.aligned_repeat


def sequence_tokens(folder: Path) -> list[int]:
    from cache_turn_features import sequence_tokens as tokens

    return tokens(folder)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", type=Path, nargs="+")
    parser.add_argument("--sequences", type=Path, help="folder of animated solves")
    parser.add_argument("--sequence-holdout", type=int, default=10**9,
                        help="sequences from this index on are held out")  # fmt: skip
    parser.add_argument("--clips", type=Path, default=Path("data/raw/20261121"))
    parser.add_argument("--still", nargs="*", default=[], help="clips without any layer turn")
    parser.add_argument("--still-holdout", nargs="*", default=[])
    parser.add_argument("--labelled", nargs="*", default=[], help="hand-labelled real clips")
    parser.add_argument("--labelled-repeat", type=int, default=4)
    parser.add_argument("--aligned", type=Path, help="aligned.json from align_tokens.py")
    parser.add_argument("--aligned-repeat", type=int, default=4)
    parser.add_argument("--still-every", type=int, default=2)
    parser.add_argument("--detector", type=Path, default=Path("models/cube_det_v3.mlpackage"))
    parser.add_argument("--offsets", type=float, nargs="+", default=[0.0, 1 / 30, 2 / 30],
                        help="stacked frames, seconds before the current one")  # fmt: skip
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--holdout", nargs="*", default=["v2:0.85", "v3:0.85"])
    parser.add_argument("--cache", type=int, default=224, help="cached crop side, pixels")
    parser.add_argument("--context", type=float, default=1.7, help="cached side / box side")
    parser.add_argument("--min-box", type=float, default=40)
    parser.add_argument("--min-visible", type=float, default=0.75)
    parser.add_argument("--processes", type=int, default=6)
    args = parser.parse_args()

    (args.out / "crops").mkdir(parents=True, exist_ok=True)
    holdout = {s.split(":")[0]: float(s.split(":")[1]) for s in args.holdout}
    jobs, counts = [], {}
    for folder in args.sets:
        labels = sorted(folder.glob("*.json"))
        counts[folder.name] = len(labels)
        jobs += [(p, args) for p in labels]
    with Pool(args.processes) as pool:
        rows = [r for r in pool.imap(work, jobs, chunksize=32) if r is not None]
        folders = find_sequences(args.sequences) if args.sequences else []
        in_sequences = pool.map(sequence_work, [(f, args) for f in folders], chunksize=1)
    for r in rows:
        r["source"] = "render"
        cut = holdout.get(r["set"])
        r["split"] = (
            "holdout" if cut is not None and r["index"] >= cut * counts[r["set"]] else "train"
        )

    n_renders = len(rows)
    rows += [r for seq in in_sequences for r in seq]
    for names, split in ((args.still, "train"), (args.still_holdout, "holdout")):
        for name in names:
            rows += still_rows(args.clips / f"{name}.mp4", split, args)
    for name in args.labelled:
        rows += labelled_rows(args.clips / f"{name}.mp4", args)
    for clip, moves in json.loads(args.aligned.read_text()).items() if args.aligned else []:
        rows += aligned_rows(Path(clip), moves, args)

    meta = {
        "sources": [str(s) for s in args.sets], "rendered": counts, "holdout": holdout,
        "cache": args.cache, "context": args.context, "min_box": args.min_box,
        "min_visible": args.min_visible, "offsets": args.offsets,
        "sequences": str(args.sequences), "sequence_holdout": args.sequence_holdout,
        "still": args.still, "still_holdout": args.still_holdout,
        "labelled": args.labelled, "labelled_repeat": args.labelled_repeat,
        "aligned": str(args.aligned), "aligned_repeat": args.aligned_repeat,
    }  # fmt: skip
    (args.out / "labels.json").write_text(json.dumps({"meta": meta, "samples": rows}))
    for split in ("train", "holdout"):
        for source in ("render", "sequence", "still", "labelled", "drill"):
            sel = [r for r in rows if r["split"] == split and r["source"] == source]
            turning = [r for r in sel if r["turn"] and abs(math.degrees(r["angle"])) > 5]
            mid = sum(r["layer"] == 0 for r in turning)
            print(f"{split} {source}: {len(sel)} samples, {len(turning)} turning >5 deg "
                  f"({mid} middle slice)")  # fmt: skip
    print(f"kept {n_renders} of {len(jobs)} renders, {len(rows)} samples -> {args.out}")


if __name__ == "__main__":
    main()
