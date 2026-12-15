"""Cache cube crops and camera-aligned turn labels from synthetic renders for the turn model.

    python scripts/build_turn_dataset.py data/synth/v1 data/synth/v2 data/synth/v3 \
        --out data/annotated/turn_v1 --holdout v2:0.85 v3:0.85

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

from mlcube.moves.turn_model import crop_square, square_around
from mlcube.moves.turns import to_camera_aligned


def label_row(path: Path, args) -> dict | None:
    lab = json.loads(path.read_text())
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
        "set": path.parent.name, "index": int(path.stem), "bbox": [x1, y1, x2, y2],
        "visible": round(float(vis), 3), "turn": turn is not None, "axis": axis,
        "layer": layer, "angle": angle, "fingers": lab.get("fingers", 0),
    }  # fmt: skip


def work(job) -> dict | None:
    path, args = job
    row = label_row(path, args)
    if row is None:
        return None
    image = cv2.imread(str(path.with_suffix(".jpg")))
    cx, cy, side = square_around(row["bbox"], args.context)
    crop = crop_square(image, cx, cy, side, args.cache)
    name = f"{row['set']}_{row['index']:06d}.jpg"
    cv2.imwrite(str(args.out / "crops" / name), crop, [cv2.IMWRITE_JPEG_QUALITY, 95])
    k = args.cache / side  # cache pixels per frame pixel
    x1, y1, x2, y2 = row["bbox"]
    half = args.cache / 2
    row["crop"] = name
    row["cache_box"] = [half - (cx - x1) * k, half - (cy - y1) * k,
                        half + (x2 - cx) * k, half + (y2 - cy) * k]  # fmt: skip
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sets", type=Path, nargs="+")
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
    for r in rows:
        cut = holdout.get(r["set"])
        r["split"] = (
            "holdout" if cut is not None and r["index"] >= cut * counts[r["set"]] else "train"
        )

    meta = {
        "sources": [str(s) for s in args.sets], "rendered": counts, "holdout": holdout,
        "cache": args.cache, "context": args.context, "min_box": args.min_box,
        "min_visible": args.min_visible,
    }  # fmt: skip
    (args.out / "labels.json").write_text(json.dumps({"meta": meta, "samples": rows}))
    for split in ("train", "holdout"):
        sel = [r for r in rows if r["split"] == split]
        turning = [r for r in sel if r["turn"] and abs(math.degrees(r["angle"])) > 5]
        mid = sum(r["layer"] == 0 for r in turning)
        print(f"{split}: {len(sel)} samples, {len(turning)} turning >5 deg ({mid} middle slice)")
    print(f"kept {len(rows)} of {len(jobs)} renders -> {args.out}")


if __name__ == "__main__":
    main()
