"""Turn rendered samples (tools/synth/render.py) into a YOLO detection dataset.

    python tools/synth/to_yolo.py data/synth/v1 --out data/annotated/cube_det_v1

Images are symlinked, not copied. One class: cube. Samples without a cube get an empty
label file so they act as negatives. The last ``--val`` share of samples is held out.
"""

import argparse
import json
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val", type=float, default=0.05)
    args = parser.parse_args()

    labels = sorted(p for p in args.source.glob("*.json") if (p.with_suffix(".jpg")).exists())
    n_val = max(1, int(len(labels) * args.val))
    counts = {"train": 0, "val": 0}
    for i, path in enumerate(labels):
        split = "val" if i >= len(labels) - n_val else "train"
        label = json.loads(path.read_text())
        w, h = label["size"]
        img_dir, lbl_dir = args.out / "images" / split, args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)
        link = img_dir / label["image"]
        if not link.exists():
            link.symlink_to((args.source / label["image"]).resolve())
        line = ""
        if label["has_cube"]:
            x1, y1, x2, y2 = label["bbox"]
            line = f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} " \
                   f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"  # fmt: skip
        (lbl_dir / path.with_suffix(".txt").name).write_text(line)
        counts[split] += 1

    yaml = args.out / "data.yaml"
    yaml.write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: cube\n"
    )
    print(f"{counts['train']} train, {counts['val']} val -> {yaml}")


if __name__ == "__main__":
    main()
