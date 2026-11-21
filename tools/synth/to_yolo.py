"""Turn rendered samples (tools/synth/render.py) into a YOLO detection dataset.

    python tools/synth/to_yolo.py data/synth/v1 data/synth/v2 \
        --negatives data/backgrounds/real --out data/annotated/cube_det_v2

Images are symlinked, not copied. One class: cube. Samples without a cube get an empty
label file so they act as negatives; ``--negatives`` adds a folder of real frames that
contain no cube the same way. The last ``--val`` share of each source is held out.
"""

import argparse
import json
from pathlib import Path


def add(out: Path, split: str, name: str, image: Path, line: str) -> None:
    img_dir, lbl_dir = out / "images" / split, out / "labels" / split
    img_dir.mkdir(parents=True, exist_ok=True)
    lbl_dir.mkdir(parents=True, exist_ok=True)
    link = img_dir / f"{name}{image.suffix}"
    if not link.exists():
        link.symlink_to(image.resolve())
    (lbl_dir / f"{name}.txt").write_text(line)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sources", type=Path, nargs="+")
    parser.add_argument("--negatives", type=Path, help="folder of real frames with no cube")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--val", type=float, default=0.05)
    args = parser.parse_args()

    counts = {"train": 0, "val": 0}
    for source in args.sources:
        labels = sorted(p for p in source.glob("*.json") if p.with_suffix(".jpg").exists())
        n_val = max(1, int(len(labels) * args.val))
        for i, path in enumerate(labels):
            split = "val" if i >= len(labels) - n_val else "train"
            label = json.loads(path.read_text())
            w, h = label["size"]
            line = ""
            if label["has_cube"]:
                x1, y1, x2, y2 = label["bbox"]
                line = f"0 {(x1 + x2) / 2 / w:.6f} {(y1 + y2) / 2 / h:.6f} " \
                       f"{(x2 - x1) / w:.6f} {(y2 - y1) / h:.6f}\n"  # fmt: skip
            add(args.out, split, f"{source.name}_{path.stem}", source / label["image"], line)
            counts[split] += 1

    if args.negatives:
        frames = sorted(args.negatives.glob("*.jpg"))
        n_val = max(1, int(len(frames) * args.val))
        for i, image in enumerate(frames):
            split = "val" if i >= len(frames) - n_val else "train"
            add(args.out, split, f"neg_{image.stem}", image, "")
            counts[split] += 1

    yaml = args.out / "data.yaml"
    yaml.write_text(
        f"path: {args.out.resolve()}\ntrain: images/train\nval: images/val\nnames:\n  0: cube\n"
    )
    print(f"{counts['train']} train, {counts['val']} val -> {yaml}")


if __name__ == "__main__":
    main()
