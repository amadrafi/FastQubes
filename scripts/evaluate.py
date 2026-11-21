"""Measure a cube detector on recorded clips.

    python scripts/evaluate.py data/raw/<session> --detector classical

Clips are assumed to show the cube in every frame, so "found" is the share of frames with
a detection. Results are grouped by clip tag (see scripts/record_session.py) and by how
large the detected cube is in the frame, which shows where a detector stops working.
A JSON report is written next to the clips so runs can be compared later.
"""

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

from mlcube.capture.video import VideoFile
from mlcube.detection.cube import CubeDetector

SIZE_BINS = [(0.0, 0.1), (0.1, 0.2), (0.2, 0.35), (0.35, 1.01)]  # box height / frame height


def build_detector(name: str, model: Path | None = None):
    if name == "classical":
        return CubeDetector()
    if name == "learned":
        from mlcube.detection.learned import DEFAULT_MODEL, LearnedCubeDetector

        return LearnedCubeDetector(model or DEFAULT_MODEL)
    raise SystemExit(f"Unknown detector {name!r}")


def evaluate_clip(path: Path, detector, stride: int) -> dict:
    found, sizes, ms, flips = [], [], [], 0
    with VideoFile(path) as clip:
        tag = clip.meta.get("tag", path.stem.rsplit("_", 1)[0])
        fps = clip.fps
        for frame in clip.frames():
            if frame.index % stride:
                continue
            t0 = time.perf_counter()
            det = detector.detect(frame.image)
            ms.append((time.perf_counter() - t0) * 1000)
            if found and found[-1] != (det is not None):
                flips += 1
            found.append(det is not None)
            if det is not None:
                sizes.append((det.box[3] - det.box[1]) / frame.image.shape[0])
    return {
        "clip": path.name,
        "tag": tag,
        "frames": len(found),
        "capture_fps": round(fps, 1),
        "found": float(np.mean(found)) if found else 0.0,
        "flicker": flips,  # found <-> lost transitions; a steady detector has ~0
        "median_size": float(np.median(sizes)) if sizes else 0.0,
        "sizes": sizes,
        "ms": float(np.median(ms)) if ms else 0.0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--detector", default="classical", choices=["classical", "learned"])
    parser.add_argument("--model", type=Path, help="Core ML package for the learned detector")
    parser.add_argument("--stride", type=int, default=2, help="evaluate every Nth frame")
    args = parser.parse_args()

    clips = sorted(args.folder.glob("*.mp4"))
    if not clips:
        raise SystemExit(f"No .mp4 clips in {args.folder}")
    detector = build_detector(args.detector, args.model)
    rows = []
    for clip in clips:
        try:
            rows.append(evaluate_clip(clip, detector, args.stride))
        except RuntimeError as err:  # e.g. a recording that was never finalised
            print(f"skipped {clip.name}: {err}")
    if not rows:
        raise SystemExit("No readable clips")

    print(f"\n{'clip':<24}{'frames':>7}{'cam fps':>9}{'found':>8}{'flicker':>9}"
          f"{'size':>7}{'ms':>7}")  # fmt: skip
    for r in rows:
        print(f"{r['clip']:<24}{r['frames']:>7}{r['capture_fps']:>9}{r['found']:>8.1%}"
              f"{r['flicker']:>9}{r['median_size']:>7.2f}{r['ms']:>7.1f}")  # fmt: skip

    by_tag = defaultdict(list)
    for r in rows:
        by_tag[r["tag"]].append(r)
    print("\nby tag")
    for tag, rs in sorted(by_tag.items()):
        n = sum(r["frames"] for r in rs)
        rate = sum(r["found"] * r["frames"] for r in rs) / max(1, n)
        print(f"  {tag:<20}{rate:>7.1%}  ({n} frames)")

    sizes = np.array([s for r in rows for s in r["sizes"]])
    print("\ndetections by cube size (box height / frame height)")
    for lo, hi in SIZE_BINS:
        share = float(((sizes >= lo) & (sizes < hi)).mean()) if len(sizes) else 0.0
        print(f"  {lo:.2f}-{min(hi, 1.0):.2f}  {share:>6.1%} of detections")

    total = sum(r["frames"] for r in rows)
    overall = sum(r["found"] * r["frames"] for r in rows) / max(1, total)
    print(f"\noverall found: {overall:.1%} of {total} frames  [{args.detector}]")

    for r in rows:
        del r["sizes"]
    out = args.folder / f"eval_{args.detector}.json"
    out.write_text(json.dumps({"detector": args.detector, "overall": overall, "clips": rows},
                              indent=2))  # fmt: skip
    print("report:", out)


if __name__ == "__main__":
    main()
