"""Run the learned cube detector and the turn model over recorded clips (no labels needed).

    python scripts/probe_turns.py data/raw/20261121/slow_turns_00.mp4 \
        --detector models/cube_det_v3.mlpackage --model models/turn_v1.mlpackage \
        --out runs/turn_v1/probe

Per clip, writes ``<clip>.json`` (per frame: time, box, turning probability, axis, layer,
angle, confidence), ``<clip>.png`` (the traces over time) and ``<clip>_crops.jpg`` (a sheet of
the model's input crops with what it read). The real clips have no turn labels; this is for
looking: a clean quarter turn shows as a turning plateau with one axis-layer and an angle
that runs to +-45 degrees, wraps, and comes back to 0.
"""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from mlcube.capture.video import VideoFile
from mlcube.detection.learned import LearnedCubeDetector
from mlcube.moves.turn_model import TurnModel

NAMES = [f"{'xyz'[k // 3]}{k % 3 - 1:+d}".replace("+0", "0") for k in range(9)]
COLOURS = ["#c0392b", "#e67e22", "#f1c40f", "#27ae60", "#16a085", "#2980b9", "#8e44ad",
           "#d35480", "#7f8c8d"]  # fmt: skip


def segments(mask: np.ndarray, min_len: int = 3) -> list[tuple[int, int]]:
    """[start, end) runs of True at least ``min_len`` long."""
    out, start = [], None
    for i, m in enumerate(list(mask) + [False]):
        if m and start is None:
            start = i
        elif not m and start is not None:
            if i - start >= min_len:
                out.append((start, i))
            start = None
    return out


def summarise(rows: list[dict]) -> dict:
    found = [r for r in rows if r["found"]]
    turning = np.array([r["turning"] > 0.5 for r in found])
    classes = [r["axis"] * 3 + r["layer"] + 1 for r in found]
    segs = segments(turning)
    seg_info = []
    for a, b in segs:
        cls = np.bincount([classes[i] for i in range(a, b)], minlength=9)
        angles = np.array([found[i]["angle"] for i in range(a, b)])
        net = np.degrees(np.unwrap(4 * angles) / 4)
        seg_info.append({
            "t0": round(found[a]["t"], 3), "t1": round(found[b - 1]["t"], 3), "frames": b - a,
            "class": NAMES[int(cls.argmax())], "class_share": round(float(cls.max()) / (b - a), 2),
            "net_deg": round(float(net[-1] - net[0]), 1),
        })  # fmt: skip
    return {
        "frames": len(rows),
        "found": round(len(found) / max(1, len(rows)), 3),
        "turning_share": round(float(turning.mean()) if len(found) else 0.0, 3),
        "segments": len(segs),
        "segments_one_class_80pct": int(sum(s["class_share"] >= 0.8 for s in seg_info)),
        "segments_net_60_120_deg": int(sum(60 <= abs(s["net_deg"]) <= 120 for s in seg_info)),
        "segment_list": seg_info,
    }


def plot(rows: list[dict], title: str, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    found = [r for r in rows if r["found"]]
    t = np.array([r["t"] for r in found])
    turning = np.array([r["turning"] for r in found])
    angle = np.degrees([r["angle"] for r in found])
    cls = np.array([r["axis"] * 3 + r["layer"] + 1 for r in found])
    fig, ax = plt.subplots(3, 1, figsize=(14, 7.5), sharex=True,
                           gridspec_kw={"height_ratios": [1, 1.6, 1.2]})  # fmt: skip
    ax[0].plot(t, turning, color="#1f6f5c", lw=1)
    ax[0].set_ylabel("P(turning)")
    ax[0].set_ylim(-0.05, 1.05)
    on = turning > 0.5
    for k in range(9):
        sel = cls == k
        ax[1].scatter(t[sel & on], angle[sel & on], s=6, color=COLOURS[k], label=NAMES[k])
        ax[1].scatter(t[sel & ~on], angle[sel & ~on], s=3, color="#bbbbbb")
        ax[2].scatter(t[sel & on], cls[sel & on], s=6, color=COLOURS[k])
    ax[1].set_ylabel("angle (deg)")
    ax[1].set_ylim(-47, 47)
    ax[1].axhline(0, color="#999999", lw=0.5)
    ax[1].legend(ncol=9, fontsize=8, loc="upper right", markerscale=2)
    ax[2].set_yticks(range(9), NAMES)
    ax[2].set_ylabel("axis, layer")
    ax[2].set_xlabel("seconds (grey: P(turning) <= 0.5)")
    ax[0].set_title(title)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def crop_sheet(crops: dict[int, np.ndarray], rows: list[dict], path: Path, n: int = 24) -> None:
    """Evenly spaced frames among those read as turning, then a few read as still."""
    turning = [i for i in crops if rows[i]["turning"] > 0.5]
    still = [i for i in crops if rows[i]["turning"] <= 0.5]
    pick = [turning[int(j)] for j in np.linspace(0, len(turning) - 1, min(18, len(turning)))]
    pick += [still[int(j)] for j in np.linspace(0, len(still) - 1, min(n - len(pick), len(still)))]
    tiles = []
    for i in sorted(set(pick)):
        r, img = rows[i], crops[i].copy()
        text = (
            f"{r['t']:.1f}s {NAMES[r['axis'] * 3 + r['layer'] + 1]} {math.degrees(r['angle']):+.0f}"
        )
        colour = (0, 0, 255) if r["turning"] > 0.5 else (200, 200, 200)
        cv2.putText(img, text, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (0, 0, 0), 3)
        cv2.putText(img, text, (3, 14), cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1)
        cv2.putText(img, f"p{r['turning']:.2f}", (3, img.shape[0] - 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, colour, 1)  # fmt: skip
        tiles.append(img)
    if not tiles:
        return
    while len(tiles) % 6:
        tiles.append(np.zeros_like(tiles[0]))
    sheet = np.vstack([np.hstack(tiles[i : i + 6]) for i in range(0, len(tiles), 6)])
    cv2.imwrite(str(path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="+")
    parser.add_argument("--detector", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=Path("runs/turn_v1/probe"))
    parser.add_argument("--keep-every", type=int, default=3, help="keep every Nth crop for sheets")
    parser.add_argument("--max-frames", type=int, help="stop each clip after this many frames")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    detector = LearnedCubeDetector(args.detector)
    model = TurnModel(args.model)
    summary = {}
    for clip in args.clips:
        rows, crops = [], {}
        with VideoFile(clip) as video:
            for frame in video.frames():
                if args.max_frames and frame.index >= args.max_frames:
                    break
                det = detector.detect(frame.image)
                row = {"t": round(frame.timestamp, 4), "found": det is not None}
                if det is not None:
                    est = model.predict(frame.image, det, frame.timestamp)
                    crop = model.crop(frame.image, det)[..., :3]  # the current frame
                    row.update(box=[int(v) for v in det.box], turning=round(est.turning, 4),
                               axis=est.axis, layer=est.layer, angle=round(est.angle, 4),
                               confidence=round(est.confidence, 4))  # fmt: skip
                    if frame.index % args.keep_every == 0:
                        crops[len(rows)] = crop
                rows.append(row)
        stats = summarise(rows)
        summary[clip.name] = {k: v for k, v in stats.items() if k != "segment_list"}
        out = args.out / clip.stem
        record = {"clip": str(clip), "model": str(args.model), "summary": stats, "frames": rows}
        out.with_suffix(".json").write_text(json.dumps(record))
        plot(rows, f"{clip.name}: {args.model.name}", out.with_suffix(".png"))
        crop_sheet(crops, rows, args.out / f"{clip.stem}_crops.jpg")
        print(clip.name, json.dumps(summary[clip.name]), flush=True)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
