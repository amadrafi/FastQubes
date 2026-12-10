"""Measure detector training speed on this machine, to pick the fastest settings.

    python scripts/benchmark_training.py data/annotated/cube_det_v3/data.yaml \\
        --weights models/cube_det_v2.pt --workers 0 2 4 6 --sizes full 640 --batch 32 --recheck

Every setting trains on the same random sample of the training set, in its own process, with
the augmentation of scripts/train_detector.py. For each it reports, over the batches after a
warm-up: images and batches per second, the share of time the GPU sat waiting for the next
batch, peak Apple GPU memory, swap growth, and the minutes one epoch of the full set would take.

    --workers  data-loading processes. Ultralytics forces 0 on MPS; the benchmark undoes that.
    --sizes    full: the images as stored (1280x720 renders, 1920x1080 real frames).
               640: copies shrunk to 640 px on the long side, all that training at imgsz 640 uses.
    --batch    images per batch. Ultralytics keeps the optimiser step near 64 images whatever
               the batch (it accumulates gradients), so this changes speed, not the recipe.
    --recheck  run the first setting again at the end, to show drift (heat, background load).
    --timeout  seconds before a setting is given up. A batch too big for memory does not fail,
               it swaps and crawls; this turns that into a 'timed out' row.

Results are printed as each setting finishes and saved to <out>/results.jsonl.
"""

import argparse
import itertools
import json
import logging
import random
import re
import subprocess
import sys
import time
import warnings
from pathlib import Path

import cv2
import yaml

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}
VAL_IMAGES = 32  # validation only runs after the timed batches; keep it short


# Sample


def dataset_dirs(data_yaml: Path) -> tuple[Path, Path]:
    spec = yaml.safe_load(data_yaml.read_text())
    root = Path(spec.get("path") or data_yaml.parent)
    return root / spec["train"], root / spec["val"]


def list_images(folder: Path) -> list[Path]:
    return sorted(p for p in folder.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES)


def label_for(image: Path) -> Path:
    """Ultralytics' rule: the label sits at the same path with images/ -> labels/ and .txt."""
    parts = list(image.parts)
    i = len(parts) - 1 - parts[::-1].index("images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")


def build_sample(data_yaml: Path, out: Path, size: str, n_train: int, seed: int) -> Path:
    """A dataset of n_train training images (same pick for every size); returns its yaml."""
    train_dir, val_dir = dataset_dirs(data_yaml)
    train = random.Random(seed).sample(list_images(train_dir), n_train)
    val = random.Random(seed).sample(list_images(val_dir), VAL_IMAGES)
    root = out / f"data_{size}"
    for split, images in (("train", train), ("val", val)):
        (root / "images" / split).mkdir(parents=True, exist_ok=True)
        (root / "labels" / split).mkdir(parents=True, exist_ok=True)
        for src in images:
            dst = root / "images" / split / src.name
            if not dst.exists():
                if size == "full":
                    dst.symlink_to(src.resolve())
                else:
                    shrink(src, dst, int(size))
            label, label_dst = label_for(src), root / "labels" / split / f"{src.stem}.txt"
            if label.exists() and not label_dst.exists():
                label_dst.symlink_to(label.resolve())
    spec = {"path": str(root.resolve()), "train": "images/train", "val": "images/val"}
    spec["names"] = {0: "cube"}
    path = root / "data.yaml"
    path.write_text(yaml.safe_dump(spec))
    return path


def shrink(src: Path, dst: Path, long_side: int) -> None:
    """Shrink to long_side px. Labels are normalised, so they stay valid unchanged."""
    image = cv2.imread(str(src))
    h, w = image.shape[:2]
    r = long_side / max(h, w)
    if r < 1:
        image = cv2.resize(image, (round(w * r), round(h * r)), interpolation=cv2.INTER_AREA)
    cv2.imwrite(str(dst), image, [cv2.IMWRITE_JPEG_QUALITY, 95])


# One setting, in a child process


def run_setting(cfg: dict) -> dict:
    import torch
    from train_detector import AUGMENT, trainer_with_workers  # scripts/ is on sys.path
    from ultralytics import YOLO

    logging.getLogger("ultralytics").setLevel(logging.WARNING)
    warnings.filterwarnings("ignore", message=r"\w+_mps does not have a deterministic")
    workers = cfg["workers"]
    starts, ends, memory = [], [], []

    def on_batch_start(trainer):
        starts.append(time.perf_counter())

    def on_batch_end(trainer):
        ends.append(time.perf_counter())
        memory.append(torch.mps.driver_allocated_memory())

    model = YOLO(cfg["weights"])
    model.add_callback("on_train_batch_start", on_batch_start)
    model.add_callback("on_train_batch_end", on_batch_end)
    model.train(
        trainer=trainer_with_workers(workers), data=cfg["data"], epochs=1, batch=cfg["batch"],
        imgsz=640, device="mps", workers=workers, project=cfg["project"], name=cfg["name"],
        exist_ok=True, val=False, plots=False, save=False, patience=10, **AUGMENT,
    )  # fmt: skip

    w = cfg["warmup"]
    if len(ends) <= w + 1:
        raise RuntimeError(f"only {len(ends)} batches ran; need more than the {w} warm-up batches")
    span = ends[-1] - ends[w - 1]
    timed = len(ends) - w
    waiting = sum(starts[i] - ends[i - 1] for i in range(w, len(ends)))
    return {
        "batches_timed": timed,
        "batch_per_s": timed / span,
        "img_per_s": timed * cfg["batch"] / span,
        "data_wait": waiting / span,
        "peak_gpu_gb": max(memory) / 1e9,
    }


def swap_used_mb() -> float:
    out = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    match = re.search(r"used = ([\d.]+)M", out)
    return float(match.group(1)) if match else float("nan")


def run_child(cfg: dict, timeout: float) -> dict:
    swap_before = swap_used_mb()
    try:
        proc = subprocess.run(
            [sys.executable, __file__, "--child", json.dumps(cfg)],
            capture_output=True, text=True, timeout=timeout,
        )  # fmt: skip
    except subprocess.TimeoutExpired:
        # Typically a batch too big for memory: the machine swaps instead of training.
        swap = swap_used_mb() - swap_before
        return {**cfg, "error": f"timed out after {timeout:.0f}s, swap +{swap:.0f}M"}
    lines = [ln for ln in proc.stdout.splitlines() if ln.startswith("RESULT ")]
    if proc.returncode or not lines:
        sys.stderr.write(proc.stdout[-3000:] + proc.stderr[-3000:])
        return {**cfg, "error": f"exit {proc.returncode}"}
    result = json.loads(lines[-1].removeprefix("RESULT "))
    return {**cfg, **result, "swap_growth_mb": swap_used_mb() - swap_before}


# Report


HEADER = (
    f"{'size':>5} {'batch':>5} {'workers':>7} {'img/s':>7} {'batch/s':>7} "
    f"{'GPU waits':>9} {'GPU mem':>8} {'swap +':>7} {'min/epoch':>9}"
)


def row(r: dict, train_size: int) -> str:
    head = f"{r['size']:>5} {r['batch']:>5} {r['workers']:>7}"
    if "error" in r:
        return f"{head}   failed: {r['error']}"
    return (
        f"{head} {r['img_per_s']:7.1f} {r['batch_per_s']:7.2f} {r['data_wait']:9.0%} "
        f"{r['peak_gpu_gb']:7.1f}G {r['swap_growth_mb']:6.0f}M "
        f"{train_size / r['img_per_s'] / 60:9.1f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("data", type=Path, nargs="?", help="dataset yaml")
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--workers", type=int, nargs="+", default=[0, 2, 4, 6])
    parser.add_argument("--sizes", nargs="+", default=["full", "640"])
    parser.add_argument("--batch", type=int, nargs="+", default=[32])
    parser.add_argument("--images", type=int, default=1920, help="training images per setting")
    parser.add_argument("--warmup", type=int, default=8, help="batches left out of the timing")
    parser.add_argument("--recheck", action="store_true")
    parser.add_argument("--timeout", type=float, default=600, help="seconds per setting")
    parser.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--child", help=argparse.SUPPRESS)
    args = parser.parse_args()

    if args.child:
        print("RESULT " + json.dumps(run_setting(json.loads(args.child))), flush=True)
        return
    if args.data is None:
        parser.error("the dataset yaml is required")
    if args.warmup < 1:
        parser.error("--warmup must be at least 1")
    for size in args.sizes:
        if size != "full" and not size.isdigit():
            parser.error(f"--sizes takes 'full' or a pixel count, not {size!r}")

    args.out.mkdir(parents=True, exist_ok=True)
    train_size = len(list_images(dataset_dirs(args.data)[0]))
    samples = {}
    for size in args.sizes:
        print(f"preparing {args.images} images, size {size} ...", flush=True)
        samples[size] = build_sample(args.data, args.out, size, args.images, args.seed)

    settings = list(itertools.product(args.sizes, args.batch, args.workers))
    if args.recheck and len(settings) > 1:
        settings.append(settings[0])
    print(f"\n{len(settings)} settings; one epoch of the full set is {train_size} images\n")
    print(HEADER, flush=True)
    results = []
    for k, (size, batch, workers) in enumerate(settings):
        cfg = {
            "size": size, "batch": batch, "workers": workers, "warmup": args.warmup,
            "data": str(samples[size]), "weights": str(Path(args.weights).resolve()),
            "project": str((args.out / "runs").resolve()), "name": f"s{size}_b{batch}_w{workers}",
        }  # fmt: skip
        result = run_child(cfg, args.timeout)
        result["recheck"] = k == len(settings) - 1 and args.recheck and len(settings) > 2
        results.append(result)
        with open(args.out / "results.jsonl", "a") as f:
            f.write(json.dumps(result) + "\n")
        print(row(result, train_size) + ("   (recheck)" if result["recheck"] else ""), flush=True)

    done = [r for r in results if "error" not in r and not r["recheck"]]
    if done:
        best = max(done, key=lambda r: r["img_per_s"])
        base = done[0]
        print(f"\nfastest: size {best['size']}, batch {best['batch']}, workers {best['workers']}")
        print(f"  {best['img_per_s'] / base['img_per_s']:.2f}x the first setting")


if __name__ == "__main__":
    main()
