"""Train the cube box detector (YOLO-nano).

    python scripts/train_detector.py data/annotated/cube_det_v1/data.yaml --name cube_det_v1

Trains on the Apple GPU (MPS). A checkpoint is saved after every epoch, so training can be
stopped at any time (Ctrl+C) and continued later with the same command plus --resume
(it carries on to the epoch count the run was started with). scripts/export_coreml.py
turns the current best checkpoint into a Core ML model for a mid-way check.

Speed: --workers data-loading processes (default 2) prepare batches while the GPU trains.
Ultralytics forces 0 on MPS, which left the GPU waiting ~20% of the time; batch 16 runs as fast
as 32 in half the memory (scripts/benchmark_training.py, M2 Pro 16 GB). On --resume, --batch
and --workers may be changed; leave --batch out to keep the run's own.

When training finishes, the best weights are copied to models/<name>.pt, with the run's
settings, base weights and final metrics in models/<name>.json.
To fine-tune on real frames later, pass --weights models/<previous>.pt.

Progress is shown as tqdm bars: one for the whole run with the time left, one for the current
epoch or validation pass, and a summary line per epoch. --plain keeps Ultralytics' own output.
Per-epoch numbers are also in runs/<name>/results.csv.
"""

import argparse
import json
import shutil
import sys
import warnings
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.models.yolo.detect import DetectionTrainer

from mlcube.detection.train_progress import TrainProgress

RECORD = "run_record.json"  # in runs/<name>/, written when a run starts

AUGMENT = dict(
    # The cube has no upright orientation, so every geometric augmentation is valid.
    degrees=20, flipud=0.5, fliplr=0.5, scale=0.6,
    # Keep hue nearly fixed: cube colours are the signal. Vary brightness / saturation.
    hsv_h=0.01, hsv_s=0.5, hsv_v=0.4,
)  # fmt: skip


def trainer_with_workers(workers: int) -> type[DetectionTrainer]:
    """Ultralytics' detection trainer without its rule that sets workers=0 on CPU and MPS."""

    class Trainer(DetectionTrainer):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.args.workers = workers

    return Trainer


def resumed_record(run_dir: Path, keys) -> dict:
    """The settings and base weights a stopped run was started with.

    On resume Ultralytics replaces the base weights with the path of last.pt, in args.yaml and
    in every checkpoint saved after that, so the record written when the run started is the
    source. Runs from before that record fall back to the arguments in last.pt or best.pt,
    whichever was saved before the run's first resume.
    """
    path = run_dir / RECORD
    if path.exists():
        return json.loads(path.read_text())
    train_args = {}
    for name in ("last.pt", "best.pt"):
        ckpt = run_dir / "weights" / name
        if ckpt.exists():
            train_args = torch.load(ckpt, map_location="cpu", weights_only=False)["train_args"]
            if not train_args.get("resume"):
                break
    settings = {k: train_args[k] for k in keys if k in train_args}
    base = None if train_args.get("resume") else train_args.get("model")
    return {"settings": settings, "base_weights": base}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="dataset yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, help="images per batch (default 16)")
    parser.add_argument("--workers", type=int, default=2, help="data-loading processes")
    parser.add_argument("--device", default="mps")
    parser.add_argument("--resume", action="store_true", help="continue a stopped run")
    parser.add_argument("--plain", action="store_true", help="Ultralytics' output, no tqdm bars")
    args = parser.parse_args()

    run_dir = Path("runs") / args.name
    last = run_dir / "weights" / "last.pt"
    settings = dict(
        data=str(args.data), epochs=args.epochs, batch=args.batch or 16, imgsz=640,
        device=args.device, project=str(Path("runs").resolve()), name=args.name, exist_ok=True,
        workers=args.workers, patience=10, **AUGMENT,
    )  # fmt: skip
    if args.resume:
        if not last.exists():
            sys.exit(f"Nothing to resume: {last} not found")
        model = YOLO(str(last))
        record = resumed_record(run_dir, settings)
        changes = {"workers": args.workers, **({"batch": args.batch} if args.batch else {})}
        resume = {"from_epoch": model.ckpt.get("epoch", -1) + 2, **changes}
        record.setdefault("resumes", []).append(resume)
    else:
        model = YOLO(args.weights)
        record = {"settings": settings, "base_weights": args.weights}
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / RECORD).write_text(json.dumps(record, indent=2))

    # "<op>_mps does not have a deterministic implementation": raised every epoch on MPS because
    # Ultralytics trains with deterministic=True. Harmless, and it breaks up the progress bars.
    warnings.filterwarnings("ignore", message=r"\w+_mps does not have a deterministic")
    progress = None if args.plain else TrainProgress()
    if progress:
        progress.attach(model)
    trainer = trainer_with_workers(args.workers)
    try:
        if args.resume:
            results = model.train(trainer=trainer, resume=True, **changes)
        else:
            results = model.train(trainer=trainer, **settings)
    finally:
        if progress:
            progress.close()

    best = Path(results.save_dir) / "weights" / "best.pt"
    Path("models").mkdir(exist_ok=True)
    weights = Path("models") / f"{args.name}.pt"
    shutil.copy(best, weights)
    metrics = {k: float(v) for k, v in results.results_dict.items()}
    info = {**record, "metrics": metrics}
    (Path("models") / f"{args.name}.json").write_text(json.dumps(info, indent=2))
    print(f"weights: {weights}\nmetrics: {metrics}")
    print(f"next: .venv-export/bin/python scripts/export_coreml.py {weights}")


if __name__ == "__main__":
    main()
