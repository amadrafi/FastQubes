"""Train the cube box detector (YOLO-nano) and export it to Core ML.

    python scripts/train_detector.py data/annotated/cube_det_v1/data.yaml --name cube_det_v1

Trains on the Apple GPU (MPS). The best weights are copied to models/<name>.pt and the
Core ML package to models/<name>.mlpackage, with the training settings next to them.
To fine-tune on real frames later, pass --weights models/<previous>.pt.
"""

import argparse
import json
import shutil
from pathlib import Path

from ultralytics import YOLO

IMGSZ = (384, 640)  # Core ML input (height, width): a 16:9 frame scaled to 640 wide


def export_coreml(weights: Path, name: str) -> Path:
    exported = YOLO(str(weights)).export(format="coreml", nms=True, imgsz=list(IMGSZ))
    target = Path("models") / f"{name}.mlpackage"
    if target.exists():
        shutil.rmtree(target)
    shutil.move(str(exported), target)
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="dataset yaml")
    parser.add_argument("--name", required=True)
    parser.add_argument("--weights", default="yolo11n.pt")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="mps")
    args = parser.parse_args()

    model = YOLO(args.weights)
    settings = dict(
        data=str(args.data), epochs=args.epochs, batch=args.batch, imgsz=640,
        device=args.device, project=str(Path("runs").resolve()), name=args.name, exist_ok=True,
        workers=4, patience=10,
        # The cube has no upright orientation, so every geometric augmentation is valid.
        degrees=20, flipud=0.5, fliplr=0.5, scale=0.6,
        # Keep hue nearly fixed: cube colours are the signal. Vary brightness / saturation.
        hsv_h=0.01, hsv_s=0.5, hsv_v=0.4,
    )  # fmt: skip
    results = model.train(**settings)

    best = Path(results.save_dir) / "weights" / "best.pt"
    Path("models").mkdir(exist_ok=True)
    weights = Path("models") / f"{args.name}.pt"
    shutil.copy(best, weights)
    package = export_coreml(weights, args.name)
    metrics = {k: float(v) for k, v in results.results_dict.items()}
    info = {"settings": settings, "base_weights": args.weights, "metrics": metrics}
    (Path("models") / f"{args.name}.json").write_text(json.dumps(info, indent=2))
    print(f"weights: {weights}\ncoreml:  {package}\nmetrics: {metrics}")


if __name__ == "__main__":
    main()
