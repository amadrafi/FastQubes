"""Export detector weights to a Core ML package.

    .venv-export/bin/python scripts/export_coreml.py models/cube_det_v1.pt
    .venv-export/bin/python scripts/export_coreml.py runs/cube_det_v1/weights/best.pt \
        --name cube_det_v1_epoch6

Runs in its own environment because the Core ML converter only works with older
torch / numpy releases than the ones used for training:

    uv venv --python 3.12 .venv-export
    uv pip install --python .venv-export/bin/python \
        "torch==2.7.0" "torchvision==0.22.0" "numpy<2.3" "coremltools==9.0" ultralytics

Works on a checkpoint of a run that is still training, for a mid-way check.
"""

import argparse
import shutil
from pathlib import Path

from ultralytics import YOLO

IMGSZ = (384, 640)  # Core ML input (height, width): a 16:9 frame scaled to 640 wide


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("--name", help="output name in models/ (default: weights file name)")
    args = parser.parse_args()

    # Export from a copy so the converter's side files never land in a live run folder.
    name = args.name or args.weights.stem
    Path("models").mkdir(exist_ok=True)
    work = Path("models") / f"{name}.pt"
    if args.weights.resolve() != work.resolve():
        shutil.copy(args.weights, work)
    exported = Path(YOLO(str(work)).export(format="coreml", nms=True, imgsz=list(IMGSZ)))
    target = Path("models") / f"{name}.mlpackage"
    if exported.resolve() != target.resolve():
        if target.exists():
            shutil.rmtree(target)
        shutil.move(str(exported), target)
    print("coreml:", target)


if __name__ == "__main__":
    main()
