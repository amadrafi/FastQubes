"""The zip of models that Homebrew installs with the app (``packaging/homebrew/fastqubes.rb``).

    python scripts/package_models.py --version 1      # -> dist/fastqubes-models-1.zip

Only what the app reads goes in: the detector and turn packages, and the sequence model's weights
and network shape, without its training record. The same models give the same bytes, so the same
SHA-256, which goes into the formula. Changed models get a new version.
"""

import argparse
import hashlib
import io
import json
import zipfile
from pathlib import Path

import torch

from mlcube.web.paths import MODELS, REPO

DETECTOR, TURN, SEQUENCE = "cube_det_v3", "turn_v6", "seq_v4"
EPOCH = (2026, 1, 1, 0, 0, 0)  # every file's date in the zip


def files() -> dict[str, bytes]:
    out = {}
    for name in (DETECTOR, TURN):
        package = MODELS / f"{name}.mlpackage"
        for f in sorted(p for p in package.rglob("*") if p.is_file() and p.name != ".DS_Store"):
            out[str(f.relative_to(MODELS))] = f.read_bytes()
    full = torch.load(MODELS / f"{SEQUENCE}.pt", map_location="cpu", weights_only=True)
    kept = {k: full[k] for k in ("config", "state_dict", "state_dicts") if k in full}
    buffer = io.BytesIO()
    torch.save(kept, buffer)
    out[f"{SEQUENCE}.pt"] = buffer.getvalue()
    out[f"{SEQUENCE}.json"] = json.dumps({"approved": True}).encode()  # healer.approved_sequence
    return out


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--out", type=Path, default=REPO / "dist")
    parser.add_argument("--version", required=True, help="of the models, for the file's name")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"fastqubes-models-{args.version}.zip"
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files().items():
            z.writestr(zipfile.ZipInfo(name, EPOCH), data, zipfile.ZIP_DEFLATED)
    print(f"{path}: {path.stat().st_size / 1e6:.1f} MB")
    print(f"sha256 {hashlib.sha256(path.read_bytes()).hexdigest()}")


if __name__ == "__main__":
    main()
