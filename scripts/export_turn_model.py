"""Export turn model weights to a Core ML package and check it against torch.

    python scripts/export_turn_model.py models/turn_v1.pt    # -> models/turn_v1.mlpackage

Input ``image``: (1, 3 x frames, size, size) float RGB in 0..1, the crop from ``TurnModel.crop``.
Output ``heads``: (1, 28), decoded by ``mlcube.moves.turn_model.decode_outputs``. The crop size,
margin and frame offsets are stored in the package metadata, so ``TurnModel`` reads them from there.
Tries TorchScript tracing first, then ``torch.export`` (coremltools 9 is not tested with
every torch release).
"""

import argparse
import time
from pathlib import Path

import coremltools as ct
import numpy as np
import torch

from mlcube.moves.turn_model import N_OUT, build_net, decode_outputs
from mlcube.moves.turns import wrap_angle


class WithInner(torch.nn.Module):
    """Also hands out the inner features, for the sequence model."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, x):
        inner = self.net.inner(x)
        return self.net.fc[3:](inner), inner


def convert(net, example, names):
    common = dict(
        inputs=[ct.TensorType(name="image", shape=tuple(example.shape))],
        outputs=[ct.TensorType(name=n) for n in names],
        convert_to="mlprogram",
        minimum_deployment_target=ct.target.macOS13,
    )
    errors = []
    try:
        return ct.convert(torch.jit.trace(net, example), **common), "torch.jit.trace"
    except Exception as e:  # noqa: BLE001 - report and try the other front end
        errors.append(f"trace: {type(e).__name__}: {e}")
    try:
        exported = torch.export.export(net, (example,)).run_decompositions({})
        return ct.convert(exported, **common), "torch.export"
    except Exception as e:  # noqa: BLE001
        errors.append(f"export: {type(e).__name__}: {e}")
    raise RuntimeError("Core ML conversion failed:\n" + "\n".join(errors))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument(
        "--inner",
        action="store_true",
        help="add the inner features (output ``inner``) for the sequence model",
    )
    parser.add_argument("--out", type=Path, help="default: weights path with .mlpackage")
    args = parser.parse_args()

    ckpt = torch.load(str(args.weights), map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    offsets = cfg.get("offsets", [0.0])
    net = build_net(cfg["arch"], cfg["size"], frames=len(offsets), n_out=cfg.get("n_out", N_OUT))
    net.load_state_dict(ckpt["state_dict"])
    net.eval()
    shape = (1, 3 * len(offsets), cfg["size"], cfg["size"])
    example = torch.rand(*shape)
    if args.inner:
        model, front = convert(WithInner(net).eval(), example, ["heads", "inner"])
    else:
        model, front = convert(net, example, ["heads"])
    model.short_description = (
        "ML-Cube turn model: turning logit, 9 axis-layer logits, 9x(sin 4a, cos 4a)"
    )
    meta = model.user_defined_metadata
    meta.update(size=str(cfg["size"]), margin=str(cfg["margin"]), arch=cfg["arch"],
                offsets=",".join(str(v) for v in offsets),
                source=str(args.weights), converter=front)  # fmt: skip
    out = args.out or args.weights.with_suffix(".mlpackage")
    model.save(str(out))
    print(f"coreml ({front}): {out}")

    # Same numbers as torch? Core ML runs in float16, so compare decoded estimates too.
    reloaded = ct.models.MLModel(str(out))
    rng = np.random.default_rng(0)
    diffs, same, angle_err = [], 0, []
    for _ in range(20):
        x = rng.random(shape, np.float32)
        with torch.no_grad():
            ref = net(torch.from_numpy(x)).numpy().ravel()
        got = np.asarray(reloaded.predict({"image": x})["heads"]).ravel()
        diffs.append(np.abs(ref - got).max())
        a, b = decode_outputs(ref), decode_outputs(got)
        same += (a.axis, a.layer) == (b.axis, b.layer)
        angle_err.append(abs(np.degrees(wrap_angle(a.angle - b.angle))))  # +-45 meet
    print(f"max |torch - coreml| = {max(diffs):.4f}; same axis-layer {same}/20; "
          f"angle diff max {max(angle_err):.2f} deg")  # fmt: skip
    x = rng.random(shape, np.float32)
    for _ in range(10):
        reloaded.predict({"image": x})
    t0 = time.perf_counter()
    for _ in range(200):
        reloaded.predict({"image": x})
    print(f"Core ML predict: {(time.perf_counter() - t0) / 200 * 1000:.2f} ms")


if __name__ == "__main__":
    main()
