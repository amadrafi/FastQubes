"""Train the per-frame turn model on cached synthetic crops, or evaluate a trained one.

    python scripts/build_turn_dataset.py data/synth/v1 data/synth/v2 data/synth/v3 \
        --out data/annotated/turn_v1
    python scripts/train_turn_model.py data/annotated/turn_v1 --name turn_v1 \
        --init models/cube_det_v3.pt --epochs 40
    python scripts/train_turn_model.py data/annotated/turn_v1 --name turn_v1_p4 \
        --arch yolo11n_p4 --init models/cube_det_v3.pt --epochs 35
    python scripts/train_turn_model.py data/annotated/turn_v2 --name turn_v2 \
        --arch yolo11n_p4 --init models/cube_det_v3.pt --epochs 20
    python scripts/train_turn_model.py data/annotated/turn_v1 --eval models/turn_v1.mlpackage

A dataset with several frames per sample (its ``offsets``) trains a multi-frame model. Single
renders in it stand in for a layer that is not moving: their earlier frames are the same image,
shifted a little as if the whole cube drifted. All frames of a sample get the same flips and
lighting, but their own noise.

Targets (see ``mlcube.moves.turn_model``):

- turning: soft, 0 below 3 degrees and 1 above 7. A layer a few degrees out looks the same as
  one in line, so a hard 0/1 at any threshold would punish the model for what it cannot see.
- axis x layer: cross-entropy weighted from 0 at 2 degrees to 1 at 8 degrees, for the same
  reason: which layer is turning is unreadable until it is visibly out of line.
- angle: (sin 4a, cos 4a) of the true axis-layer class's head, on every sample with a turn.
  A cube with no turn is every layer at angle 0, so on those samples all nine heads learn 0
  (at a lower weight): the decoder then sees the angle rest at 0 between turns.

Optimiser: AdamW with a lower learning rate on the backbone (``--backbone-lr``) than on the
head, warm-up and gradient clipping. With one rate of 1.5e-3 for all, a run collapsed in its
first epochs: the pretrained features became the same for every input (batch std 0.001 against
0.1 at the start) and never recovered. ``feat_std`` in the epoch log watches for that.

Augmentation: crop scale +-15% and shift +-8% (real detector boxes are looser or tighter than
the synthetic ones), the 8 flips / quarter rotations of the crop with their exact label change,
colour, blur, motion blur, low resolution, noise, JPEG and occluding blobs.

Settings and data go to runs/<name>/run_record.json when the run starts; per-epoch numbers to
runs/<name>/epochs.jsonl and the latest weights to runs/<name>/last.pt. At the end:
models/<name>.pt (weights + config), models/<name>.json (settings, data, held-out metrics) and
runs/<name>/eval.json. Evaluation reports turning
accuracy / AUC, axis-layer accuracy above 10 degrees, angle error by |angle| bucket and the
axis confusion, on the held-out split as cut (``exact``) and with jittered boxes (``jitter``),
plus ms per frame; ``--eval`` writes the same to runs/<model name>/eval_coreml.json (or
eval_torch.json). Must run under ``if __name__ == "__main__":``: macOS starts loader workers by
re-importing it.
"""

import argparse
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from mlcube.moves.tokens import N_TOKENS, d4_tokens
from mlcube.moves.turn_model import (
    INPUT,
    MARGIN,
    N_OUT,
    TurnModel,
    build_net,
    class_index,
    crop_square,
    d4_image,
    d4_label,
    encode_angle,
    square_around,
    turning_target,
)
from mlcube.moves.turns import wrap_angle

BUCKETS = [(0, 5), (5, 10), (10, 20), (20, 30), (30, 45)]  # |angle| in degrees


# ------------------------------------------------------------------------------ data
def jitter_square(box, rng, margin=MARGIN, scale=0.15, shift=0.08):
    cx, cy, side = square_around(box, margin)
    side *= math.exp(rng.uniform(math.log(1 - scale), math.log(1 + scale)))
    return cx + rng.uniform(-shift, shift) * side, cy + rng.uniform(-shift, shift) * side, side


def photometric(img: np.ndarray, rng, noise_rng) -> np.ndarray:
    """Camera and lighting variation; colours are not the signal, layer edges are. Only the
    sensor noise comes from ``noise_rng``, so frames of one sample can share all the rest."""
    size = img.shape[0]
    x = img.astype(np.float32)
    if rng.random() < 0.8:
        x = x * rng.uniform(0.8, 1.2, 3) * rng.uniform(0.6, 1.4)
        mean = x.mean()
        x = (x - mean) * rng.uniform(0.7, 1.3) + mean
        x = 255 * (np.clip(x, 0, 255) / 255) ** rng.uniform(0.7, 1.4)
    x = np.clip(x, 0, 255).astype(np.uint8)
    if rng.random() < 0.3:
        hsv = cv2.cvtColor(x, cv2.COLOR_BGR2HSV).astype(np.int16)
        hsv[..., 0] = (hsv[..., 0] + rng.integers(-8, 9)) % 180
        hsv[..., 1] = np.clip(hsv[..., 1] * rng.uniform(0.3, 1.3), 0, 255)
        x = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if rng.random() < 0.1:
        x = cv2.cvtColor(cv2.cvtColor(x, cv2.COLOR_BGR2GRAY), cv2.COLOR_GRAY2BGR)
    if rng.random() < 0.25:  # finger-like occluder
        colour = rng.uniform(0, 255, 3) if rng.random() < 0.4 else (
            np.array([0.45, 0.58, 0.85]) * rng.uniform(80, 255))  # fmt: skip
        centre = rng.uniform(0, size, 2).astype(int)
        axes = (int(rng.uniform(0.05, 0.2) * size), int(rng.uniform(0.15, 0.5) * size))
        cv2.ellipse(x, tuple(int(c) for c in centre), axes, rng.uniform(0, 180), 0, 360,
                    tuple(float(c) for c in colour), -1)  # fmt: skip
    if rng.random() < 0.25:
        x = cv2.GaussianBlur(x, (0, 0), rng.uniform(0.3, 1.8))
    if rng.random() < 0.2:
        n = int(rng.integers(3, 12))
        kernel = np.zeros((n, n), np.float32)
        kernel[n // 2] = 1 / n
        rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rot, (n, n))
        x = cv2.filter2D(x, -1, kernel / max(kernel.sum(), 1e-6))
    if rng.random() < 0.25:
        small = max(16, int(size * rng.uniform(0.35, 0.8)))
        x = cv2.resize(cv2.resize(x, (small, small), interpolation=cv2.INTER_AREA), (size, size))
    if rng.random() < 0.5:
        x = np.clip(x + noise_rng.normal(0, rng.uniform(2, 10), x.shape), 0, 255).astype(np.uint8)
    if rng.random() < 0.5:
        ok, enc = cv2.imencode(".jpg", x, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(30, 91))])
        x = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    return x


def targets(turn: bool, axis: int, layer: int, angle: float) -> np.ndarray:
    """[turning, class, class weight, angle axis (-1: none), sin 4a, cos 4a, angle]."""
    if not turn:
        return np.array([0, 0, 0, -1, 0, 1, 0], np.float32)
    deg = abs(math.degrees(angle))
    w = float(np.clip((deg - 2) / 6, 0, 1))
    s, c = encode_angle(angle)
    t = turning_target(angle)
    return np.array([t, class_index(axis, layer), w, axis, s, c, angle], np.float32)


class TurnCrops(Dataset):
    def __init__(
        self, root: Path, rows: list[dict], size: int, train: bool, frames=1, jitter_seed=None
    ):
        self.root, self.rows, self.size, self.train = root, rows, size, train
        self.frames = frames  # crops per sample the network takes
        self.jitter_seed = jitter_seed  # fixed box jitter for the held-out "jitter" check
        self.rng = np.random.default_rng()

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        sheet = cv2.imread(str(self.root / "crops" / r["crop"]))
        images = np.split(sheet, r.get("frames", 1))
        single = len(images) == 1
        images = [images[min(j, len(images) - 1)] for j in range(self.frames)]
        axis, layer, angle = r["axis"], r["layer"], r["angle"]
        rng = self.rng
        if self.train:
            square = jitter_square(r["cache_box"], rng)
        elif self.jitter_seed is not None:
            rng = np.random.default_rng([self.jitter_seed, i])
            square = jitter_square(r["cache_box"], rng)
        else:
            square = square_around(r["cache_box"])
        cx, cy, side = square
        drift = rng.normal(0, 0.01, 2) * side if self.train and single else np.zeros(2)
        crops = [
            crop_square(im, cx + j * drift[0], cy + j * drift[1], side, self.size)
            for j, im in enumerate(images)
        ]
        if self.train:
            k, seed = int(rng.integers(8)), int(rng.integers(2**32))
            if r["turn"]:
                axis, layer, angle = d4_label(k, axis, layer, angle)
            crops = [photometric(d4_image(c, k), np.random.default_rng(seed), rng) for c in crops]
        token = r.get("token", -1)  # -1: not labelled
        if token > 0 and self.train:
            token = d4_tokens(k)[token]
        # 8th: the layer targets count (a wide move or rotation has none); 9th: move token
        extra = [0.0 if r.get("token_only") else 1.0, token]
        y = np.concatenate([targets(r["turn"], axis, layer, angle), np.float32(extra)])
        return torch.from_numpy(np.concatenate(crops, axis=2)), torch.from_numpy(y)


def seed_worker(_):
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = np.random.default_rng(torch.initial_seed() % 2**32)


def to_tensor(batch_bgr: torch.Tensor, device) -> torch.Tensor:
    """(B, H, W, 3 x frames) BGR uint8 -> (B, 3 x frames, H, W) RGB float 0..1 on the device."""
    x = batch_bgr.to(device)
    rgb = x.reshape(*x.shape[:3], -1, 3).flip(-1).reshape(x.shape)
    return rgb.permute(0, 3, 1, 2).float().div_(255)


# ------------------------------------------------------------------------------ loss
def loss_fn(out: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
    """Layer targets for rows that have them, plus the move token for rows that have one."""
    layers = y[:, 7] > 0
    total, parts = layer_loss(out[layers], y[layers])
    if out.shape[1] > N_OUT:
        token = y[:, 8].long()
        ce = torch.nn.functional.cross_entropy(
            out[:, N_OUT:], token, ignore_index=-1, label_smoothing=0.05, reduction="sum"
        ) / (token >= 0).sum().clamp(min=1)
        total, parts["token"] = total + ce, ce.item()
    return total, parts


def layer_loss(out: torch.Tensor, y: torch.Tensor) -> tuple[torch.Tensor, dict]:
    n = len(out)
    turn_t, cls, w, has, tgt = y[:, 0], y[:, 1].long(), y[:, 2], y[:, 3] >= 0, y[:, 4:6]
    l_turn = torch.nn.functional.binary_cross_entropy_with_logits(out[:, 0], turn_t)
    ce = torch.nn.functional.cross_entropy(
        out[:, 1:10], cls, reduction="none", label_smoothing=0.05
    )
    l_cls = (ce * w).sum() / w.sum().clamp(min=1)
    ang = out[:, 10:28].reshape(n, 9, 2)
    pred = ang[torch.arange(n, device=out.device), cls]
    l_ang = ((pred - tgt) ** 2).sum(1)[has].mean() if has.any() else out.sum() * 0
    rest = torch.tensor([0.0, 1.0], device=out.device)
    l_zero = ((ang - rest) ** 2).sum(2).mean(1)[~has].mean() if (~has).any() else out.sum() * 0
    total = l_turn + l_cls + 2 * l_ang + 0.5 * l_zero
    parts = {"turn": l_turn.item(), "cls": l_cls.item(), "ang": l_ang.item(), "zero": l_zero.item()}
    return total, parts


# ------------------------------------------------------------------------ evaluation
def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    pos, neg = scores[labels], scores[~labels]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]), kind="mergesort")
    ranks = np.empty(len(order))
    ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def evaluate(out: np.ndarray, y: np.ndarray) -> dict:
    """Held-out metrics from raw outputs (N, N_OUT) and target rows from ``targets``."""
    turning = 1 / (1 + np.exp(-out[:, 0]))
    has = y[:, 3] >= 0
    deg = np.where(has, np.abs(np.degrees(y[:, 6])), 0.0)
    truth = has & (deg > 5)
    m = {"n": int(len(y)), "turning_n": int(truth.sum())}
    m["turning_auc"] = auc(turning, truth)
    m["turning_acc"] = float(((turning > 0.5) == truth).mean())
    clear = ~has | (deg < 2) | (deg > 8)  # outside the ramp where the target is soft
    m["turning_acc_clear"] = float(((turning > 0.5) == truth)[clear].mean())
    m["false_turning_rate"] = float((turning[~has] > 0.5).mean())
    m["missed_turning_rate_gt10"] = float((turning[has & (deg > 10)] <= 0.5).mean())

    cls_pred = out[:, 1:10].argmax(1)
    cls_true = y[:, 1].astype(int)
    big = has & (deg > 10)
    m["axis_layer_acc_gt10"] = float((cls_pred == cls_true)[big].mean())
    m["axis_acc_gt10"] = float((cls_pred // 3 == cls_true // 3)[big].mean())
    conf = np.zeros((3, 3), int)
    for t, p in zip(cls_true[big] // 3, cls_pred[big] // 3, strict=True):
        conf[t, p] += 1
    m["axis_confusion_gt10"] = conf.tolist()  # rows: true axis, columns: predicted
    per_class = {}
    for k in range(9):
        sel = big & (cls_true == k)
        per_class[f"{k // 3}:{k % 3 - 1:+d}"] = [float((cls_pred[sel] == k).mean()), int(sel.sum())]
    m["axis_layer_acc_by_class_gt10"] = per_class

    ang = out[:, 10:28].reshape(-1, 9, 2)

    def angles(classes):
        v = ang[np.arange(len(out)), classes]
        return np.arctan2(v[:, 0], v[:, 1]) / 4

    err_true = np.abs(np.degrees([wrap_angle(a) for a in angles(cls_true) - y[:, 6]]))
    err_pred = np.abs(np.degrees([wrap_angle(a) for a in angles(cls_pred) - y[:, 6]]))
    buckets = {}
    for lo, hi in BUCKETS:
        sel = has & (deg >= lo) & (deg < hi)
        right = sel & (cls_pred == cls_true)
        buckets[f"{lo}-{hi}"] = {
            "n": int(sel.sum()),
            "mae_true_class": float(err_true[sel].mean()),
            "mae_predicted_class": float(err_pred[sel].mean()),
            "mae_when_class_right": float(err_pred[right].mean()) if right.any() else None,
            "median_true_class": float(np.median(err_true[sel])),
        }
    m["angle_error_deg"] = buckets
    sel = has & (deg > 10) & (deg < 35)
    sign_true = np.sign(angles(cls_true))
    m["angle_sign_acc_10_35"] = float((sign_true[sel] == np.sign(y[sel, 6])).mean())
    m["mae_true_class_turning"] = float(err_true[truth].mean())
    m["mae_predicted_class_turning"] = float(err_pred[truth].mean())
    m["rest_angle_abs_deg"] = float(np.abs(np.degrees(angles(cls_pred)))[~has].mean())
    return m


def by_source(out: np.ndarray, y: np.ndarray, rows: list[dict]) -> dict:
    """``evaluate`` on each kind of held-out data: single renders at the top level (comparable
    across models), animated solves under "sequence", real still clips under "still"."""
    source = np.array([r.get("source", "render") for r in rows])
    result = evaluate(out[source == "render"], y[source == "render"])
    if (source == "sequence").any():
        result["sequence"] = evaluate(out[source == "sequence"], y[source == "sequence"])
    still = source == "still"
    known = y[:, 8] >= 0
    if out.shape[1] > N_OUT and known.any():
        right = out[known, N_OUT:].argmax(1) == y[known, 8]
        moving = y[known, 8] > 0
        result["token_acc"] = {
            "moving": float(right[moving].mean()),
            "idle": float(right[~moving].mean()),
        }
    if still.any():
        result["still"] = {
            "n": int(still.sum()), "false_turning_rate": float((out[still, 0] > 0).mean())
        }  # fmt: skip
    return result


def predict_loader(net, loader, device) -> tuple[np.ndarray, np.ndarray]:
    net.eval()
    outs, ys = [], []
    with torch.no_grad():
        for x, y in loader:
            outs.append(net(to_tensor(x, device)).float().cpu().numpy())
            ys.append(y.numpy())
    return np.concatenate(outs), np.concatenate(ys)


def eval_model(path: Path, root: Path, rows: list[dict], size: int) -> dict:
    """Evaluate a saved model (.pt or .mlpackage) through ``TurnModel``, plus its latency on
    a full 1280x720 frame (crop + network, batch 1)."""
    model = TurnModel(path)
    result = {"model": str(path)}
    for name, seed in (("exact", None), ("jitter", 0)):
        ds = TurnCrops(root, rows, model.size, False, len(model.offsets), seed)
        crops, ys = zip(*(ds[i] for i in range(len(ds))), strict=True)
        out = np.concatenate([model.raw(np.stack([c.numpy() for c in crops[i : i + 64]]))
                              for i in range(0, len(crops), 64)])  # fmt: skip
        y = np.stack([y.numpy() for y in ys])
        result[name] = by_source(out, y, rows)
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3), np.uint8)
    from mlcube.detection.cube import CubeDetection

    det = CubeDetection((500, 200, 700, 420), np.zeros((4, 2), np.int32), 1.0)
    for i in range(10):
        model.predict(frame, det, i / 60)
    t0 = time.perf_counter()
    for i in range(10, 210):
        model.predict(frame, det, i / 60)
    result["ms_per_frame"] = (time.perf_counter() - t0) / 200 * 1000
    return result


# ------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, help="folder from build_turn_dataset.py")
    parser.add_argument("--name", default="turn_v1")
    parser.add_argument("--arch", default="yolo11n", choices=["yolo11n", "yolo11n_p4", "tiny"])
    parser.add_argument("--init", help="detector checkpoint for the backbone, e.g. cube_det_v3.pt")
    parser.add_argument("--weights", help="turn model .pt to continue from (whole network)")
    parser.add_argument("--tokens", action="store_true", help="also learn the move tokens")
    parser.add_argument("--size", type=int, default=INPUT)
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1.5e-3, help="head learning rate")
    parser.add_argument("--backbone-lr", type=float, default=3e-4)
    parser.add_argument("--clip", type=float, default=2.0, help="gradient norm limit")
    parser.add_argument("--warmup", type=float, default=2.0, help="warm-up epochs")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="mps")
    parser.add_argument("--limit", type=int, help="train on the first N samples (benchmarks)")
    parser.add_argument("--eval", type=Path, help="only evaluate this .pt / .mlpackage")
    args = parser.parse_args()

    labels = json.loads((args.data / "labels.json").read_text())
    train_rows = [r for r in labels["samples"] if r["split"] == "train"][: args.limit]
    held = [r for r in labels["samples"] if r["split"] == "holdout"]
    if args.eval:
        result = eval_model(args.eval, args.data, held, args.size)
        kind = "coreml" if args.eval.suffix == ".mlpackage" else "torch"
        out = Path("runs") / args.eval.stem / f"eval_{kind}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))
        return

    run_dir = Path("runs") / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    settings = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    settings.update(margin=MARGIN, optimizer="AdamW wd 0.05, cosine after warm-up")
    record = {"settings": settings, "data": labels["meta"],
              "base_weights": args.weights or args.init,
              "train_samples": len(train_rows), "holdout_samples": len(held)}  # fmt: skip
    (run_dir / "run_record.json").write_text(json.dumps(record, indent=2))

    device = torch.device(args.device)
    offsets = labels["meta"].get("offsets", [0.0])
    frames, n_out = len(offsets), N_OUT + (N_TOKENS if args.tokens else 0)
    net = build_net(args.arch, args.size, None if args.weights else args.init, frames, n_out)
    if args.weights:
        state, own = torch.load(args.weights, map_location="cpu")["state_dict"], net.state_dict()
        for k, v in state.items():  # weights without move tokens fill what they have
            if v.shape != own[k].shape:
                own[k][: len(v)] = v
                state[k] = own[k]
        net.load_state_dict(state)
    net = net.to(device)
    train_ds = TurnCrops(args.data, train_rows, args.size, True, frames)
    loader = DataLoader(
        train_ds, args.batch, shuffle=True, num_workers=args.workers, drop_last=True,
        worker_init_fn=seed_worker, persistent_workers=args.workers > 0,
    )  # fmt: skip
    held_loader = DataLoader(
        TurnCrops(args.data, held, args.size, False, frames), 128, num_workers=2
    )
    head = [p for n, p in net.named_parameters() if not n.startswith("backbone.")]
    groups = [{"params": net.backbone.parameters(), "lr": args.backbone_lr},
              {"params": head, "lr": args.lr}]  # fmt: skip
    opt = torch.optim.AdamW(groups, weight_decay=0.05)
    steps = args.epochs * len(loader)
    warm = max(1, int(args.warmup * len(loader)))
    probe_x = to_tensor(next(iter(held_loader))[0], device)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: min(1, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(s, steps) / steps)),
    )
    log = (run_dir / "epochs.jsonl").open("w")
    start = time.time()
    for epoch in range(args.epochs):
        net.train()
        t0, sums, n = time.time(), {}, 0
        for x, y in loader:
            out = net(to_tensor(x, device))
            loss, parts = loss_fn(out, y.to(device))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), args.clip)
            opt.step()
            sched.step()
            for k, v in {"loss": loss.item(), **parts}.items():
                sums[k] = sums.get(k, 0) + v
            n += 1
        train_s = time.time() - t0
        m = by_source(*predict_loader(net, held_loader, device), held)
        with torch.no_grad():  # ~0.1 at the start; near 0 means the features collapsed
            feat_std = net.backbone(probe_x).std(0).mean().item()
        row = {
            "epoch": epoch + 1,
            **{k: round(v / n, 4) for k, v in sums.items()},
            "img_per_s": round(n * args.batch / train_s, 1),
            "min": round((time.time() - start) / 60, 2),
            "turning_auc": round(m["turning_auc"], 4),
            "axis_layer_acc_gt10": round(m["axis_layer_acc_gt10"], 4),
            "mae_turning": round(m["mae_true_class_turning"], 2),
            "feat_std": round(feat_std, 4),
        }
        if "sequence" in m:
            q = m["sequence"]
            row["seq"] = {k: round(q[k], 4) for k in (
                "turning_auc", "axis_layer_acc_gt10", "angle_sign_acc_10_35",
                "mae_true_class_turning")}  # fmt: skip
        if "still" in m:
            row["still_false"] = round(m["still"]["false_turning_rate"], 4)
        if "token_acc" in m:
            row["token"] = {k: round(v, 3) for k, v in m["token_acc"].items()}
        torch.save(net.state_dict(), run_dir / "last.pt")  # weights only, for a mid-way look
        log.write(json.dumps(row) + "\n")
        log.flush()
        print(json.dumps(row), flush=True)

    weights = Path("models") / f"{args.name}.pt"
    config = {"arch": args.arch, "size": args.size, "margin": MARGIN, "n_out": n_out,
              "offsets": offsets}  # fmt: skip
    torch.save({"config": config, "state_dict": net.cpu().state_dict(), "record": record}, weights)
    result = eval_model(weights, args.data, held, args.size)
    (run_dir / "eval.json").write_text(json.dumps(result, indent=2))
    info = {**record, "config": config, "minutes": round((time.time() - start) / 60, 1),
            "metrics": {k: result[k] for k in ("exact", "jitter", "ms_per_frame")}}  # fmt: skip
    (Path("models") / f"{args.name}.json").write_text(json.dumps(info, indent=2))
    print(f"weights: {weights}\nexact: {json.dumps(result['exact'])}")
    print(f"next: python scripts/export_turn_model.py {weights}")


if __name__ == "__main__":
    main()
