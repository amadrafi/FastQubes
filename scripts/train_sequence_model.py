"""Train the sequence model (``mlcube.moves.sequence``) on cached features.

    python scripts/cache_turn_features.py --model models/turn_v5.pt --out data/annotated/seq_v1
    python scripts/train_sequence_model.py data/annotated/seq_v1 --folds 4        # compare settings
    python scripts/train_sequence_model.py data/annotated/seq_v1 --name seq_v1    # final model

``--folds`` is for choosing settings: it trains without one group of algorithms at a time and
scores on those, so the test clips are not used for choices. A clip played backwards or faster
(``cache_turn_features.py --reverse --fast``) is in the same group as the clip. Still clips are
split into groups too: on the left-out ones it counts moves invented while no layer turns. On
clips nobody labelled (``--free``) it counts pairs that undo each other (R R'), which a solver
almost never turns. The final run trains on every training clip for a fixed number of epochs
and then scores the test clips once.

Training items are whole clips as recorded and, with ``--splice``, streams joined from pieces
of several clips: runs of moves cut where the hands paused (found by ``--align-model``), and
stretches of still clips. That breaks the drills' fixed patterns and puts regrips and a cube
held still or rotated between moves, as in a solve. While no layer turns, the network may say
nothing or a whole-cube rotation, but no turn.

Verified real solves (``scripts/self_train.py``, ``data/annotated/real_v<k>``, kind ``solve``)
train with the drills when their folder is given too: one version each, counted ``--real-repeat``
times an epoch; their test solves are scored apart (``solves``).

    python scripts/train_sequence_model.py data/annotated/seq_v3 data/annotated/real_v1 \
        --name seq_v5 --out /tmp/seq_v5.pt --epochs 14 --splice 0.5 --still-share 0.25 --vote 3

Accuracy is 1 - edit distance / moves: missed, wrong and invented moves all count.
"""

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from mlcube.moves.metrics import align
from mlcube.moves.sequence import (
    BLOCKS,
    JOIN,
    build_sequence_net,
    join_doubles,
    mix,
    on_clock,
    read_out,
)
from mlcube.moves.tokens import BLANK, TOKENS, undoes

ROTATIONS = np.array([i for i, (_, layers, _) in enumerate(TOKENS, 1) if len(layers) == 3])
KINDS = ("face", "slice", "wide", "rotation")


def kind_of(token: int) -> str:
    layers = TOKENS[token - 1][1]
    return KINDS[len(layers)] if len(layers) > 1 else ("slice" if layers == (0,) else "face")


def load(root: Path) -> list[dict]:
    """Every cached clip. ``kind``: drill (moves known), sequence (animated), still (no layer
    turns), free (no labels: only looked at), solve (a verified real solve). ``base`` names the
    recording a version came from; a clip played backwards (``~rev``) or faster (``~x2``) keeps
    its base and family. A clip from a 30 fps camera (``30fps_``) is put on a 60 Hz clock, as the
    app reads it, and shares its family with the same algorithm at 60."""
    clips = []
    for f in sorted(root.glob("*.npz")):
        d = np.load(f)
        name = f.stem.removeprefix("drill_")
        kind = str(d["kind"]) if "kind" in d else ("drill" if f.stem.startswith("drill_") else
                                                   "sequence")  # fmt: skip
        base = name.split("~")[0]
        x, times = d["x"].astype(np.float32), d["times"]
        if name.startswith("30fps_"):
            rows = on_clock(times)
            x, times = np.stack([mix(v, rows) for v in x]).astype(np.float32), mix(times, rows)
        clips.append({"name": name, "x": x, "y": d["y"],
                      "test": bool(d["test"]) or kind == "free", "kind": kind,
                      "real": kind != "sequence", "base": base, "times": times,
                      "drill": f.stem.startswith("drill_"),
                      "family": re.sub(r"^30fps_|_\d+$", "", base)})  # fmt: skip
    return clips


# ------------------------------------------------------------------------------ data
def cut_points(clips: list[dict], model, gap: int = 10) -> None:
    """Adds ``cuts`` to every labelled clip: (frame, moves before it) where it may be cut, the
    middle of a pause of at least ``gap`` frames between two moves, as ``model`` places them."""
    from mlcube.moves.sequence import align_tokens

    for c in clips:
        y = [int(v) for v in c["y"][0]]
        n = c["x"].shape[1]
        c["cuts"] = [(0, 0), (n, len(y))]
        if c["kind"] == "still" or not y:
            continue
        try:
            heard = align_tokens(model.probabilities(c["x"][0]), y)
        except ValueError:
            continue
        for m, (a, b) in enumerate(zip(heard, heard[1:], strict=False), 1):
            if (b.first + b.last) / 2 - (a.first + a.last) / 2 >= gap:
                c["cuts"].insert(-1, ((a.last + b.first + 1) // 2, m))


def piece(c: dict, rng, longest: int) -> tuple[np.ndarray, list[int], bool]:
    """(features, moves, still) of a random stretch of one version of a clip."""
    v = int(rng.integers(len(c["x"])))
    f = c["x"][v]
    if c["kind"] == "still":
        n = int(rng.integers(20, 240))
        a = int(rng.integers(max(1, len(f) - n)))
        return f[a : a + n], [], True
    cuts = c["cuts"]
    i = int(rng.integers(len(cuts) - 1))
    j = i + 1
    while j + 1 < len(cuts) and cuts[j][0] - cuts[i][0] < longest * rng.random():
        j += 1
    (a, m), (b, k) = cuts[i], cuts[j]
    return f[a:b], [int(t) for t in c["y"][v][m:k]], False


def stream(clips: list[dict], stills: list[dict], rng, args) -> tuple:
    """A made-up recording: pieces of moves from several clips with still stretches between."""
    xs, ys, mask, n = [], [], [], 0
    length = int(rng.integers(args.length // 2, args.length + 1))
    while n < length:
        pool = stills if stills and rng.random() < args.still_share else clips
        f, y, still = piece(pool[int(rng.integers(len(pool)))], rng, args.length // 2)
        xs.append(f)
        ys += y
        mask.append(np.full(len(f), still))
        n += len(f)
    return np.concatenate(xs), ys, np.concatenate(mask)


# ----------------------------------------------------------------------------- train
def train(clips: list[dict], args, log=lambda *_: None) -> list:
    """``args.vote`` networks from different random starts."""
    return [train_one(clips, args, args.seed + i, log) for i in range(args.vote)]


def train_one(clips: list[dict], args, seed: int, log):
    splice, still_share = getattr(args, "splice", 0.0), getattr(args, "still_share", 0.0)
    device = torch.device(getattr(args, "device", "cpu"))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    x = np.concatenate([c["x"][v] for c in clips for v in range(len(c["x"]))][::3])
    net = build_sequence_net(x.shape[1], args.width, args.dropout, args.blocks)
    net.mean[:], net.std[:] = torch.from_numpy(x.mean(0)), torch.from_numpy(x.std(0) + 0.05)
    net = net.to(device)
    std = net.std.cpu().numpy()
    labelled = [c for c in clips if c["kind"] != "still"]
    stills = [c for c in clips if c["kind"] == "still"] if still_share > 0 else []
    repeat = getattr(args, "real_repeat", 1)
    items = [(c, v) for c in clips if c["kind"] != "still" or stills for v in range(len(c["x"]))
             for _ in range(repeat if c["kind"] == "solve" else 1)]  # fmt: skip
    opt = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.decay)
    per_epoch = len(items) // args.batch
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, args.lr, total_steps=args.epochs * per_epoch + 1, pct_start=0.1
    )
    ctc = torch.nn.CTCLoss(blank=BLANK, zero_infinity=True)
    rot = torch.from_numpy(ROTATIONS).to(device)
    for epoch in range(args.epochs):
        net.train()
        order, total = rng.permutation(len(items)), 0.0
        for b in range(per_epoch):
            xs, ys, masks = [], [], []
            for i in order[b * args.batch : (b + 1) * args.batch]:
                if rng.random() < splice:
                    f, y, still = stream(labelled, stills, rng, args)
                else:
                    c, v = items[i]
                    f, y = c["x"][v], [int(t) for t in c["y"][v]]
                    still = np.full(len(f), c["kind"] == "still")
                keep = rng.random(len(f)) > 0.02  # a lost frame now and then
                f = f[keep] + rng.normal(0, args.noise, (keep.sum(), f.shape[1])) * std
                xs.append(torch.from_numpy(f.astype(np.float32)))
                ys.append(torch.tensor(y, dtype=torch.long))
                masks.append(torch.from_numpy(still[keep]))
            n = torch.tensor([len(f) for f in xs])
            # Lengths rounded up: a GPU keeps compiled kernels for every shape it has seen.
            pad = -int(n.max()) % 128
            xs[0] = torch.nn.functional.pad(xs[0], (0, 0, 0, int(n.max()) + pad - len(xs[0])))
            masks[0] = torch.nn.functional.pad(masks[0], (0, len(xs[0]) - len(masks[0])))
            batch = torch.nn.utils.rnn.pad_sequence(xs, batch_first=True).transpose(1, 2)
            logp = net(batch.to(device)).log_softmax(1)  # (B, tokens, frames)
            still = torch.nn.utils.rnn.pad_sequence(masks, batch_first=True).to(device)
            if still.any():  # no turn here: a rotation counts as nothing; no move may be put here
                quiet = torch.logsumexp(torch.cat([logp[:, :1], logp[:, rot]], 1), 1)
                blank = torch.where(still, quiet, logp[:, 0])
                rest = logp[:, 1:].masked_fill(still[:, None], -1e4)
                logp = torch.cat([blank[:, None], rest], 1)
            lengths = torch.tensor([len(y) for y in ys])
            loss = ctc(logp.permute(2, 0, 1).cpu(), torch.cat(ys), n, lengths)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            total += loss.item()
        log(f"epoch {epoch + 1} loss {total / max(1, per_epoch):.3f}")
    return net.cpu().eval()


def probabilities(nets: list, x: np.ndarray) -> np.ndarray:
    """(frames, N_TOKENS) averaged over the voting networks."""
    with torch.no_grad():
        p = sum(net(torch.from_numpy(x.T[None])).softmax(1) for net in nets)[0].T.numpy()
    return p / len(nets)


def predict(nets: list, x: np.ndarray, join: int = JOIN) -> list[int]:
    return [h.token for h in join_doubles(read_out(probabilities(nets, x)), join)]


def score(nets: list, clips: list[dict], join: int = JOIN) -> dict:
    """Moves and errors per clip, on its first version (the clip as recorded, unless trained).
    ``join``: frames between two flicks that make one double (-1: never)."""
    out = {}
    for c in clips:
        a = align(predict(nets, c["x"][0], join), [int(v) for v in c["y"][0]])
        out[c["name"]] = (a.n_truth, a.errors)
    return out


def accuracy(rows: dict, keep=lambda name: True) -> float:
    n = sum(r[0] for k, r in rows.items() if keep(k))
    return 1 - sum(r[1] for k, r in rows.items() if keep(k)) / max(n, 1)


def save(path: Path, nets: list, config: dict, record: dict) -> None:
    """The networks as ``SequenceModel`` reads them, and ``<path>.json`` beside them."""
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"config": config, "state_dicts": [n.state_dict() for n in nets], "record": record},
               path)  # fmt: skip
    path.with_suffix(".json").write_text(json.dumps({"config": config, **record}, indent=2))


# --------------------------------------------------------------------------- measure
def by_kind(pairs: list[tuple[list[int], list[int]]]) -> dict:
    """Per kind of move: how many were made, how many were read right, how many invented."""
    out = {k: [0, 0, 0] for k in KINDS}
    for heard, truth in pairs:
        a = align(heard, truth)
        for i, j in a.ops:
            if j is not None:
                out[kind_of(truth[j])][0] += 1
                out[kind_of(truth[j])][1] += i is not None and heard[i] == truth[j]
            else:
                out[kind_of(heard[i])][2] += 1
    return {k: {"moves": n, "right": r, "invented": e} for k, (n, r, e) in out.items()}


def free_reading(heard: list[int], seconds: float) -> dict:
    """What can be said without labels: moves a minute and pairs that undo each other."""
    undo = sum(undoes(a, b) for a, b in zip(heard, heard[1:], strict=False))
    again = sum(a == b for a, b in zip(heard, heard[1:], strict=False))
    return {"moves": len(heard), "seconds": seconds, "undo": undo, "again": again}


def summary(rows: dict, kinds: dict, still: dict, free: dict, drills: set) -> dict:
    turns = sum(v["turns"] for v in still.values())
    minutes = sum(v["seconds"] for v in still.values()) / 60
    moves, undo = sum(v["moves"] for v in free.values()), sum(v["undo"] for v in free.values())
    return {
        "accuracy": accuracy(rows),
        "moves": sum(r[0] for r in rows.values()),
        "drills": accuracy(rows, lambda k: k in drills),
        "kinds": {k: f"{v['right']}/{v['moves']} +{v['invented']}" for k, v in kinds.items()},
        "still_turns_per_min": turns / max(minutes, 1e-9),
        "free_undo_per_100": 100 * undo / max(moves, 1),
        "free_again_per_100": 100 * sum(v["again"] for v in free.values()) / max(moves, 1),
        "free_moves_per_min": 60 * moves / max(sum(v["seconds"] for v in free.values()), 1e-9),
    }


def cross_validate(clips: list[dict], args) -> dict:
    """Trains ``args.folds`` times, each without one group of algorithms and still clips."""
    training = [c for c in clips if not c["test"]]
    free = [c for c in clips if c["kind"] == "free" and c["base"] in args.free_clips]
    # Drills first, in the same groups as before other clips were added.
    families = sorted({c["family"] for c in training if c["drill"]})
    families += sorted({c["family"] for c in training if c["real"] and not c["drill"]} - {
        c["family"] for c in training if c["kind"] == "still"})  # fmt: skip
    stills = sorted({c["base"] for c in training if c["kind"] == "still"})
    rows, pairs, still, heard_free, dump = {}, [], {}, {}, {}
    for k in range(args.folds):
        out = set(families[k :: args.folds]) | set(stills[k :: args.folds])
        left = [c for c in training if c["real"] and (c["family"] in out or c["base"] in out)]
        nets = train([c for c in training if c not in left], args)
        for c in left:
            if "~" in c["name"]:
                continue  # score the recordings as they are
            p = probabilities(nets, c["x"][0])
            dump[c["name"]] = p
            heard = [h.token for h in join_doubles(read_out(p), JOIN)]
            if c["kind"] == "still":
                turns = sum(kind_of(t) != "rotation" for t in heard)
                still[c["name"]] = {"turns": turns, "seconds": float(np.ptp(c["times"]))}
            else:
                truth = [int(v) for v in c["y"][0]]
                rows[c["name"]] = (len(truth), align(heard, truth).errors)
                pairs.append((heard, truth))
        for c in free:
            p = probabilities(nets, c["x"][0])
            dump[f"{c['name']}@{k}"] = p
            heard = [h.token for h in join_doubles(read_out(p), JOIN)]
            heard_free[f"{c['name']}@{k}"] = free_reading(heard, float(np.ptp(c["times"])))
        print(f"fold {k + 1}: {len(left)} clips left out", flush=True)
    drills = {c["name"] for c in training if c["drill"]}
    result = summary(rows, by_kind(pairs), still, heard_free, drills)
    result["clips"] = {k: f"{1 - e / n:.0%}" for k, (n, e) in rows.items()}
    result["still"] = still
    if args.dump:
        args.dump.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(args.dump, **dump)
    return result


# ------------------------------------------------------------------------------ main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path, nargs="+", help="folders of cached clips")
    parser.add_argument("--name", default="seq_v1")
    parser.add_argument("--out", type=Path, help="where the model goes (models/<name>.pt)")
    parser.add_argument("--real-repeat", type=int, default=8,
                        help="times a verified real solve counts in an epoch")  # fmt: skip
    parser.add_argument("--folds", type=int, help="compare settings without the test clips")
    parser.add_argument("--epochs", type=int, default=25)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--decay", type=float, default=0.05)
    parser.add_argument("--width", type=int, default=160)
    parser.add_argument("--vote", type=int, default=1, help="networks that vote")
    parser.add_argument(
        "--blocks",
        type=lambda t: [[int(v) for v in b.split("x")] for b in t.split(",")],
        default=[list(b) for b in BLOCKS],
        help="layers as dilation x kernel",
    )
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--noise", type=float, default=0.2, help="feature noise, in std")
    parser.add_argument("--splice", type=float, default=0.0, help="share of joined streams")
    parser.add_argument("--still-share", type=float, default=0.0,
                        help="share of still pieces in joined streams")  # fmt: skip
    parser.add_argument("--length", type=int, default=900, help="longest joined stream, frames")
    parser.add_argument("--align-model", type=Path, default=Path("models/seq_v3.pt"),
                        help="places the moves, to find where clips may be cut")  # fmt: skip
    parser.add_argument("--skip", nargs="*", default=[], help="leave out clips whose name has")
    parser.add_argument("--free-clips", nargs="*",
                        default=["fast_turns_00", "slow_turns_01", "slow_turns_02"])  # fmt: skip
    parser.add_argument("--dump", type=Path, help="--folds: save left-out probabilities here")
    parser.add_argument("--device", default="mps" if torch.backends.mps.is_available() else "cpu")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    torch.set_num_threads(args.threads)
    clips = [c for root in args.data for c in load(root)
             if not any(s in c["name"] for s in args.skip)]  # fmt: skip
    if args.splice > 0:
        from mlcube.moves.sequence import SequenceModel

        cut_points([c for c in clips if not c["test"]], SequenceModel(args.align_model))
    training = [c for c in clips if not c["test"]]
    t0 = time.time()
    if args.folds:
        result = cross_validate(clips, args)
        result["seconds"] = round(time.time() - t0)
        result["settings"] = {k: str(v) for k, v in vars(args).items()}
        print(json.dumps(result))
        return

    nets = train(training, args, lambda s: print(s, flush=True))
    tests = [c for c in clips if c["test"] and c["kind"] in ("drill", "sequence", "solve")]
    rows = score(nets, tests)
    real = {c["name"] for c in clips if c["real"] and c["kind"] != "solve"}
    solves = {c["name"] for c in tests if c["kind"] == "solve"}
    result = {
        "real": accuracy(rows, lambda k: k in real),
        "animated": accuracy(rows, lambda k: k not in real and k not in solves),
        "clips": {k: {"moves": n, "accuracy": 1 - e / n} for k, (n, e) in rows.items()},
    }
    if solves:
        result["solves"] = accuracy(rows, lambda k: k in solves)
    config = {"n_in": clips[0]["x"].shape[2], "width": args.width, "blocks": args.blocks}
    settings = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    settings["data"] = [str(d) for d in args.data]
    record = {"settings": settings, "train": [c["name"] for c in training], "result": result}
    save(args.out or Path("models") / f"{args.name}.pt", nets, config, record)
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
