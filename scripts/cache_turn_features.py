"""What the turn model sees in every frame of a clip, cached for the sequence model.

    python scripts/cache_turn_features.py --model models/turn_v5.pt --out data/annotated/seq_v1

For each clip this stores the turn model's inner features for all frames and the moves made, as
tokens (``mlcube.moves.tokens``). Drills (``data/raw/*/drill_*.mp4``) know their moves; animated
solves (``data/synth/turns_v1``) come with them. Training clips are stored in several versions:
the 8 flips and quarter turns of the crop, each with its own lighting, blur and box error, fixed
over the clip as in a real recording. ``TEST`` clips are stored once, as they are.

    python scripts/cache_turn_features.py --model models/turn_v6.pt --out data/annotated/seq_v3 \
        --reverse 16 --fast 8

``--reverse`` adds each drill played backwards: the inverse moves in reverse order, a valid clip
(``<clip>~rev.npz``). It has to be done on frames, since the turn model looks at earlier ones.
``--fast`` adds the slow drills at twice the speed, both ways (``~x2``, ``~rev_x2``): single
moves as quick as in a solve. ``--still`` clips turn no layer and have no moves; ``--free`` clips
are stored once, without moves, to look at what a trained network reads in them.
"""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset
from train_turn_model import photometric, to_tensor

from mlcube.capture.video import VideoFile
from mlcube.data.turn_sequences import find_sequences, load_drill, load_sequence
from mlcube.detection.cube import CubeTracker
from mlcube.geometry import CUBE_ROTATIONS, canonical_rotation
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.tokens import d4_tokens, played_backwards, token, token_of
from mlcube.moves.turn_model import (
    TurnModel,
    crop_square,
    d4_image,
    history,
    playback,
    square_around,
)
from mlcube.moves.view import SolverView

# Never trained on. Every kind of move and speed, some algorithms in no training clip.
TEST = {"tperm_00", "uaperm_00", "sexy_02", "sexy_03", "sledge_01", "L_00", "Up_00", "Fp_00",
        "y_00", "fat_antisune_00", "oll_h_00", "s_comm_01", "x_sexy_00",
        "30fps_tperm_00", "30fps_uaperm_00", "30fps_oll_h_00", "30fps_fat_antisune_00",
        "30fps_y_00"}  # fmt: skip
# Takes with another number of reps than shown. Ending solved does not prove six: some drills
# are back after three. Counted from the colour of the sticker facing the camera, which every
# slice and wide move changes (sexy_03: by ``forced.align_moves`` with 1 to 10 reps). The single
# moves B, L', R2 and M' were done 7 times: counted by eye from the layer's colours, after the
# colours voted through the moves said so (19 December). 30fps_jperm: by eye, and by likelihood.
REPS = {"sexy_03": 8, "oll_h_00": 3, "s_comm_01": 3, "s_comm_00": 1, "s_u_00": 3,
        "B_00": 7, "Lp_00": 7, "R2_00": 7, "Mp_00": 7, "30fps_jperm_00": 5}  # fmt: skip
# Takes done as another algorithm than shown: x_sexy_00 brings B up first (seen by eye).
ALG = {"x_sexy_00": "x' R U R' U' x"}
SKIP: set[str] = set()
TILTED = {"B_00", "Bp_00"}  # held with B towards the camera: the "facing" view
SLOW = 2.5  # moves per second: drills below this are also cached at twice the speed


def clip_name(clip: Path) -> str:
    """What a drill clip is called in ``TEST``, ``REPS`` and ``ALG`` and in the cache. The clips of
    ``data/raw/30fps`` have the same file names as older ones, so their folder goes first."""
    name = clip.stem.removeprefix("drill_")
    return f"30fps_{name}" if clip.parent.name == "30fps" else name


def duration(clip: Path, span: tuple[float, float]) -> float:
    """Seconds of a clip inside ``span``."""
    stamps = json.loads(clip.with_suffix(".json").read_text())["timestamps"]
    return min(stamps[-1] - stamps[0], span[1]) - span[0]


def drill_moves(clip: Path) -> list[Move]:
    """The moves a drill clip really holds (``REPS`` and ``ALG`` correct the sidecar)."""
    drill, name = load_drill(clip), clip_name(clip)
    return parse_sequence(ALG.get(name, drill.alg)) * REPS.get(name, drill.reps)


def drill_tokens(clip: Path) -> list[int]:
    name = clip_name(clip)
    view = SolverView("facing" if name in TILTED else load_drill(clip).view)
    return [token_of(m, view) for m in drill_moves(clip)]


def relabel(folder: Path) -> None:
    """Writes each cached drill's moves again from ``drill_tokens``, where they changed. The
    features do not depend on them. A version's crop transform is its ``k``, or for older caches
    its number mod 8 (all training clips have 8 or 16 versions; test clips one, as recorded)."""
    for f in sorted(folder.glob("drill_*.npz")):
        d = dict(np.load(f))
        backwards = "rev" in f.stem.partition("~")[2]
        tokens = drill_tokens(Path(str(d["clip"])))
        tokens = played_backwards(tokens) if backwards else tokens
        ks = d.get("k", np.arange(len(d["x"])) % 8)
        y = np.stack([d4_tokens(int(k))[np.array(tokens, int)] for k in ks])
        if y.shape == d["y"].shape and (y == d["y"]).all():
            continue
        d["y"], d["k"] = y, ks
        f.unlink()  # may be a link to an older cache, which stays as it is
        np.savez(f, **d)
        print(f"{f.stem}: {d['x'].shape[1]} frames, now {y.shape[1]} moves")


def sequence_tokens(folder: Path) -> list[int]:
    """Moves of an animated solve in camera-aligned axes, as the cube is held at that moment."""
    seq = load_sequence(folder)
    frames = [json.loads(line) for line in (folder / "frames.jsonl").open()]
    out = []
    for m in json.loads((folder / "sequence.json").read_text())["moves"]:
        t = m["start"] if m["rotation"] else (m["start"] + m["end"]) / 2
        i = max(0, min(int(t * seq.fps), len(frames) - 1))
        _, k = canonical_rotation(np.array(frames[i]["R"]))
        a = CUBE_ROTATIONS[k].T @ np.array(m["axis"], float)
        axis = int(np.argmax(np.abs(a)))
        s = int(np.sign(a[axis]))
        out.append(token(axis, [s * v for v in m["layers"]], s * m["quarter_turns"]))
    return out


def labelled_tokens(clip: Path) -> tuple[list[int], float, float]:
    """(tokens, from, to) of a clip labelled by hand: the turns of
    ``<clip>.turns.json`` after its last skipped stretch."""
    labels = json.loads(clip.with_suffix(".turns.json").read_text())
    start = max([labels["start"], *(b for _, b in labels.get("skip", []))])
    turns = [t for t in labels["camera_turns"] if t["start"] >= start]
    tokens = [token(t["axis"], [t["layer"]], t["quarter_turns"]) for t in turns]
    return tokens, start, labels["end"]


def find_boxes(clip: Path, detector) -> tuple[list, list, list[float]]:
    """(boxes, boxes as tracked backwards, times) of every frame, None where there is no cube."""
    with VideoFile(clip) as video:
        found = [(detector.detect(f.image), f.timestamp) for f in video.frames()]

    def track(dets):
        tracker = CubeTracker()
        cubes = [tracker.update(d) for d in dets]
        return [None if c is None else tuple(float(v) for v in c.box) for c in cubes]

    dets = [d for d, _ in found]
    return track(dets), track(dets[::-1])[::-1], [t for _, t in found]


class ClipVersions(Dataset):
    """Item: every frame's crop stack of one clip in one version, in playing order.

    A job is (clip, boxes, times, crop transform, seed or None, speed, backwards, from, to)."""

    def __init__(self, jobs, size, margin, offsets):
        self.jobs, self.size, self.margin, self.offsets = jobs, size, margin, offsets

    def __len__(self):
        return len(self.jobs)

    def __getitem__(self, j):
        clip, boxes, clock, k, seed, speed, backwards, start, end = self.jobs[j]
        rng = np.random.default_rng([seed if seed is not None else 0, len(clip)])
        scale, shift = np.exp(rng.uniform(-0.12, 0.12)), rng.uniform(-0.05, 0.05, 2)
        light, noise = int(rng.integers(2**32)), np.random.default_rng(rng.integers(2**32))
        order, stamps = playback(clock, speed, backwards)
        squares, box = {}, None
        for i, t in zip(order, stamps, strict=True):
            box = boxes[i] or box  # cube lost for a moment: look in the same place
            if box is None or not start <= clock[i] <= end:
                continue
            cx, cy, side = square_around(box, self.margin)
            if seed is not None:
                side *= scale * np.exp(noise.normal(0, 0.01))
                cx, cy = np.array([cx, cy]) + (shift + noise.normal(0, 0.004, 2)) * side
            # Frames to stack, newest first: "earlier" is later in the file when backwards.
            if speed != 1:  # the skipped frames are nearer to the wanted times
                sign = -1 if backwards else 1
                wanted = [clock[i] - sign * speed * off for off in self.offsets]
                stack = [int(np.abs(np.array(clock) - w).argmin()) for w in wanted]
            else:
                a = np.searchsorted(stamps, t - max(self.offsets) - 0.1)
                b = np.searchsorted(stamps, t, side="right")
                stack = [order[a + m] for m in history(stamps[a:b], t, self.offsets)]
            squares[i] = (cx, cy, side, stack)
        reach = max((max(abs(i - m) for m in q[3]) for i, q in squares.items()), default=0)
        recent: dict[int, np.ndarray] = {}
        crops, ready = {}, sorted(squares)
        with VideoFile(clip) as video:
            for frame in video.frames():
                recent[frame.index] = frame.image
                recent.pop(frame.index - 2 * reach - 1, None)
                last = frame.index == len(clock) - 1
                while ready and (ready[0] + reach <= frame.index or last):
                    i = ready.pop(0)
                    cx, cy, side, stack = squares[i]
                    out = []
                    for m in stack:
                        im = d4_image(crop_square(recent[m], cx, cy, side, self.size), k)
                        if seed is not None:
                            im = photometric(im, np.random.default_rng(light), noise)
                        out.append(im)
                    crops[i] = np.concatenate(out, axis=2)
        used = [(i, t) for i, t in zip(order, stamps, strict=True) if i in crops]
        x = torch.from_numpy(np.stack([crops[i] for i, _ in used]))
        return j, x, np.array([t for _, t in used])


def one_thread(_) -> None:
    """A loader worker uses one core: the workers are the parallelism."""
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True, help="turn model .pt")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--raw", type=Path, default=Path("data/raw"))
    parser.add_argument("--sequences", type=Path, default=Path("data/synth/turns_v1"))
    parser.add_argument("--first-test-sequence", type=int, default=46)
    parser.add_argument("--versions", type=int, default=16)
    parser.add_argument("--sequence-versions", type=int, default=4)
    parser.add_argument("--reverse", type=int, default=0, help="versions played backwards")
    parser.add_argument("--fast", type=int, default=0, help="versions of slow drills at speed 2")
    parser.add_argument("--labelled", nargs="*", default=[], help="hand-labelled clips (names)")
    parser.add_argument("--still", nargs="*", default=[], help="no layer turns in these (names)")
    parser.add_argument("--still-versions", type=int, default=8)
    parser.add_argument("--free", nargs="*", default=[], help="clips to only look at (names)")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--relabel", action="store_true", help="only correct the drills' moves")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.relabel:
        relabel(args.out)
        return
    from mlcube.detection.learned import LearnedCubeDetector

    detector = LearnedCubeDetector("models/cube_det_v4.mlpackage")
    everywhere = (0.0, float("inf"))
    clips = []  # (clip, tokens, test, versions, kind, (from, to), speed, backwards)

    def add(clip, tokens, versions, kind, span=everywhere, reverse=args.reverse):
        clips.append((clip, tokens, False, versions, kind, span, 1, False))
        back = played_backwards(tokens)
        clips.append((clip, back, False, reverse, kind, span, 1, True))
        if clip.parent.name == "30fps":  # at twice the speed it would be a 15 fps camera's
            return
        if tokens and len(tokens) < SLOW * duration(clip, span):
            clips.append((clip, tokens, False, args.fast, kind, span, 2, False))
            clips.append((clip, back, False, args.fast, kind, span, 2, True))

    for c in sorted(args.raw.glob("*/drill_*.mp4")):
        if clip_name(c) in TEST:
            clips.append((c, drill_tokens(c), True, 1, "drill", everywhere, 1, False))
        elif clip_name(c) not in SKIP:
            add(c, drill_tokens(c), args.versions, "drill")
    for folder in find_sequences(args.sequences):
        test = int(folder.name.split("_")[-1]) >= args.first_test_sequence
        n, video = 1 if test else args.sequence_versions, load_sequence(folder).video
        clips.append((video, sequence_tokens(folder), test, n, "sequence", everywhere, 1, False))
    by_name = {c.stem: c for c in args.raw.glob("*/*.mp4")}
    for name in args.labelled:
        tokens, *span = labelled_tokens(by_name[name])
        add(by_name[name], tokens, args.versions, "drill", tuple(span))
    for name in args.still:
        add(by_name[name], [], args.still_versions, "still", reverse=0)
    for name in args.free:
        clips.append((by_name[name], [], True, 1, "free", everywhere, 1, False))

    model = TurnModel(args.model)
    net, jobs, meta, found = model._net, [], [], {}
    for c, (clip, tokens, test, versions, kind, span, speed, backwards) in enumerate(clips):
        tag = "_".join(["rev"] * backwards + [f"x{speed}"] * (speed != 1))
        stem = f"drill_{clip_name(clip)}" if clip.stem.startswith("drill_") else clip.stem
        name = stem + (f"~{tag}" if tag else "")
        if versions == 0 or (args.out / f"{name}.npz").exists():
            continue
        if clip not in found:
            found[clip] = find_boxes(clip, detector)
        boxes, boxes_back, clock = found[clip]
        rng = np.random.default_rng(c)
        ks = [0] if test else [v % 8 if versions >= 8 else int(rng.integers(8))
                               for v in range(versions)]  # fmt: skip
        for v, k in enumerate(ks):
            jobs.append((str(clip), boxes_back if backwards else boxes, clock, k,
                         None if test else 1000 * c + v, speed, backwards, *span))  # fmt: skip
            meta.append((clip, name, tokens, test, kind, k, v, len(ks)))
    print(f"{len(clips)} clips, {len(jobs)} versions to compute", flush=True)
    versions = ClipVersions(jobs, model.size, model.margin, model.offsets)
    loader = DataLoader(versions, batch_size=None, num_workers=args.workers, prefetch_factor=1,
                        worker_init_fn=one_thread)  # fmt: skip
    store: dict[str, dict] = {}
    for j, crops, stamps in loader:
        clip, name, tokens, test, kind, k, v, n = meta[j]
        rows = []
        with torch.no_grad():
            for i in range(0, len(crops), 128):
                inner = net.inner(to_tensor(crops[i : i + 128], model._device))
                rows.append(torch.cat([inner, net.fc[3:](inner)], 1).half().cpu().numpy())
        s = store.setdefault(name, {"x": [None] * n, "y": [None] * n, "k": [0] * n})
        s["x"][v], s["k"][v] = np.concatenate(rows), k
        s["y"][v] = d4_tokens(k)[np.array(tokens, int)]
        if all(x is not None for x in s["x"]):
            about = {"test": test, "kind": kind, "clip": str(clip), "model": str(args.model)}
            np.savez(args.out / f"{name}.npz", x=np.stack(s["x"]), y=np.stack(s["y"]),
                     k=np.array(s["k"]), times=stamps, **about)  # fmt: skip
            del store[name]
            print(f"{name}: {n} x {len(stamps)} frames, {len(tokens)} moves", flush=True)


if __name__ == "__main__":
    main()
