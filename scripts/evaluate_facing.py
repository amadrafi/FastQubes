"""Score how well the colours tell how the cube is held (``mlcube.moves.facing``), on the drills.

    python scripts/evaluate_facing.py                       # every drill clip
    python scripts/evaluate_facing.py data/raw/20261216/drill_y_00.mp4 --default-palette

Per clip, over the tracker's sightings (frames 0.12 s or more from any move): share with the
right ``up``, the right full hold, the right stickers on top (``up_logp``), the start hold, how
often the tilted view is reported, the worst ms per ``update``, and the rotations read right
before and after ``reconcile`` (moves from the sequence model on the cached features, as the
live reader would write them). Tuning and test clips (``TEST`` in ``cache_turn_features``) are
summed apart, with a calibration table (sightings binned by certainty).

Ground truth. A drill's moves are known, so the hold and the stickers are known at every moment
once the start is. The start hold is read off the frames (``START``); the start state is voted
from top-face readings of the classical ``FaceReader`` (another reader than the tracker's)
through the known moves. Move times come from forced alignment of the known moves with the
sequence model's output, then each move is put where the top face's colours change. Clips whose
readings stay inconsistent with their moves (performed otherwise than recorded) are listed with
their agreement but not summed. The corrections below were found from the colours: every one is
a 4-cycle of top-face states, or centre colours, that the sidecar's moves cannot produce.
"""

import argparse
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cache_turn_features import REPS, TEST, TILTED  # noqa: E402

from mlcube.capture.video import VideoFile  # noqa: E402
from mlcube.data.turn_sequences import load_drill  # noqa: E402
from mlcube.detection.cube import CubeDetection, CubeTracker  # noqa: E402
from mlcube.detection.face_reader import FaceReader  # noqa: E402
from mlcube.moves.facing import DEFAULT_PALETTE, FacingTracker, reconcile  # noqa: E402
from mlcube.moves.hold import Hold  # noqa: E402
from mlcube.moves.metrics import align  # noqa: E402
from mlcube.moves.notation import Move, parse_sequence  # noqa: E402
from mlcube.moves.sequence import JOIN, SequenceModel, align_tokens, join_doubles, read_out  # noqa: E402
from mlcube.moves.tokens import move_of, token_of  # noqa: E402
from mlcube.moves.turns import TimedMove  # noqa: E402
from mlcube.moves.view import SolverView  # noqa: E402
from mlcube.state.cube import FACES, SOLVED, apply_move, apply_sequence  # noqa: E402

SOLVED_START = {"fat_antisune_00", "fat_left_00", "fat_sexy_00", "fat_sune_00", "oll_h_00",
                "oll_line_00", "s_comm_00", "s_u_00", "uw_comm_00", "x_sexy_00"}  # fmt: skip
# Recorded before y_00, whose six y (a y2) end in x_00's hold: yellow up, orange towards the solver.
BEFORE_Y = {"sexy_00", "sexy_01", "sexy_02", "sledge_00", "sledge_01", "antisune_00",
            "tperm_00", "jperm_00", "hperm_00", "uaperm_00", "y_00"}  # fmt: skip
SEVEN = {"B_00", "Lp_00", "R2_00", "Mp_00"}  # seven reps, not six (top-face 4-cycles say so)
MIN_AGREEMENT = 0.9  # vote agreement below this: the clip was not performed as recorded
UP = np.arange(9)[::-1]  # overhead: the top's facelets are the camera reading turned 180 degrees


def start_hold(name: str) -> Hold:
    return Hold("D", "B") if name in SOLVED_START else Hold("D", "L" if name in BEFORE_Y else "R")


def true_moves(clip: Path) -> list[Move]:
    drill, name = load_drill(clip), clip.stem.removeprefix("drill_")
    one = parse_sequence(drill.alg)
    if name == "x_sexy_00":  # x' first, x at the end: green came on top
        one = [m.inverse() if m.base == "x" else m for m in one]
    return one * (7 if name in SEVEN else REPS.get(name, drill.reps))


class Truth:
    """Hold and held stickers of one clip at any time."""

    def __init__(self, name, moves, times, state, agreement):
        self.name, self.moves, self.times = name, moves, list(times)
        self.state, self.agreement, self.hold0 = state, agreement, start_hold(name)

    def done(self, t: float) -> int:
        return int((np.array(self.times) < t).sum())

    def hold(self, t: float) -> Hold:
        h = self.hold0
        for m in self.moves[: self.done(t)]:
            h = h.turned(m)
        return h

    def held(self, t: float) -> str:
        s = self.hold0.orient(self.state)
        for m in self.moves[: self.done(t)]:
            s = apply_move(s, m)
        return s

    def near(self, t: float) -> float:
        return min([abs(x - t) for x in self.times] + [np.inf])


def held_index(hold: Hold, moves) -> np.ndarray:
    """Held position i shows facelet ``out[i]`` of the start state (scan frame)."""
    s = apply_sequence("".join(chr(256 + i) for i in range(54)), hold.rotations)
    for m in moves:
        s = apply_move(s, m)
    return np.array([ord(c) - 256 for c in s])


def labels(readings, palette):
    out = []
    for t, lab, good in readings:
        d = np.linalg.norm(lab[:, None] - palette[None], axis=2)
        lab_ = d.argmin(1)
        lab_[(d.min(1) > 25) | ~good] = -1
        if (lab_ >= 0).sum() >= 6:
            out.append((t, lab_))
    return out


def build_truth(name, moves, times, readings, rounds=3) -> Truth:
    """Vote the start state and move times from the top-face readings."""
    hold, n = start_hold(name), len(moves)
    idx = [held_index(hold, moves[:c]) for c in range(n + 1)]
    for r in range(rounds + 1):
        votes, mids = np.zeros((54, 6)), np.array(times)
        for t, lab in readings:
            if n and np.min(np.abs(mids - t)) < 0.08:
                continue
            k = idx[int((mids < t).sum())]
            if lab[4] >= 0 and k[UP[4]] == 9 * lab[4] + 4:  # the top, not a tilted B side
                for c, i in zip(lab, k[UP], strict=True):
                    if c >= 0:
                        votes[i, c] += 1
        state = [FACES[v.argmax()] if v.sum() >= 2 else "?" for v in votes]
        for f in range(6):
            state[9 * f + 4] = FACES[f]
        if r == rounds or not n:
            break
        times = refine(moves, times, readings, state, idx)
    seen = votes.sum(1)
    agreement = votes.max(1)[seen > 0].sum() / max(seen.sum(), 1)
    state = "".join(state)
    if name in SOLVED_START:
        back = parse_sequence(hold.rotations)[::-1]
        state = apply_sequence(hold.orient(SOLVED), [m.inverse() for m in back])
    return Truth(name, moves, times, state, agreement)


def refine(moves, times, readings, state, idx, sigma=0.35):
    """How many moves are done at each reading: a monotone path that fits the colours, near
    the aligned times. Each move goes between its last reading before and first after."""
    from scipy.stats import norm

    n, st = len(moves), np.array([FACES.find(c) for c in state])
    cost = np.zeros((len(readings), n + 1))
    for j, (t, lab) in enumerate(readings):
        done = norm.cdf((t - np.array(times)) / sigma)
        prior = [np.prod(done[:c]) * (1 - (done[c] if c < n else 0)) for c in range(n + 1)]
        cost[j] = -np.log(np.array(prior) + 1e-4)
        for c in range(n + 1):
            truth = st[idx[c][UP]]
            ok = (lab >= 0) & (truth >= 0)
            wrong = (lab[ok] != truth[ok]).sum() + 3 * (lab[4] >= 0 and lab[4] != truth[4])
            cost[j, c] += 2.5 * min(wrong, 8)
    acc, back = cost[0].copy(), np.zeros(cost.shape, int)
    for j in range(1, len(readings)):
        back[j] = [int(np.argmin(acc[: c + 1])) for c in range(n + 1)]
        acc = acc[back[j]] + cost[j]
    c, path = int(np.argmin(acc)), []
    for j in range(len(readings) - 1, -1, -1):
        path.append(c)
        c = back[j, c]
    path, ts, new = np.array(path[::-1]), np.array([t for t, _ in readings]), list(times)
    for k in range(n):
        a = ts[path <= k].max() if (path <= k).any() else -np.inf
        b = ts[path > k].min() if (path > k).any() else np.inf
        if a < b:
            new[k] = float(min(max(times[k], a + 0.02), b - 0.02))
    return new


def run_clip(clip, detector, reader):
    """One pass over the clip: boxes, classical top readings (truth) and the tracker."""
    name = clip.stem.removeprefix("drill_")
    cubes, frames_t, readings = [], [], []
    tracker = CubeTracker()
    with VideoFile(clip) as video:
        for frame in video.frames():
            cube = tracker.update(detector.detect(frame.image))
            cubes.append(None if cube is None else cube.box)
            frames_t.append(frame.timestamp)
            if cube is not None and frame.index % 4 == 0:
                r = reader.read(frame.image, cube, frame.timestamp)
                if r is not None:
                    readings.append((frame.timestamp, r.lab, r.good))
    return name, cubes, np.array(frames_t), readings


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clips", type=Path, nargs="*", help="default: every drill clip")
    parser.add_argument("--detector", type=Path, default=Path("models/cube_det_v3.mlpackage"))
    parser.add_argument("--sequence-model", type=Path, default=Path("models/seq_v3.pt"))
    parser.add_argument("--features", type=Path, default=Path("data/annotated/seq_v2"))
    parser.add_argument("--default-palette", action="store_true",
                        help="no scan palette: the tracker's defaults")  # fmt: skip
    args = parser.parse_args()
    from mlcube.detection.learned import LearnedCubeDetector

    clips = args.clips or sorted(Path("data/raw/20261216").glob("drill_*.mp4"))
    detector, reader = LearnedCubeDetector(args.detector), FaceReader()
    sequence = SequenceModel(args.sequence_model)
    passes = [run_clip(c, detector, reader) for c in clips]
    # Sticker colours in this light, from the tuning clips' readings (what a scan would measure).
    cells = [lab[good] for name, _, _, rs in passes if name not in TEST for _, lab, good in rs]
    palette = DEFAULT_PALETTE.copy()
    if cells:
        cells = np.vstack(cells)
        for _ in range(20):
            nearest = np.linalg.norm(cells[:, None] - palette[None], axis=2).argmin(1)
            for k in range(6):
                if (nearest == k).sum() >= 20:
                    palette[k] = np.median(cells[nearest == k], 0)
    sums, calibration = defaultdict(lambda: defaultdict(float)), defaultdict(list)
    for clip, (name, boxes, _, rs) in zip(clips, passes, strict=True):
        moves = true_moves(clip)
        view = SolverView("facing" if name in TILTED else "overhead")
        feats = np.load(args.features / f"{clip.stem}.npz")
        probs = sequence.probabilities(feats["x"][0].astype(np.float32))
        heard = align_tokens(probs, [token_of(m, view) for m in moves])
        times = [float(feats["times"][(h.first + h.last) // 2]) for h in heard]
        truth = build_truth(name, moves, times, labels(rs, palette))
        # The tracker, frame by frame as in the app (boxes as the tracker saw them).
        tracker = FacingTracker(truth.state, SolverView("overhead"),
                                None if args.default_palette else palette)  # fmt: skip
        spent, tilts = [], []
        with VideoFile(clip) as video:
            for frame in video.frames():
                box = boxes[frame.index]
                cube = None if box is None else CubeDetection(box, None, 1.0)
                t0 = time.perf_counter()
                seen = tracker.update(frame.image, cube, frame.timestamp)
                spent.append(1000 * (time.perf_counter() - t0))
                if seen is not None:
                    tilts.append(tracker.tilted > 0.5)
        # Moves as the live reader writes them, then fitted to the colours.
        out = join_doubles(read_out(probs), JOIN)
        ft = feats["times"]
        read = [TimedMove(move_of(h.token, SolverView("overhead")), float(ft[h.first]) - 0.03,
                          float(ft[h.last]) + 0.03) for h in out]  # fmt: skip
        first = tracker.start_hold(before=read[0].start if read else None)
        fixed = reconcile(read, tracker.sightings, first[0] if first else truth.hold0)
        rot = rotation_scores(read, fixed, truth)
        s = [x for x in tracker.sightings if truth.near(x.time) > 0.12]
        up = np.mean([x.hold.up == truth.hold(x.time).up for x in s]) if s else np.nan
        full = np.mean([x.hold == truth.hold(x.time) for x in s]) if s else np.nan
        right = total = 0
        for x in s:
            if x.up_logp is not None:
                top = np.array([FACES.find(c) for c in truth.held(x.time)[:9]])
                k = top >= 0
                right += int((x.up_logp.argmax(1)[k] == top[k]).sum())
                total += int(k.sum())
        tilted = float(np.mean(tilts)) if tilts else 0.0  # sightings in the tilted view
        group = "test" if name in TEST else "tune"
        scored = truth.agreement >= MIN_AGREEMENT
        start_ok = first is not None and first[0] == truth.hold0
        print(f"{name:16s} {group} {'' if scored else '(not scored) '}agree {truth.agreement:.2f} "
              f"n={len(s):3d} up {up:.2f} hold {full:.2f} top {right / max(total, 1):.2f} "
              f"start {first[0] if first else '-'}={truth.hold0} p={first[1] if first else 0:.2f} "
              f"tilted {tilted:.2f} ms max {max(spent):.1f} | rotations {rot['true']}: read "
              f"{rot['read']} right, {rot['read_inv']} invented -> reconciled {rot['fixed']} "
              f"right, {rot['fixed_inv']} invented; moves {rot['acc_read']:.2f} -> "
              f"{rot['acc_fixed']:.2f}", flush=True)  # fmt: skip
        if not scored:
            continue
        g = sums[group]
        for key, v in [("clips", 1), ("n", len(s)), ("up", up * len(s)), ("hold", full * len(s)),
                       ("top", right), ("top_n", total), ("start", start_ok),
                       ("ms", max(spent)), ("rot", rot["true"]), ("read", rot["read"]),
                       ("read_inv", rot["read_inv"]), ("fixed", rot["fixed"]),
                       ("fixed_inv", rot["fixed_inv"]), ("acc_read", rot["acc_read"]),
                       ("acc_fixed", rot["acc_fixed"])]:  # fmt: skip
            g[key] = max(g[key], v) if key == "ms" else g[key] + v
        calibration[group] += [(x.certainty, x.hold == truth.hold(x.time)) for x in s]
    for group in ("tune", "test"):
        g = sums[group]
        if not g:
            continue
        n, k = g["n"], g["clips"]
        print(f"\n{group}: {int(k)} clips, {int(n)} sightings: up {g['up'] / n:.3f}, "
              f"hold {g['hold'] / n:.3f}, top stickers {g['top'] / max(g['top_n'], 1):.3f}, "
              f"start hold {int(g['start'])}/{int(k)}, worst {g['ms']:.1f} ms a call; rotations "
              f"{int(g['rot'])}: {int(g['read'])} right ({int(g['read_inv'])} invented) -> "
              f"{int(g['fixed'])} ({int(g['fixed_inv'])}); moves right "
              f"{g['acc_read'] / k:.3f} -> {g['acc_fixed'] / k:.3f} (mean over clips)")  # fmt: skip
        c = np.array(calibration[group], float)
        for lo, hi in [(0, 0.3), (0.3, 0.5), (0.5, 0.7), (0.7, 0.9), (0.9, 0.98), (0.98, 1.01)]:
            k = (c[:, 0] >= lo) & (c[:, 0] < hi)
            if k.any():
                print(f"  certainty {lo:.2f}-{min(hi, 1):.2f}: {k.sum():4d} sightings, "
                      f"{c[k, 1].mean():.2f} right")  # fmt: skip


def rotation_scores(read, fixed, truth) -> dict:
    true = [TimedMove(m, t - 0.05, t + 0.05) for m, t in zip(truth.moves, truth.times, strict=True)]

    def score(moves):
        a = align([m.move for m in moves], [m.move for m in true])
        right = sum(1 for x, y in a.ops if x is not None and y is not None
                    and true[y].move.is_rotation and moves[x].move == true[y].move)  # fmt: skip
        invented = sum(1 for x, y in a.ops if x is not None and moves[x].move.is_rotation
                       and (y is None or moves[x].move != true[y].move))  # fmt: skip
        return right, invented, a.accuracy

    r, f = score(read), score(fixed)
    return {"true": sum(m.is_rotation for m in truth.moves), "read": r[0], "read_inv": r[1],
            "fixed": f[0], "fixed_inv": f[1], "acc_read": r[2], "acc_fixed": f[2]}  # fmt: skip


if __name__ == "__main__":
    main()
