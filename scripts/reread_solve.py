"""Read saved solves again from their videos (``mlcube.moves.offline``), or measure that on drills.

    python scripts/reread_solve.py runs/solves/solve_20261219_234706.json    # -> <stem>.video.npz
    python scripts/reread_solve.py copies/*.json --tta 8 --out traces/
    python scripts/reread_solve.py --drills --tta 1 8 --traces traces/ --out drills.json
    python scripts/reread_solve.py --drills data/raw/20261216/drill_sexy_02.mp4 --tta 8

Solves: each record's video is read again and the trace saved next to the record (or in --out).
Printed: frames read and ms a frame, moves read again (``reader.read_trace``) against those
read live, sightings a second, stickers per sighting on the top and the side, still moments (at
least 0.1 s of still frames in a row) and the longest stretch of the solve without a sighting.

Drills (default: every ``data/raw/*/drill_*.mp4``): moves right for each --tta, scored as
``evaluate_drills.py`` scores moves read again. Stickers are scored against the truth of
``evaluate_facing.py``: the start state voted from the classical face reader's top readings
through the known moves, the move times from the known moves aligned to the probabilities. On
sightings 0.15 s or more from a move: top and side stickers right, a calibration table and the
hold; the live tracker (12 sightings a second, top only) is scored the same way. Tuning clips and
test clips (``TEST``) are summed apart; clips performed otherwise than recorded (agreement below
``MIN_AGREEMENT``) are listed but not summed. --traces saves each clip's trace (largest --tta).
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from cache_turn_features import TEST, TILTED, drill_moves  # noqa: E402
from evaluate_facing import MIN_AGREEMENT, build_truth, labels, true_moves  # noqa: E402

from mlcube.analytics.solve import SolveRecord  # noqa: E402
from mlcube.analytics.trace import SolveTrace  # noqa: E402
from mlcube.capture.video import VideoFile  # noqa: E402
from mlcube.data.turn_sequences import load_drill  # noqa: E402
from mlcube.detection.cube import CubeDetection  # noqa: E402
from mlcube.detection.face_reader import FaceReader  # noqa: E402
from mlcube.moves.facing import DEFAULT_PALETTE, FacingTracker, look  # noqa: E402
from mlcube.moves.metrics import align  # noqa: E402
from mlcube.moves.offline import OfflineReader, VideoPass, reread  # noqa: E402
from mlcube.moves.reader import read_trace  # noqa: E402
from mlcube.moves.sequence import align_tokens  # noqa: E402
from mlcube.moves.tokens import token_of  # noqa: E402
from mlcube.moves.view import SolverView  # noqa: E402
from mlcube.state.cube import FACES  # noqa: E402

BINS = (0.0, 0.5, 0.7, 0.9, 0.98, 1.01)
FAR = 0.15  # seconds from any move for a sighting to be scored


def still_moments(times: np.ndarray, frame: float = 1 / 60, least: int = 6) -> list[tuple]:
    """(start, end) of runs of at least ``least`` sightings on consecutive frames."""
    runs, first = [], 0
    for i in range(1, len(times) + 1):
        if i == len(times) or times[i] - times[i - 1] > 1.5 * frame:
            if i - first >= least:
                runs.append((float(times[first]), float(times[i - 1])))
            first = i
    return runs


def solves(args, reader: OfflineReader) -> None:
    for path in args.records:
        record = SolveRecord.load(path)
        started = time.perf_counter()
        trace = reread(record, path.parent, args.tta[-1], reader)
        spent = time.perf_counter() - started
        out = (args.out or path.parent) / f"{path.stem}.video.npz"
        out.parent.mkdir(parents=True, exist_ok=True)
        trace.save(out)
        view = SolverView(record.view or "overhead")
        moves = read_trace(trace, view)
        t0 = record.start if record.start is not None else trace.times[0]
        t1 = record.end if record.end is not None else trace.times[-1]
        s = [x for x in trace.sightings if t0 <= x.time <= t1]
        rows = [np.isfinite(x.facelets[:, 0]) for x in s if x.facelets is not None]
        top = np.mean([r[:9].sum() for r in rows]) if rows else 0.0
        side = np.mean([r[9:].sum() for r in rows]) if rows else 0.0
        stamps = np.array([t0, *[x.time for x in s], t1])
        runs = still_moments(np.array([x.time for x in s]))
        print(f"{path.stem}: {len(trace.times)} frames in {spent:.0f} s "
              f"({1000 * spent / max(len(trace.times), 1):.1f} ms a frame) -> {out}")  # fmt: skip
        print(f"  moves: {len(moves)} read again, {len(record.moves)} read live")
        print(f"  timer start to stop ({t1 - t0:.1f} s): {len(s) / (t1 - t0):.1f} sightings a "
              f"second, {len(rows)} with stickers: {top:.1f} on top and {side:.1f} on the side "
              f"each; {len(runs)} still moments, longest without a sighting "
              f"{np.diff(stamps).max():.2f} s")  # fmt: skip


# ------------------------------------------------------------------------------ drills
def classical(clip: Path, scan: VideoPass, every: int = 4) -> tuple[list, list]:
    """Top readings of the classical face reader (for the truth) on every ``every``-th frame, and
    what the live tracker would look at (12 frames a second), with the boxes of ``scan``."""
    reader, readings, looks = FaceReader(), [], []
    live = FacingTracker(None, SolverView("overhead"))
    rows = {round(float(t), 6): i for i, t in enumerate(scan.times)}
    after = -np.inf
    with VideoFile(clip) as video:
        for frame in video.frames():
            i = rows.get(round(frame.timestamp, 6))
            if i is None:
                continue
            cube = CubeDetection(tuple(int(v) for v in scan.boxes[i]), None, 1.0)
            if frame.timestamp >= after:  # as ``FacingTracker.update``
                after = frame.timestamp + live.period
                looks.append((frame.timestamp, look(frame.image, cube, live.reader)))
            if frame.index % every == 0:
                r = reader.read(frame.image, cube, frame.timestamp)
                if r is not None:
                    readings.append((frame.timestamp, r.lab, r.good))
    return readings, looks


def score_stickers(sightings, truth, sums: dict, calibration: dict, group: str, live=False):
    for s in sightings:
        if truth.near(s.time) < FAR:
            continue
        held = np.array([FACES.find(c) for c in truth.held(s.time)])
        sums["sightings"] += 1
        sums["hold"] += s.hold == truth.hold(s.time)
        if live:
            if s.up_logp is None:
                continue
            logp = np.full((54, 6), np.nan)
            logp[:9] = s.up_logp
        elif s.facelets is None:
            continue
        else:
            logp = s.facelets
        for region, idx in (("top", np.arange(9)), ("side", np.arange(9, 54))):
            k = idx[np.isfinite(logp[idx, 0]) & (held[idx] >= 0)]
            right = logp[k].argmax(1) == held[k]
            sums[f"{region}_n"] += len(k)
            sums[f"{region}_right"] += int(right.sum())
            sums[f"{region}_nll"] += float(-logp[k, held[k]].sum())
            calibration[(group, region)] += list(zip(np.exp(logp[k].max(1)), right, strict=True))


def drills(args, reader: OfflineReader) -> None:
    clips = args.clips or sorted(Path("data/raw").glob("*/drill_*.mp4"))
    ttas = sorted(set(args.tta))
    moves = defaultdict(lambda: defaultdict(lambda: [0, 0]))  # group -> tta -> errors, moves
    stickers = defaultdict(lambda: defaultdict(float))  # (group, who) -> sums
    calibration = defaultdict(list)
    spent = frames = 0.0
    result = {"clips": {}}
    for clip in clips:
        name = clip.stem.removeprefix("drill_")
        group = "test" if name in TEST else "tune"
        drill = load_drill(clip)
        facing = FacingTracker(None, SolverView("overhead"), None, facelets=True)
        scan = reader.scan(clip, 0.0, max(ttas), facing)
        spent, frames = spent + scan.seconds, frames + scan.frames
        view, truth_moves, row = SolverView(drill.view), drill_moves(clip), {}
        for tta in ttas:
            part = VideoPass(scan.times, scan.segments, scan.features[:, :tta], scan.ks[:tta],
                             scan.motion, scan.looks)  # fmt: skip
            probs = reader.probabilities(part, args.mode)
            a = align([m.move for m in read_trace(SolveTrace(scan.times, probs), view)],
                      truth_moves)  # fmt: skip
            moves[group][tta][0] += a.errors
            moves[group][tta][1] += a.n_truth
            row[f"tta{tta}"] = a.accuracy
        # The truth of evaluate_facing, timed by the best probabilities.
        known = true_moves(clip)
        tview = SolverView("facing" if name in TILTED else "overhead")
        heard = align_tokens(probs, [token_of(m, tview) for m in known])
        times = [float(scan.times[(h.first + h.last) // 2]) for h in heard]
        readings, live_looks = classical(clip, scan)
        truth = build_truth(name, known, times, labels(readings, DEFAULT_PALETTE))
        facing = FacingTracker(truth.state, SolverView("overhead"), None, facelets=True)
        trace = reader.trace(scan, facing, args.mode)
        if args.traces:
            args.traces.mkdir(parents=True, exist_ok=True)
            trace.save(args.traces / f"{clip.stem}.npz")
        live = FacingTracker(truth.state, SolverView("overhead"))
        live_sightings = [live.judge(x, t) for t, x in live_looks if x is not None]
        scored = truth.agreement >= MIN_AGREEMENT
        if scored:
            score_stickers(trace.sightings, truth, stickers[(group, "video")], calibration, group)
            score_stickers(live_sightings, truth, stickers[(group, "live")], defaultdict(list),
                           group, live=True)  # fmt: skip
        seconds = float(np.ptp(scan.times)) if len(scan.times) else 0.0
        row.update(moves=len(truth_moves), agreement=round(truth.agreement, 3),
                   sightings_per_s=len(trace.sightings) / max(seconds, 1e-9))  # fmt: skip
        result["clips"][name] = row
        accs = " ".join(f"tta{t} {row[f'tta{t}']:.0%}" for t in ttas)
        print(f"{name:16s} {group} {len(truth_moves):2d} moves: {accs} | "
              f"{row['sightings_per_s']:.0f} sightings/s, agree {truth.agreement:.2f}"
              f"{'' if scored else ' (stickers not scored)'}", flush=True)  # fmt: skip
    print(f"\nreading: {1000 * spent / max(frames, 1):.1f} ms a frame (tta {max(ttas)})")
    result["ms_per_frame"] = 1000 * spent / max(frames, 1)
    for group in ("tune", "test"):
        if group not in moves:
            continue
        line = {t: 1 - e / n for t, (e, n) in moves[group].items()}
        result[f"moves_{group}"] = line
        n = moves[group][ttas[0]][1]
        print(f"{group}: moves right " + ", ".join(f"tta {t}: {v:.1%}" for t, v in line.items())
              + f" (of {n})")  # fmt: skip
        for who in ("live", "video"):
            g = stickers[(group, who)]
            if not g:
                continue
            text = [f"hold {g['hold'] / max(g['sightings'], 1):.3f}"]
            for region in ("top", "side"):
                if g[f"{region}_n"]:
                    text.append(f"{region} {g[f'{region}_right'] / g[f'{region}_n']:.3f} of "
                                f"{int(g[f'{region}_n'])} (nll "
                                f"{g[f'{region}_nll'] / g[f'{region}_n']:.3f})")  # fmt: skip
            result[f"stickers_{group}_{who}"] = dict(g)
            print(f"  {who} ({int(g['sightings'])} sightings): " + ", ".join(text))
        for region in ("top", "side"):
            c = np.array(calibration[(group, region)], float).reshape(-1, 2)
            cells = []
            for lo, hi in zip(BINS, BINS[1:], strict=False):
                k = (c[:, 0] >= lo) & (c[:, 0] < hi)
                if k.any():
                    cells.append(f"{lo:.2f}-{min(hi, 1):.2f}: {int(k.sum())} at "
                                 f"{c[k, 0].mean():.3f}, {c[k, 1].mean():.3f} right")  # fmt: skip
            print(f"  calibration {region}: " + "; ".join(cells))
    if args.out:
        args.out.write_text(json.dumps(result, indent=1, default=float))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path, nargs="*", help="solve records (.json)")
    parser.add_argument("--tta", type=int, nargs="+", default=[8],
                        help="versions of each crop; --drills scores each")  # fmt: skip
    parser.add_argument("--mode", help="how versions combine: log or mean (default: the reader's)")
    parser.add_argument("--out", type=Path, help="solves: folder for traces; drills: results")
    parser.add_argument("--drills", action="store_true", help="measure on drill clips")
    parser.add_argument("--clips", type=Path, nargs="*", default=[], help="--drills: these")
    parser.add_argument("--traces", type=Path, help="--drills: save each clip's trace here")
    args = parser.parse_args()
    reader = OfflineReader()
    if args.drills:
        args.clips = args.clips or [p for p in args.records if p.suffix == ".mp4"]
        drills(args, reader)
    else:
        solves(args, reader)


if __name__ == "__main__":
    main()
