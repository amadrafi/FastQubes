"""Heal saved solves (``mlcube.moves.heal``): the moves as heard against the moves that really
solve the cube, with every change marked, and whether the healing is verified.

    python scripts/heal_solve.py runs/solves                       # every solve in the folder
    python scripts/heal_solve.py runs/solves/solve_x.json --write  # store the healing in the file
    python scripts/heal_solve.py runs/solves --verify              # check the stored healed moves
    python scripts/heal_solve.py --simulate 40 --errors 0.2 0.35 0.5 --sightings   # measure
    python scripts/heal_solve.py --drills --traces <folder>        # drill clips of known moves
    python scripts/heal_solve.py runs/solves --learn               # the solver's own algorithms
    python scripts/heal_solve.py --fit rows.jsonl ...              # calibrate verification

Changes are marked in the healed line: ``[U'>U]`` changed, ``+R`` added, ``-L`` removed. Files
are only written with ``--write``. A solve's trace read again from its video (``<stem>.video.npz``)
is used when it exists, else the live trace (``<stem>.npz``).

``--simulate`` makes CFOP solves (``data.cfop``), reads them with the real reader's kinds of
mistakes (``fake_trace``, or ``misread`` with ``--moves-only``) and real-like colour sightings
(``--sightings``; ``--strip`` adds the side strip), and reports how many moves are right before and
after healing, how often the whole solve is exactly right (``heal.spelling``), how many are
verified, and how many verified ones are wrong: that must be none. ``--drills`` does the same on
drill clips whose moves are known: traces in ``--traces`` named ``<clip>.npz`` or
``drill_<clip>.npz``, start state, hold and true moves from ``--truth`` (``<clip>.json`` with
``start``, ``moves``, ``target``, ``test``, and ``partial``: the start with ``?`` for stickers
nobody saw, which then count neither way). Only ``--test`` clips are for final numbers.

Both write every case with ``--out`` (rivals included); ``--fit`` reads such rows and calibrates
verification (``Settings.trace_scale``, ``colour_scale``, ``risk``) with folds over clips and
solves, reporting what held-out folds verify and how many of those are wrong.

``--learn`` reads the healed solves of a folder and writes ``algorithms.json`` there: the
solver's own last-layer algorithms (``heal.learn_algorithms``), which healing the folder's solves
then offers (``Settings.learned``).
"""

import argparse
import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.data.cfop import fake_sightings, fake_trace, misread, simulate_solve
from mlcube.moves.heal import (
    Healing,
    Settings,
    heal,
    learn_algorithms,
    learned_algorithms,
    spelling,
    verify,
)
from mlcube.moves.hold import Hold
from mlcube.moves.metrics import align
from mlcube.moves.notation import Move
from mlcube.moves.sequence import JOIN, join_doubles, read_out
from mlcube.moves.tokens import move_of
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import SolverView
from mlcube.ui.healer import covers, patched

# Drill clips whose true moves are in doubt: another number of reps than labelled, done another
# way, or labels that disagree with the colours seen (moves.facing). Left out of measurements.
DOUBTFUL = {"B_00", "Lp_00", "R2_00", "Mp_00", "x_sexy_00", "hperm_00", "jperm_00", "uaperm_00",
            "sexy_00", "sexy_03"}  # fmt: skip


def marked(healing: Healing) -> str:
    out = []
    for c in healing.changes:
        out.append({"kept": c.move, "changed": f"[{c.heard}>{c.move}]", "added": f"+{c.move}",
                    "removed": f"-{c.heard}"}[c.kind])  # fmt: skip
    return " ".join(out)


def show(name: str, record: SolveRecord, healing: Healing | None) -> None:
    heard = " ".join(str(m.move) for m in record.moves)
    print(f"\n{name}: {len(record.moves)} moves heard over {record.move_time:.1f} s, "
          f"view {record.view}, hold {record.hold or 'unknown'}")  # fmt: skip
    print(f"  heard : {heard}")
    if healing is None:
        print("  nothing to heal (no start state, or the cube was not solved)")
        return
    if healing.solves:
        print(f"  healed: {marked(healing)}")
    v = {k: healing.verification.get(k) for k in ("risk", "margin", "contradictions", "clear",
                                                  "checkpoints", "short", "crowded")}  # fmt: skip
    print(f"  {healing.status}: {healing.note} | start hold {healing.hold} | {v} | "
          f"{healing.stats.get('seconds')} s")  # fmt: skip


def trace_of(path: Path, record: SolveRecord) -> SolveTrace | None:
    """The trace read again from the video if there is one that spans the solve without holes
    (some saved videos lost frames, ``healer.covers``) or with few, filled from the live trace
    (``healer.patched``), else the live trace."""
    video = path.with_name(f"{path.stem}.video.npz")
    holed = None
    if video.exists():
        trace = SolveTrace.load(video)
        if covers(trace, record):
            return trace
        holed = trace
    live = path.parent / record.trace if record.trace else None
    if not (live and live.exists()):
        return None
    trace = SolveTrace.load(live)
    filled = patched(holed, trace, record) if holed is not None else None
    return filled if filled is not None else trace


def learn(folder: Path) -> None:
    """The solver's own last-layer algorithms from the folder's healed solves, written to
    ``algorithms.json`` there."""
    solves = []
    for f in sorted(folder.glob("solve_*.json")):
        record = SolveRecord.load(f)
        info = record.healing or {}
        status = info.get("status") or ("unsure" if info.get("solves") else None)
        if record.healed and status in ("verified", "unsure"):
            hold = info.get("hold") or (str(record.hold) if record.hold else None)
            solves.append((record, record.healed, hold, status == "verified"))
    found = learn_algorithms(solves)
    (folder / "algorithms.json").write_text(json.dumps(found, indent=1))
    print(
        f"{len(solves)} healed solves: {len(found['candidates'])} last-layer algorithms, "
        f"{len(found['learned'])} learned ({len(found['new'])} not in the tables) -> "
        f"{folder / 'algorithms.json'}"
    )
    for alg in found["learned"]:
        d = found["candidates"][alg]
        print(f"  {d['stage']} x{d['solves']}{'' if d['table'] else ' (new)'}: {alg}")


def heal_files(paths: list[Path], settings: Settings, write: bool, check: bool) -> None:
    files = [f for p in paths for f in (sorted(p.glob("solve_*.json")) if p.is_dir() else [p])]
    counts: dict[str, int] = {}
    for f in files:
        record = SolveRecord.load(f)
        trace = trace_of(f, record)
        if not settings.learned:
            settings = replace(settings, learned=learned_algorithms(f.parent))
        if check:
            if record.healed is None:
                print(f"{f.name}: no healed moves stored")
                continue
            print(f"{f.name}: {json.dumps(verify(record, trace, record.healed, settings))}")
            continue
        healing = heal(record, trace, settings)
        show(f.name, record, healing)
        status = healing.status if healing else "nothing"
        counts[status] = counts.get(status, 0) + 1
        if write and healing is not None:
            record.healed = healing.moves if healing.solves else None
            record.healing = healing.to_dict() | {"status": healing.status}
            if record.hold is None and healing.solves:  # the healed moves solve in this hold
                record.hold = Hold.parse(healing.hold)
            record.save(f)
            print(f"  written to {f}")
    if counts:
        print("\n" + ", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))


def score(rows: list[dict], label: str) -> None:
    """Moves right before and after, exactly right, verified and verified but wrong."""
    if not rows:
        return
    n = sum(r["n"] for r in rows)
    before = 1 - sum(r["heard_err"] for r in rows) / n
    after = 1 - sum(r["healed_err"] for r in rows) / n
    exact = np.mean([r["exact"] for r in rows])
    solved = np.mean([r["solves"] for r in rows])
    ver = [r for r in rows if r["verified"]]
    wrong = sum(not r["exact"] for r in ver)
    sec = np.array([r["seconds"] for r in rows])
    print(f"{label:<28} moves right {before:5.1%} -> {after:5.1%} | exact {exact:4.0%} | "
          f"solves {solved:4.0%} | verified {len(ver)}/{len(rows)}, of them wrong {wrong} | "
          f"seconds median {np.median(sec):.0f}, 90% {np.percentile(sec, 90):.0f}, "
          f"most {sec.max():.0f}", flush=True)  # fmt: skip


def run_case(record, trace, truth: list[TimedMove], settings, target=None, seen=None) -> dict:
    """One case of known moves healed: moves right before and after, exactness, verification,
    and every rival (search score behind, colours, reading, apart, is the truth) for ``--fit``."""
    t0 = time.perf_counter()
    healing = heal(record, trace, settings, target, seen)
    seconds = time.perf_counter() - t0
    plain = [m.move for m in truth]
    a0 = align([m.move for m in record.moves], plain)
    ok = healing is not None and healing.solves
    a1 = align([m.move for m in healing.moves], plain) if ok else a0
    v = healing.verification if healing else {}
    want = spelling(truth)
    truth_at = "best" if ok and spelling(healing.moves) == want else None
    rivals = []
    for x in healing.rivals if ok else []:
        if x.spelling == want:
            truth_at = "apart" if x.apart else "spelt"
        rivals.append([round(x.behind, 3), round(x.colour, 3), round(x.read, 3), int(x.apart),
                       int(x.spelling == want)])  # fmt: skip
    return {"n": len(truth), "heard_err": a0.errors, "healed_err": a1.errors,
            "exact": truth_at == "best", "solves": ok, "truth_at": truth_at,
            "verified": bool(healing and healing.verified), "seconds": seconds,
            "note": healing.note if healing else "", "margin": v.get("margin"),
            "risk": v.get("risk"), "contradictions": v.get("contradictions"),
            "clear": v.get("clear"), "short": len(v.get("short") or []),
            "crowded": len(v.get("crowded") or []), "rivals": rivals}  # fmt: skip


def heard_from(trace: SolveTrace, view: SolverView) -> list[TimedMove]:
    """What the live reader writes down from these probabilities."""
    t = trace.times
    return [TimedMove(move_of(h.token, view), t[h.first] - 0.03, t[h.last] + 0.03)
            for h in join_doubles(read_out(trace.probs), JOIN)]  # fmt: skip


def simulate(args, settings: Settings) -> None:
    view = SolverView("overhead")
    for errors in args.errors:
        rows, rng = [], np.random.default_rng(args.seed)
        for _ in range(args.simulate):
            solve = simulate_solve(rng)
            if args.moves_only:
                heard, trace = misread(solve.moves, errors, rng), None
            else:
                trace = fake_trace(solve.moves, errors, rng, view)
                heard = heard_from(trace, view)
                if args.sightings:
                    trace.sightings = (
                        fake_sightings(solve, rng, rate=30.0, strip=True, sticky=0.001,
                                       side=tuple(range(45, 54)))
                        if args.video else fake_sightings(solve, rng, strip=args.strip)
                    )  # fmt: skip
            record = SolveRecord(moves=heard, start_state=solve.start_state, hold=solve.hold,
                                 view="overhead", solved=True)  # fmt: skip
            rows.append(run_case(record, trace, solve.moves, settings))
            if args.verbose:
                print(rows[-1], flush=True)
            if args.out:
                with args.out.open("a") as f:
                    f.write(json.dumps({"kind": "sim", "seed": args.seed, "k": len(rows) - 1,
                                    "errors": errors, "sightings": args.sightings,
                                        "strip": args.strip, "moves_only": args.moves_only,
                                        **rows[-1]}) + "\n")  # fmt: skip
        label = f"{errors:.0%} {'moves only' if args.moves_only else 'trace'}"
        label += (" +video" if args.video else " +strip" if args.strip else " +sightings") \
            if args.sightings else ""  # fmt: skip
        score(rows, label)


def drills(args, settings: Settings) -> None:
    """Drill clips of known moves, healed towards where their true moves end."""
    view, rows = SolverView("overhead"), []
    settings = replace(settings, prior="algorithms")  # drills are not CFOP solves
    for info_file in sorted(args.truth.glob("*.json")):
        info = json.loads(info_file.read_text())
        name = info["clip"]
        if name in DOUBTFUL or (args.test and not info["test"]) or (not args.test and info["test"]):
            continue
        found = [p for p in (args.traces / f"{name}.npz", args.traces / f"drill_{name}.npz")
                 if p.exists()]  # fmt: skip
        if not found:
            continue
        trace = SolveTrace.load(found[0])
        if args.top:
            trace = replace(trace, sightings=[replace(x, facelets=None) for x in trace.sightings])
        truth = [TimedMove(Move.parse(m), t - 0.05, t + 0.05)
                 for m, t in zip(info["moves"], info["move_times"], strict=True)]  # fmt: skip
        record = SolveRecord(moves=heard_from(trace, view), start_state=info["start"],
                             view="overhead", solved=True)  # fmt: skip
        rows.append(run_case(record, trace, truth, settings, info["target"], info.get("partial")))
        r = rows[-1]
        if args.out:
            with args.out.open("a") as f:
                f.write(json.dumps({"kind": "drill", "clip": name, "test": info["test"],
                                    "src": trace.source, **r}) + "\n")  # fmt: skip
        print(f"{name:<18} {r['n']:3d} moves, {r['heard_err']:2d} errors heard, "
              f"{r['healed_err']:2d} after, exact {r['exact']}, verified {r['verified']} | "
              f"{r['note']}", flush=True)  # fmt: skip
    score(rows, f"{'test' if args.test else 'training'} drills ({trace.source if rows else ''})")


def calibrate_stickers(args) -> None:
    """``heal.STICKERS`` from training drills: for each still moment's sticker (known in the truth,
    no true move within 0.12 s), whether the colour read was right, by trace source, top or
    side, agreeing sightings and combined probability; each table made monotone. Also how often a
    whole still moment showed another state (``Settings.trust``), by sightings."""
    from mlcube.moves import heal as H
    from mlcube.moves.notation import Move as M
    from mlcube.state.cube import FACES, apply_move, apply_sequence

    view, s = SolverView("overhead"), Settings()
    k = np.zeros((2, 2, 4, 6))  # source, group, agree, sure: right
    n = np.zeros_like(k)
    whole = {}
    for info_file in sorted(args.truth.glob("*.json")):
        info = json.loads(info_file.read_text())
        name = info["clip"]
        if name in DOUBTFUL or info["test"]:
            continue
        rot = Hold.parse(info["hold"]).rotations
        states = [apply_sequence(info["start"], rot)]
        seen = [apply_sequence(info.get("partial", info["start"]), rot)]
        for m in info["moves"]:
            states.append(apply_move(states[-1], M.parse(m)))
            seen.append(apply_move(seen[-1], M.parse(m)))
        times = np.array(info["move_times"])
        for p in (args.traces / f"{name}.npz", args.traces / f"drill_{name}.npz"):
            if not p.exists():
                continue
            trace = SolveTrace.load(p)
            src = int(trace.source != "video")
            for point in H.checkpoints(trace, H.slots_from_trace(trace, view, s), s):
                if ((times > point.start - 0.12) & (times < point.end + 0.12)).any():
                    continue
                done = int((times < point.time).sum())
                read = point.logl[:, :6].argmax(1)
                agree = np.round(point.agree).astype(int)
                known = np.array([seen[done][f] != "?" for f in point.facelets])
                right = np.array([FACES[c] == states[done][f]
                                  for c, f in zip(read, point.facelets, strict=True)])  # fmt: skip
                a = np.searchsorted(H.AGREE_BINS, agree, "right") - 1
                b = np.searchsorted(H.SURE_BINS, point.combined + 1e-3, "right") - 1
                g = H._GROUP[point.facelets]  # noqa: SLF001
                np.add.at(k, (src, g[known], a[known], b[known]), right[known])
                np.add.at(n, (src, g[known], a[known], b[known]), 1)
                size = min(point.sightings, 6)
                w = whole.setdefault((src, size), [0, 0])
                w[0] += int((~right & known & (point.sure >= 0.8)).sum() >= 2)
                w[1] += 1

    def pav(y, w):  # the closest non-decreasing sequence, weighted
        blocks: list[list[float]] = []
        for v, c in zip(y, w, strict=True):
            blocks.append([v, c, 1])
            while len(blocks) > 1 and blocks[-2][0] > blocks[-1][0]:
                (a, wa, na), (b, wb, nb) = blocks.pop(), blocks.pop()
                blocks.append([(a * wa + b * wb) / (wa + wb), wa + wb, na + nb])
        return np.concatenate([[v] * m for v, _, m in blocks])

    for src in (0, 1):
        for g in (0, 1):
            q, w = (k[src, g] + 1) / (n[src, g] + 2), n[src, g] + 2
            for _ in range(20):  # monotone in both, weighted by counts
                q = np.array([pav(row, wr) for row, wr in zip(q, w, strict=True)])
                q = np.array([pav(c, wc) for c, wc in zip(q.T, w.T, strict=True)]).T
            print(f'("{("video", "live")[src]}", {g}):', np.round(q, 4).tolist(), "counts",
                  n[src, g].astype(int).tolist())  # fmt: skip
    for (src, size), (bad, total) in sorted(whole.items()):
        print(f"{('video', 'live')[src]}, {size} sightings: {bad}/{total} showed another state")


def _odds(rivals: np.ndarray, trace_scale: float, colour_scale: float) -> np.ndarray:
    """``heal.Rival.odds`` for rows (behind, colour, reading)."""
    return trace_scale * (rivals[:, 0] - rivals[:, 1]) + colour_scale * rivals[:, 1]


def fit(files: list[Path], folds: int = 5, safety: float = 0.5, cap: float = 1e-3) -> None:
    """Calibrate verification on rows of ``--out``: ``trace_scale`` and ``colour_scale`` by
    maximum likelihood of whether healing tracked the cube right, given the rivals' odds; the
    risk threshold as the smaller of ``cap`` and ``safety`` times the least risk of a training
    case that would have been verified wrongly. Folds over clips and solves; prints what the
    held-out folds verify, and how many of those are wrong (the states, or the spelling outside
    the stretches marked unsure)."""
    from scipy.optimize import minimize

    rows = [json.loads(line) for f in files for line in f.read_text().splitlines() if line]
    rows = [r for r in rows if r.get("solves") and "rivals" in r]
    for r in rows:
        r["group"] = r.get("clip") or f"sim{r.get('errors')}_{r.get('seed')}_{r.get('k')}"
        r["right"] = r["truth_at"] in ("best", "spelt")
        r["fine"] = not (r["contradictions"] or r["short"] or r["crowded"]) and r["clear"]
        x = np.array([v for v in r["rivals"]], float).reshape(-1, 5)
        r["apart"], r["spelt"] = x[x[:, 3] == 1, :3], x[x[:, 3] == 0]

    def risk(r, kt, kc):
        return float(np.exp(-_odds(r["apart"], kt, kc)).sum())

    def wrong(r, kt, kc, eps):
        """Verified would be wrong: the states, or a spelling not in a stretch marked unsure
        (the truth's spelling that close: at least ``eps`` chance)."""
        if not r["right"]:
            return True
        t = r["spelt"][r["spelt"][:, 4] == 1, :3]
        return not r["exact"] and not (len(t) and _odds(t, kt, kc)[0] < -np.log(eps))

    def calibrate(part):
        def nll(x):
            p = np.array([1 / (1 + risk(r, *np.exp(x))) for r in part]).clip(1e-9, 1 - 1e-9)
            y = np.array([r["right"] for r in part])
            return -(np.log(p[y]).sum() + np.log(1 - p[~y]).sum()) + 0.01 * (x**2).sum()

        kt, kc = np.exp(minimize(nll, np.log([0.5, 0.5]), method="Nelder-Mead").x)
        bad = [risk(r, kt, kc) for r in part if r["fine"] and wrong(r, kt, kc, cap)]
        return kt, kc, min([cap, *(safety * b for b in bad)])

    groups = sorted({r["group"] for r in rows})
    fold = {g: i % folds for i, g in enumerate(np.random.default_rng(0).permutation(groups))}
    total = {}
    for k in range(folds):
        kt, kc, eps = calibrate([r for r in rows if fold[r["group"]] != k])
        for r in (r for r in rows if fold[r["group"]] == k):
            kind = r.get("kind", "?") + (f" {r['src']}" if r.get("src") else "")
            t = total.setdefault(kind, [0, 0, 0, 0])
            ver = r["fine"] and risk(r, kt, kc) <= eps
            t[0] += 1
            t[1] += r["exact"]
            t[2] += ver
            t[3] += ver and wrong(r, kt, kc, eps)
        print(f"fold {k}: trace_scale {kt:.3f} colour_scale {kc:.3f} risk {eps:.2g}")
    for kind, (n, exact, ver, bad) in total.items():
        print(f"held out, {kind}: {n} cases, exact {exact}, verified {ver}, of them wrong {bad}")
    kt, kc, eps = calibrate(rows)
    print(f"all rows: trace_scale={kt:.3f} colour_scale={kc:.3f} risk={eps:.2g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="*", help="solve files or folders of them")
    parser.add_argument("--write", action="store_true", help="store the healing in the files")
    parser.add_argument("--verify", action="store_true", help="check the stored healed moves")
    parser.add_argument("--prior", default="cfop", choices=("cfop", "algorithms", "none"))
    parser.add_argument("--seconds", type=float, default=Settings.seconds)
    parser.add_argument("--beam", type=int, default=Settings.beam)
    parser.add_argument("--simulate", type=int, help="this many simulated CFOP solves per rate")
    parser.add_argument("--errors", type=float, nargs="*", default=[0.2, 0.35, 0.5])
    parser.add_argument("--sightings", action="store_true", help="simulated colour sightings")
    parser.add_argument("--strip", action="store_true", help="sightings with the side strip")
    parser.add_argument("--video", action="store_true",
                        help="sightings as read again from video: 30 a second, the back face, a "
                             "few misread the same way between two moves")  # fmt: skip
    parser.add_argument("--moves-only", action="store_true", help="heal without probabilities")
    parser.add_argument("--drills", action="store_true", help="drill clips of known moves")
    parser.add_argument("--traces", type=Path, help="drill traces (<clip>.npz)")
    parser.add_argument("--truth", type=Path, help="drill truth (<clip>.json)")
    parser.add_argument("--test", action="store_true", help="the test drills, not training ones")
    parser.add_argument("--top", action="store_true", help="drills: top face only, as live")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--out", type=Path, help="append every case (with rivals) to this file")
    parser.add_argument("--fit", type=Path, nargs="*", help="calibrate verification from rows")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--cap", type=float, default=1e-3, help="--fit: the most risk allowed")
    parser.add_argument("--learn", action="store_true", help="learn the solver's algorithms")
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="sticker table from training drills (--traces, --truth)",
    )
    args = parser.parse_args()
    settings = Settings(prior=args.prior, seconds=args.seconds, beam=args.beam)
    if args.fit:
        fit(args.fit, args.folds, cap=args.cap)
    elif args.calibrate:
        calibrate_stickers(args)
    elif args.learn:
        for p in args.paths or [Path("runs/solves")]:
            learn(p)
    elif args.simulate:
        simulate(args, settings)
    elif args.drills:
        drills(args, settings)
    else:
        heal_files(args.paths or [Path("runs/solves")], settings, args.write, args.verify)


if __name__ == "__main__":
    main()
