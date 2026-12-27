"""Learn from verified solves: the sequence model trained on real solves, kept only if better.

    python scripts/self_train.py                        # runs/solves: collect, train, compare
    python scripts/self_train.py runs/solves --collect-only
    python scripts/self_train.py --no-approve --work /tmp/st   # train and compare, change nothing

1. Collect. A solve is trained on when its healing is ``verified`` (``ui.healer``), its healed
   moves take its start state to solved (checked again here), it started from a checked state
   (a scan, or the scramble with the top face matching) and was not marked unsolved. Each
   becomes ``data/annotated/real_v<k>/<stem>.npz`` in ``cache_turn_features.py``'s format: the
   features of its trace (read again from the video when there is one, else live), the healed
   moves as camera-aligned tokens (``tokens.token_of`` for the record's view), frame times, test
   flag. Every fifth verified solve by time is a test solve, never trained on; a solve keeps its
   role from the folder before, and a new folder is made only when something changed.
2. Train a candidate on the drills (``--drills``) and the real training solves, with seq_v4's
   recipe (CLAUDE.md), each real solve counted ``--real-repeat`` times an epoch, into ``--work``.
3. Compare it with the model the app reads with (``--baseline``) on the drill TEST clips through
   the live pipeline (``evaluate_drills.py``) and on the real test solves (moves read from their
   features, as a trace is read again, against the verified healed moves).
4. Approve it only when it is not worse on the drills and better on the real test solves: it
   becomes the next ``models/seq_v<k>.pt`` with ``"approved"`` in its ``.json``. The timer app
   reads with the newest approved model (``healer.approved_sequence``); solves healed with the
   old one offer Heal again.

Guards against learning its own mistakes: only verified solves whose healed moves solve their
checked start; held-out real test solves that keep their role; the drills, whose moves are
known, both in training and as the bar a candidate must clear; real solves at most a share of an
epoch; nothing done when no new solve was verified since the last run.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from mlcube.analytics.history import SolveHistory
from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.moves.metrics import align
from mlcube.moves.reader import PRIOR
from mlcube.moves.sequence import JOIN, decode, join_doubles
from mlcube.moves.tokens import token_of
from mlcube.moves.view import SolverView
from mlcube.ui.healer import approved_sequence, video_trace_path

REPO = Path(__file__).resolve().parent.parent
TEST_EVERY = 5  # every fifth verified solve by time is a test solve
OUTSIDE = 2  # healed moves outside the trace's frames a solve may have (they are left out)
INDEX = "solves.json"  # in each real_v<k>: the solves, their roles and where they came from


# ---------------------------------------------------------------------------------- collect
def why_not(path: Path, record: SolveRecord) -> str | None:
    """Why a solve is not trained on; None when it is."""
    info = record.healing or {}
    if info.get("status") != "verified":
        return f"healing {info.get('status') or 'not checked yet'}"
    if record.healed is None:
        return "no healed moves"
    if record.solved is False or record.penalty == "DNF":
        return "marked unsolved"
    check = record.start_check or {}
    if check and check.get("status") != "ok":
        return f"start state {check.get('status')}"
    if not record.solves(record.healed):
        return "healed moves do not solve its start"
    return None


def features_of(path: Path, record: SolveRecord) -> tuple[SolveTrace, str] | None:
    """The solve's trace with features: read again from the video (every frame) if there is one,
    else the live one; and which."""
    files = [("video", video_trace_path(path))]
    if record.trace:
        files.append(("live", path.parent / record.trace))
    for source, f in files:
        if f.is_file():
            trace = SolveTrace.load(f)
            if trace.features is not None and len(trace.features) > 1:
                return trace, source
    return None


def clip_of(path: Path, record: SolveRecord, test: bool) -> dict | str:
    """A solve as a training clip (the arrays ``cache_turn_features.py`` writes), or why not."""
    got = features_of(path, record)
    if got is None:
        return "no features"
    trace, source = got
    t = np.asarray(trace.times, float)
    seen_as = trace.view or record.view
    view = SolverView(seen_as)
    inside = [m for m in record.healed if t[0] - 0.1 <= (m.start + m.end) / 2 <= t[-1] + 0.1]
    if len(record.healed) - len(inside) > OUTSIDE or not inside:
        return "healed moves outside the trace"
    tokens = [token_of(m.move, view) for m in inside]
    return {
        "x": np.asarray(trace.features, np.float16)[None],
        "y": np.array([tokens], int),
        "k": np.array([0]),
        "times": t,
        "test": test,
        "kind": "solve",
        "clip": str(path),
        "model": trace.models,
        "source": source,
        "view": seen_as,
        "healing_models": (record.healing or {}).get("models", ""),
    }


def assign_tests(stems, before: dict[str, bool], every: int = TEST_EVERY) -> dict[str, bool]:
    """Each solve's role, by time (the names sort by time): a solve keeps the role it had; a new
    one is a test solve when it is the ``every``-th so far."""
    return {s: before.get(s, i % every == 0) for i, s in enumerate(sorted(stems), 1)}


def latest(root: Path, prefix: str = "real_v") -> tuple[int, Path | None]:
    """(k, folder) of the newest ``<prefix><k>`` in ``root``; (0, None) when there is none."""
    found = [(int(m[1]), p) for p in root.glob(f"{prefix}*")
             if p.is_dir() and (m := re.fullmatch(rf"{prefix}(\d+)", p.name))]  # fmt: skip
    return max(found) if found else (0, None)


def _index(folder: Path | None) -> dict:
    if folder is None or not (folder / INDEX).is_file():
        return {}
    return json.loads((folder / INDEX).read_text()).get("solves", {})


def collect(solves: Path, root: Path, every: int = TEST_EVERY) -> tuple[Path | None, dict]:
    """Writes the verified solves of ``solves`` as ``root/real_v<k>``. Returns the folder (the
    newest one, unchanged, when nothing changed; None with no solve to train on) and counts."""
    picked, skipped = {}, {}
    for entry in SolveHistory(solves).entries():
        why = why_not(entry.path, entry.record)
        if why is None:
            picked[entry.path.stem] = entry
        else:
            skipped[why] = skipped.get(why, 0) + 1
    k, last = latest(root)
    before = {s: bool(v["test"]) for s, v in _index(last).items()}
    roles = assign_tests(picked, before, every)
    clips = {}
    for stem, entry in sorted(picked.items()):
        clip = clip_of(entry.path, entry.record, roles[stem])
        if isinstance(clip, str):
            skipped[clip] = skipped.get(clip, 0) + 1
        else:
            clips[stem] = clip
    counts = {"verified": len(picked), "clips": len(clips), "skipped": skipped,
              "test": sum(c["test"] for c in clips.values()),
              "train": sum(not c["test"] for c in clips.values())}  # fmt: skip
    if not clips:
        return None, counts
    index = {s: {"test": bool(c["test"]), "moves": int(c["y"].shape[1]), "source": c["source"],
                 "tokens": c["y"][0].tolist(), "healing_models": c["healing_models"]}
             for s, c in clips.items()}  # fmt: skip
    if last is not None and _index(last) == index:
        return last, counts | {"folder": str(last), "new": False}
    out = root / f"real_v{k + 1}"
    out.mkdir(parents=True)
    for stem, clip in clips.items():
        np.savez(out / f"{stem}.npz", **clip)
    about = {"made": datetime.now().isoformat(timespec="seconds"), "from": str(solves),
             "every": every, "solves": index}  # fmt: skip
    (out / INDEX).write_text(json.dumps(about, indent=1))
    return out, counts | {"folder": str(out), "new": True}


# ---------------------------------------------------------------------------------- compare
def read_tokens(model, x: np.ndarray) -> list[int]:
    """The moves of a clip's features, as a saved trace is read again (``reader.read_trace``)."""
    probs = model.probabilities(np.asarray(x, np.float32))
    return [h.token for h in join_doubles(decode(probs, PRIOR), JOIN)]


def real_score(model, folder: Path, test: bool = True) -> dict:
    """Moves right on the real solves of ``folder`` (test or training ones) against their
    verified healed moves: 1 - edit distance / moves."""
    n = errors = 0
    per = {}
    for f in sorted(folder.glob("solve_*.npz")):
        d = np.load(f)
        if bool(d["test"]) != test:
            continue
        truth = [int(v) for v in d["y"][0]]
        a = align(read_tokens(model, d["x"][0]), truth)
        n, errors = n + a.n_truth, errors + a.errors
        per[f.stem] = round(a.accuracy, 4)
    return {"accuracy": 1 - errors / n if n else None, "moves": n, "solves": per}


def drill_score(model: Path, turn: Path, work: Path) -> dict:
    """Moves right on the drill TEST clips through the live pipeline (``evaluate_drills.py``),
    kept in ``work`` per model file."""
    out = work / f"drills_{model.stem}_{int(model.stat().st_mtime)}.json"
    if not out.is_file():
        cmd = [sys.executable, str(REPO / "scripts" / "evaluate_drills.py"), "--turn-model",
               str(turn), "--sequence-model", str(model), "--out", str(out)]  # fmt: skip
        with (work / "evaluate.log").open("a") as log:
            subprocess.run(cmd, check=True, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)
    d = json.loads(out.read_text())
    return {"accuracy": d["accuracy"], "read_again": d.get("read_again")}


def decide(drills: dict, real: dict, tolerance: float = 0.0) -> tuple[bool, str]:
    """``drills`` and ``real``: {"baseline": score, "candidate": score}. Approved only when the
    candidate is not worse on the drills (by more than ``tolerance``) and better on real tests."""
    old, new = real["baseline"]["accuracy"], real["candidate"]["accuracy"]
    if old is None or new is None:
        return False, "no real test solves to compare on"
    d_old, d_new = drills["baseline"]["accuracy"], drills["candidate"]["accuracy"]
    if d_new < d_old - tolerance:
        return False, f"worse on the drills: {d_new:.1%} against {d_old:.1%}"
    if new <= old:
        return False, f"not better on the real test solves: {new:.1%} against {old:.1%}"
    return True, f"real test {old:.1%} -> {new:.1%}, drills {d_old:.1%} -> {d_new:.1%}"


def next_model(models: Path) -> Path:
    """The next free ``seq_v<k>.pt``."""
    names = [re.fullmatch(r"seq_v(\d+)", p.stem) for p in models.glob("seq_v*.pt")]
    return models / f"seq_v{max((int(m[1]) for m in names if m), default=0) + 1}.pt"


def approve(candidate: Path, models: Path, comparison: dict) -> Path:
    """The candidate as the next ``seq_v<k>.pt``, marked approved: the app reads with it."""
    target = next_model(models)
    shutil.copy2(candidate, target)
    about = json.loads(candidate.with_suffix(".json").read_text())
    about["approved"] = comparison
    target.with_suffix(".json").write_text(json.dumps(about, indent=2))
    return target


# ---------------------------------------------------------------------------------- main
def train(drills: Path, real: Path, out: Path, args) -> None:
    """A candidate with seq_v4's recipe (``train_sequence_model.py``), logged in ``--work``."""
    cmd = [sys.executable, str(REPO / "scripts" / "train_sequence_model.py"), str(drills),
           str(real), "--name", out.stem, "--out", str(out), "--epochs", str(args.epochs),
           "--vote", str(args.vote), "--splice", "0.5", "--still-share", "0.25",
           "--real-repeat", str(args.real_repeat), "--threads", "3",
           "--align-model", str(args.align_model)]  # fmt: skip
    with (args.work / "train.log").open("a") as log:
        log.write(f"\n# {datetime.now():%Y-%m-%d %H:%M} {' '.join(cmd)}\n")
        log.flush()
        subprocess.run(cmd, check=True, cwd=REPO, stdout=log, stderr=subprocess.STDOUT)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("solves", type=Path, nargs="?", default=REPO / "runs" / "solves")
    parser.add_argument("--root", type=Path, default=REPO / "data" / "annotated",
                        help="where real_v<k> folders go")  # fmt: skip
    parser.add_argument("--drills", type=Path, default=REPO / "data" / "annotated" / "seq_v3")
    parser.add_argument("--models", type=Path, default=REPO / "models",
                        help="where an approved model goes, and the app looks")  # fmt: skip
    parser.add_argument("--baseline", type=Path, help="default: the model the app reads with")
    parser.add_argument("--turn-model", type=Path, default=REPO / "models" / "turn_v6.mlpackage")
    parser.add_argument("--align-model", type=Path, default=REPO / "models" / "seq_v3.pt")
    parser.add_argument("--work", type=Path, default=REPO / "runs" / "self_train")
    parser.add_argument("--min-train", type=int, default=10, help="real training solves needed")
    parser.add_argument("--min-test", type=int, default=3, help="real test solves needed")
    parser.add_argument("--epochs", type=int, default=14)
    parser.add_argument("--vote", type=int, default=3)
    parser.add_argument("--real-repeat", type=int, default=8)
    parser.add_argument("--tolerance", type=float, default=0.0,
                        help="drill accuracy a candidate may lose (0: none)")  # fmt: skip
    parser.add_argument("--collect-only", action="store_true")
    parser.add_argument("--no-approve", action="store_true", help="compare, change no model")
    parser.add_argument("--again", action="store_true", help="train even with no new solves")
    args = parser.parse_args()

    real, counts = collect(args.solves, args.root)
    print(f"verified solves: {counts['verified']}; clips: {counts['clips']} "
          f"({counts['train']} to train on, {counts['test']} to test); skipped: "
          f"{counts['skipped'] or 'none'}")  # fmt: skip
    if real is not None:
        print(f"real solves in {real}{'' if counts.get('new') else ' (unchanged)'}")
    if args.collect_only:
        return
    if real is None or counts["train"] < args.min_train or counts["test"] < args.min_test:
        print(f"not enough verified solves to train on (need {args.min_train} to train on and "
              f"{args.min_test} to test): nothing trained")  # fmt: skip
        return
    args.work.mkdir(parents=True, exist_ok=True)
    state_file = args.work / "last.json"
    state = json.loads(state_file.read_text()) if state_file.is_file() else {}
    if state.get("real") == str(real) and not args.again:
        print(f"{real} was trained on already ({state.get('decision')}): nothing to do")
        return
    baseline = args.baseline or approved_sequence(args.models)
    candidate = args.work / f"{next_model(args.models).stem}_candidate.pt"
    t0 = time.time()
    print(f"training {candidate.name} on {args.drills.name} + {real.name} ...", flush=True)
    train(args.drills, real, candidate, args)
    from mlcube.moves.sequence import SequenceModel

    print("comparing on the drill test clips and the real test solves ...", flush=True)
    drills = {name: drill_score(m, args.turn_model, args.work)
              for name, m in (("baseline", baseline), ("candidate", candidate))}  # fmt: skip
    real_test = {name: real_score(SequenceModel(m), real)
                 for name, m in (("baseline", baseline), ("candidate", candidate))}  # fmt: skip
    ok, why = decide(drills, real_test, args.tolerance)
    comparison = {"baseline": baseline.name, "real": str(real), "drills": drills,
                  "real_test": real_test, "decision": why, "approved": ok,
                  "minutes": round((time.time() - t0) / 60, 1),
                  "when": datetime.now().isoformat(timespec="seconds")}  # fmt: skip
    (args.work / f"{candidate.stem}.comparison.json").write_text(json.dumps(comparison, indent=1))
    print(json.dumps({k: comparison[k] for k in ("drills", "decision")}, indent=1))
    for name in ("baseline", "candidate"):
        print(f"real test, {name}: {real_test[name]['accuracy']}")
    target = None
    if ok and not args.no_approve:
        target = approve(candidate, args.models, comparison)
        print(f"approved: {target} (the timer app reads with it and heals every solve again)")
    elif ok:
        print("better, but --no-approve: no model written")
    else:
        print(f"not approved: {why}")
    state = {"real": str(real), "decision": why, "model": str(target) if target else None}
    state_file.write_text(json.dumps(state, indent=1))


if __name__ == "__main__":
    main()
