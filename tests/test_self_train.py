"""Self-training (``scripts/self_train.py``) on made-up solves: which solves become training
clips, their tokens and roles, the decision, approval, and a tiny training run on them."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mlcube.analytics.history import SolveHistory
from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.moves.notation import invert_sequence, parse_sequence
from mlcube.moves.tokens import N_TOKENS, token_of
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import SolverView
from mlcube.state.cube import SOLVED, apply_sequence
from mlcube.ui.healer import approved_sequence, video_trace_path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import self_train  # noqa: E402
import train_sequence_model  # noqa: E402

ALG = "y R U R' U' F2 D L' y'"  # no turn of the whole cube in all


def _solve(folder: Path, stamp: str, status="verified", **kw) -> Path:
    """A solve whose healed moves solve its start, with a trace of 8 features a frame."""
    moves = parse_sequence(ALG)
    timed = [TimedMove(m, 1.0 + 0.3 * i, 1.15 + 0.3 * i) for i, m in enumerate(moves)]
    start = apply_sequence(SOLVED, invert_sequence(moves))
    record = SolveRecord(
        timed, start_state=start, view="overhead", solved=True, healed=timed,
        healing={"status": status, "models": "turn_v6 + seq_v4", "source": "live"},
        start_check={"mode": "scramble", "status": "ok", "note": ""}, time=4.0,
    )  # fmt: skip
    for k, v in kw.items():
        setattr(record, k, v)
    times = np.arange(0.5, 1.0 + 0.3 * len(moves) + 0.5, 1 / 60)
    rng = np.random.default_rng(len(stamp))
    trace = SolveTrace(times, np.full((len(times), N_TOKENS), 1 / N_TOKENS, np.float32),
                       rng.normal(size=(len(times), 8)).astype(np.float32))  # fmt: skip
    from datetime import datetime

    return SolveHistory(folder).add(record, trace, datetime.strptime(stamp, "%Y%m%d_%H%M%S"))


def test_only_verified_solves_that_solve_a_checked_start_are_kept(tmp_path):
    good = _solve(tmp_path, "20261219_100000")
    _solve(tmp_path, "20261219_100100", status="unsure")
    _solve(tmp_path, "20261219_100200", penalty="DNF", solved=False)
    _solve(tmp_path, "20261219_100300", start_check={"status": "unchecked"})
    _solve(tmp_path, "20261219_100400", start_state=SOLVED)  # the healed moves do not solve it
    real, counts = self_train.collect(tmp_path, tmp_path / "annotated")
    assert counts["verified"] == 1 and counts["clips"] == 1 and real.name == "real_v1"
    assert set(counts["skipped"]) == {"healing unsure", "marked unsolved", "start state unchecked",
                                      "healed moves do not solve its start"}  # fmt: skip
    d = np.load(real / f"{good.stem}.npz")
    view = SolverView("overhead")
    assert d["y"][0].tolist() == [token_of(m, view) for m in parse_sequence(ALG)]
    assert d["x"].shape[0] == 1 and d["x"].shape[2] == 8 and str(d["kind"]) == "solve"
    assert str(d["source"]) == "live" and not bool(d["test"])
    # the trace read again from the video is preferred
    trace = SolveTrace.load(good.with_suffix(".npz"))
    trace.features = trace.features + 1
    trace.save(video_trace_path(good))
    real, _ = self_train.collect(tmp_path, tmp_path / "annotated")
    assert real.name == "real_v2" and str(np.load(real / f"{good.stem}.npz")["source"]) == "video"


def test_every_fifth_is_a_test_solve_and_keeps_its_role(tmp_path):
    for i in range(7):
        _solve(tmp_path, f"20261219_10{i:02d}00")
    real, counts = self_train.collect(tmp_path, tmp_path / "annotated")
    index = json.loads((real / "solves.json").read_text())["solves"]
    tests = sorted(s for s, v in index.items() if v["test"])
    assert tests == ["solve_20261219_100400"] and counts["test"] == 1 and counts["train"] == 6
    again, counts = self_train.collect(tmp_path, tmp_path / "annotated")
    assert again == real and not counts["new"]  # nothing changed: no new folder
    _solve(tmp_path, "20261219_095900")  # an older solve verified later moves nobody's role
    newer, _ = self_train.collect(tmp_path, tmp_path / "annotated")
    index = json.loads((newer / "solves.json").read_text())["solves"]
    assert newer.name == "real_v2" and index["solve_20261219_100400"]["test"]
    assert not index["solve_20261219_095900"]["test"]


def test_roles():
    roles = self_train.assign_tests(
        [f"s{i:02d}" for i in range(1, 11)], {"s05": False, "s02": True}
    )
    assert [s for s, t in roles.items() if t] == ["s02", "s10"]


def test_decision():
    def scores(old, new):
        return {"baseline": {"accuracy": old}, "candidate": {"accuracy": new}}

    assert self_train.decide(scores(0.80, 0.80), scores(0.70, 0.75))[0]
    assert not self_train.decide(scores(0.80, 0.79), scores(0.70, 0.75))[0]  # worse on drills
    assert self_train.decide(scores(0.80, 0.79), scores(0.70, 0.75), tolerance=0.02)[0]
    assert not self_train.decide(scores(0.80, 0.85), scores(0.70, 0.70))[0]  # not better on real
    assert not self_train.decide(scores(0.80, 0.85), scores(None, None))[0]


def test_real_score_reads_the_features_as_a_trace_is_read(tmp_path):
    for i in range(5):
        _solve(tmp_path, f"20261219_10{i:02d}00")
    real, _ = self_train.collect(tmp_path, tmp_path / "annotated")
    truth = np.load(real / "solve_20261219_100400.npz")["y"][0]

    class Perfect:  # says each move in the frames around its place
        def probabilities(self, x):
            p = np.full((len(x), N_TOKENS), 1e-4)
            p[:, 0] = 1
            for i, t in enumerate(truth):
                p[30 + 18 * i : 33 + 18 * i] = 1e-4
                p[30 + 18 * i : 33 + 18 * i, t] = 1
            return p / p.sum(1, keepdims=True)

    score = self_train.real_score(Perfect(), real)
    assert score["accuracy"] == 1.0 and score["moves"] == len(truth)
    assert self_train.real_score(Perfect(), real, test=False)["moves"] == 4 * len(truth)


def test_an_approved_model_is_the_next_version_and_the_app_reads_with_it(tmp_path):
    (tmp_path / "seq_v4.pt").write_bytes(b"old")
    candidate = tmp_path / "work" / "seq_v5_candidate.pt"
    candidate.parent.mkdir()
    candidate.write_bytes(b"new")
    candidate.with_suffix(".json").write_text(json.dumps({"config": {}, "result": {}}))
    target = self_train.approve(candidate, tmp_path, {"decision": "better"})
    assert target == tmp_path / "seq_v5.pt" and target.read_bytes() == b"new"
    assert json.loads(target.with_suffix(".json").read_text())["approved"]["decision"] == "better"
    assert approved_sequence(tmp_path) == target
    assert self_train.next_model(tmp_path) == tmp_path / "seq_v6.pt"


@pytest.mark.filterwarnings("ignore")
def test_a_tiny_training_run_takes_real_solves(tmp_path):
    for i in range(5):
        _solve(tmp_path, f"20261219_10{i:02d}00")
    real, _ = self_train.collect(tmp_path, tmp_path / "annotated")
    clips = train_sequence_model.load(real)
    assert {c["kind"] for c in clips} == {"solve"} and all(c["real"] for c in clips)
    training = [c for c in clips if not c["test"]]
    args = SimpleNamespace(epochs=1, batch=2, lr=1e-3, decay=0.0, width=16, dropout=0.0,
                           blocks=[[1, 3]], noise=0.0, vote=1, seed=0, real_repeat=2,
                           device="cpu")  # fmt: skip
    nets = train_sequence_model.train(training, args)
    p = train_sequence_model.probabilities(nets, clips[0]["x"][0])
    assert p.shape == (clips[0]["x"].shape[1], N_TOKENS)
    path = tmp_path / "seq_v9.pt"
    train_sequence_model.save(path, nets, {"n_in": 8, "width": 16, "blocks": [[1, 3]]}, {"r": 1})
    from mlcube.moves.sequence import SequenceModel

    assert SequenceModel(path).probabilities(clips[0]["x"][0]).shape == p.shape
