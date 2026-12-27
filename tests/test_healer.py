"""Healing in the background: what a healing changes in a record, retries, and the timer app's
queue (order, stages, persistence, stopping, pausing) with stand-in stages."""

import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from queue import Queue

import numpy as np
import pytest

from mlcube.analytics.history import SolveHistory
from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.moves import heal as heal_module
from mlcube.moves.heal import Healing, Settings
from mlcube.moves.hold import Sighting
from mlcube.moves.notation import parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import SOLVED
from mlcube.ui import healer
from mlcube.ui.healer import (
    AGAIN,
    EXPECT,
    NEW,
    OLD,
    HealQueue,
    Models,
    Progress,
    approved_sequence,
    best_trace,
    covers,
    heal_record,
    outcome,
    patched,
    progress_for,
    read_with,
    video_trace_path,
)

MOVES = [TimedMove(m, i, i + 0.5) for i, m in enumerate(parse_sequence("R U"))]
MODELS = Models("models/turn_v6.mlpackage", "models/seq_v4.pt", "2")


def _with(monkeypatch, confidence, solves=True, sightings=0):
    def fake(record, trace):
        return Healing(
            MOVES[:1], confidence, solves, "note", hold="DR", stats={"sightings": sightings}
        )

    monkeypatch.setattr(heal_module, "heal", fake)
    return heal_record(Path("x.json"), SolveRecord(MOVES, start_state=SOLVED))


def test_only_trusted_healing_replaces_the_moves(monkeypatch):
    sure = _with(monkeypatch, 0.95)
    assert sure.healed == MOVES[:1] and sure.healing["trusted"] and str(sure.hold) == "DR"
    assert sure.healing["status"] == "unsure"  # healed, not verified
    unsure = _with(monkeypatch, 0.4)
    assert unsure.healed is None and unsure.healing["note"] == "note"
    assert str(unsure.hold) == "DR"  # the moves fit no other way of holding it
    unsolved = _with(monkeypatch, 0.95, solves=False)
    assert unsolved.healed is None and unsolved.hold is None
    assert unsolved.healing["status"] == "failed"


def test_healing_backed_by_many_colour_sightings_is_kept_even_when_unsure(monkeypatch):
    assert _with(monkeypatch, 0.3, sightings=40).healed == MOVES[:1]
    assert _with(monkeypatch, 0.3, sightings=5).healed is None
    assert _with(monkeypatch, 0.3, solves=False, sightings=40).healed is None


def test_verified_healing_is_always_shown():
    healing = Healing(MOVES[:1], 0.2, True, "note")
    healing.verified, healing.verification = True, {"checkpoints": 4}
    out = outcome(SolveRecord(MOVES, start_state=SOLVED), healing, MODELS, "video")
    assert out["healed"] == MOVES[:1]
    info = out["healing"]
    assert info["status"] == "verified" and info["verification"] == {"checkpoints": 4}
    assert info["models"] == "turn_v6 + seq_v4 + heal 2" and info["source"] == "video"
    nothing = outcome(SolveRecord(MOVES, start_state=SOLVED), None, MODELS, note="read failed")
    assert nothing["healing"]["status"] == "failed" and "read failed" in nothing["healing"]["note"]


def test_model_names():
    assert MODELS.reading == "turn_v6 + seq_v4" and Models().name == ""
    assert read_with("turn_v6 + seq_v4", "turn_v6 + seq_v4")
    assert read_with("cube_det_v3 + turn_v6 + seq_v4 (tta 8)", "seq_v4")
    assert not read_with("turn_v6 + seq_v4", "turn_v6 + seq_v5")
    assert read_with("anything", "")


def test_the_app_reads_with_the_newest_approved_sequence_model(tmp_path):
    assert approved_sequence(tmp_path) is None
    (tmp_path / "seq_v5.pt").write_bytes(b"")
    assert approved_sequence(tmp_path) == tmp_path / "seq_v5.pt"
    for k, approved in ((6, True), (7, False), (8, True)):
        (tmp_path / f"seq_v{k}.pt").write_bytes(b"")
        (tmp_path / f"seq_v{k}.json").write_text(json.dumps({"approved": approved}))
    assert approved_sequence(tmp_path) == tmp_path / "seq_v8.pt"
    (tmp_path / "seq_v8.npz").write_bytes(b"")  # the same without PyTorch
    assert approved_sequence(tmp_path) == tmp_path / "seq_v8.npz"
    (tmp_path / "seq_v8.json").write_text("{not json")
    assert approved_sequence(tmp_path) == tmp_path / "seq_v6.pt"


# ---------------------------------------------------------------------------------- traces
def _trace(n=120, models="turn_v6 + seq_v4", features=True):
    rng = np.random.default_rng(0)
    probs = rng.dirichlet(np.ones(55), n).astype(np.float32)
    x = rng.normal(size=(n, 8)).astype(np.float32) if features else None
    return SolveTrace(np.arange(n) / 60.0, probs, x, models=models)


def _video_trace(models="turn_v6 + seq_v4 tta", view="", n=120) -> SolveTrace:
    """A trace read again from the video, with every sticker in view (``moves.stickers``)."""
    trace = _trace(n, models)
    trace.source, trace.stickers, trace.view = "video", "pose", view
    up = np.log(np.full((9, 6), 1 / 6))
    trace.sightings = [Sighting(1.0, np.full(24, -np.log(24)), up)]
    return trace


def _tiny_sequence_model(path: Path, n_in: int = 8) -> None:
    import torch

    from mlcube.moves.sequence import BLOCKS, build_sequence_net

    net = build_sequence_net(n_in, 16, blocks=BLOCKS)
    config = {"n_in": n_in, "width": 16, "blocks": [list(b) for b in BLOCKS]}
    torch.save({"config": config, "state_dicts": [net.state_dict()]}, path)


def test_healing_prefers_the_video_trace_then_the_live_one(tmp_path):
    history = SolveHistory(tmp_path)
    path = history.add(SolveRecord(MOVES, start_state=SOLVED), _trace())
    record = SolveRecord.load(path)
    trace, source = best_trace(path, record, MODELS)
    assert source == "live" and np.allclose(trace.probs, _trace().probs, atol=1e-3)
    _trace(models="turn_v6 + seq_v4 tta").save(video_trace_path(path))
    assert best_trace(path, record, MODELS)[1] == "video"
    bare = history.add(SolveRecord(MOVES, start_state=SOLVED))
    assert best_trace(bare, SolveRecord.load(bare), MODELS) == (None, "moves")


def test_a_video_with_holes_or_cut_short_is_not_healed_from(tmp_path):
    # the encoder fell behind: the video kept few frames, or stopped early (real solves did)
    record = SolveRecord(MOVES, start_state=SOLVED)  # moves from 0 to 1.5 s
    assert covers(_trace(), record)
    cut = _trace(n=40)  # ends at 0.65 s
    holed = _trace()
    holed.times = np.concatenate([holed.times[:20], holed.times[100:]])  # 1.3 s with no frame
    holed.probs = np.concatenate([holed.probs[:20], holed.probs[100:]])
    assert not covers(cut, record) and not covers(holed, record)
    path = SolveHistory(tmp_path).add(record, _trace())
    holed.save(video_trace_path(path))
    assert best_trace(path, SolveRecord.load(path), MODELS)[1] == "live"


def test_a_few_holes_in_the_video_are_filled_from_the_live_trace(tmp_path):
    # the encoder fell behind for a moment: the video's better reading is kept, the live one
    # fills the hole (tempered so that healing's video temperature gives it the live one)
    record = SolveRecord(MOVES, start_state=SOLVED)
    path = SolveHistory(tmp_path).add(record, _trace())
    holed = _trace(models="turn_v6 + seq_v4 tta")
    keep = np.r_[0:50, 62:120]  # 0.2 s with no frame
    holed.times, holed.probs = holed.times[keep], holed.probs[keep]
    holed.save(video_trace_path(path))
    trace, source = best_trace(path, SolveRecord.load(path), MODELS)
    assert source == "video" and len(trace.times) == 120
    assert np.allclose(np.diff(trace.times), 1 / 60)
    assert np.allclose(trace.probs[keep], holed.probs, atol=1e-3)
    s = Settings()
    live = _trace().probs[50:62].astype(np.float64) ** s.temperature
    again = trace.probs[50:62].astype(np.float64) ** s.video_temperature
    assert np.allclose(again / again.sum(1, keepdims=True), live / live.sum(1, keepdims=True),
                       atol=2e-3)  # fmt: skip
    big = _trace()  # most of the solve without a frame: the live trace is healed from
    big.times, big.probs = big.times[np.r_[0:20, 100:120]], big.probs[np.r_[0:20, 100:120]]
    assert patched(big, _trace(), record) is None


def test_a_video_that_does_not_heal_is_healed_again_from_the_live_trace(tmp_path, monkeypatch):
    # each trace heals some solves the other does not: the (filled) video first, then the live
    record = SolveRecord(MOVES, start_state=SOLVED)
    path = SolveHistory(tmp_path).add(record, _trace())
    holed = _trace(models="turn_v6 + seq_v4 tta")
    keep = np.r_[0:50, 62:120]
    holed.times, holed.probs = holed.times[keep], holed.probs[keep]
    holed.save(video_trace_path(path))
    seen = []

    def fake_heal(record, trace, settings=None, **kw):
        seen.append(len(trace.times))
        solves = len(seen) == 2  # the live trace heals, the filled video does not
        return Healing(record.moves, 0.5, solves, "healed" if solves else "failed")

    monkeypatch.setattr(heal_module, "heal", fake_heal)
    out = healer.heal_stage(str(path), MODELS)
    assert len(seen) == 2 and out["healing"]["source"] == "live" and out["healing"]["solves"]
    assert "retry" not in (out["healing"]["note"] or "")
    seen.clear()  # a video without holes: the live trace too; neither heals here
    _trace(models="turn_v6 + seq_v4 tta").save(video_trace_path(path))
    monkeypatch.setattr(
        heal_module,
        "heal",
        lambda record, trace, settings=None, **kw: (
            seen.append(len(trace.times)) or Healing(record.moves, 0.5, False, "failed")
        ),
    )
    out = healer.heal_stage(str(path), MODELS)
    assert len(seen) == 2 and out["healing"]["source"] == "video"
    assert out["healing"]["status"] == "failed"


def test_both_readings_of_the_moves_are_healed_with_the_videos_stickers(tmp_path, monkeypatch):
    record = SolveRecord(MOVES, start_state=SOLVED, view="facing")
    path = SolveHistory(tmp_path).add(record, _trace())
    _video_trace(view="overhead").save(video_trace_path(path))
    seen, results = [], {}

    def fake_heal(record, trace, settings=None, **kw):
        key = ("video" if "tta" in trace.models else "live", trace.stickers)
        if not settings.chain or settings.calm:
            key = "calm" if settings.calm else "4.0"
        seen.append(key)
        if trace.stickers:
            assert trace.view == "overhead" and len(trace.sightings) == 1
        shown, confidence = results.get(key, (None, 0.0))
        stats = {} if shown is None else {"explained": shown}
        return Healing(record.moves, confidence, shown is not None, "note", stats=stats)

    monkeypatch.setattr(heal_module, "heal", fake_heal)

    def run(video, live, **kw):
        seen.clear()
        results.update({("video", "pose"): video, ("live", "pose"): live})
        return healer.heal_stage(str(path), MODELS, **kw)["healing"]

    two = [("video", "pose"), ("live", "pose")]
    # both explain the video: the surer is kept, and nothing else is tried
    info = run((0.98, 0.2), (0.98, 0.6))
    assert seen == two and info["source"] == "live"
    assert info["confidence"] == 0.6 and info["note"] == "note"
    # one that explains more of the video goes before one that only beats its rivals
    info = run((0.98, 0.1), (0.9, 0.8), retry=True)
    assert seen == two and info["source"] == "video" and info["confidence"] == 0.1
    # neither explains it well: healed otherwise too, until one does
    results["4.0"], results["calm"] = (0.95, 0.3), (0.94, 0.9)
    info = run((0.9, 0.1), (0.88, 0.1))
    assert seen == [*two, "4.0", "calm"] and info["confidence"] == 0.3
    results["4.0"] = (0.99, 0.3)
    run((0.9, 0.1), (0.88, 0.1))
    assert seen == [*two, "4.0"]
    # none solves: the live reading alone, with the colours seen live
    results.clear()
    info = run((None, 0.0), (None, 0.0))
    assert seen == [*two, "4.0", "calm", ("live", "")] and info["status"] == "failed"


def test_a_live_trace_is_read_again_by_a_new_sequence_model(tmp_path):
    _tiny_sequence_model(tmp_path / "seq_v9.pt")
    path = SolveHistory(tmp_path).add(SolveRecord(MOVES, start_state=SOLVED), _trace())
    models = Models("turn_v6.mlpackage", str(tmp_path / "seq_v9.pt"))
    trace, source = best_trace(path, SolveRecord.load(path), models)
    assert source == "live" and trace.models == "turn_v6 + seq_v9"
    assert not np.allclose(trace.probs, _trace().probs, atol=1e-3)
    assert np.allclose(trace.probs.sum(1), 1, atol=1e-4)


def test_a_slow_cameras_live_trace_is_read_again_on_the_clock(tmp_path):
    """Saved by a version that read a 30 fps camera's frames as they came."""
    _tiny_sequence_model(tmp_path / "seq_v4.pt")
    slow = _trace()
    slow.times = np.arange(120) / 30
    path = SolveHistory(tmp_path).add(SolveRecord(MOVES, start_state=SOLVED), slow)
    models = Models("turn_v6.mlpackage", str(tmp_path / "seq_v4.pt"))
    trace, source = best_trace(path, SolveRecord.load(path), models)
    assert source == "live" and len(trace.times) == len(trace.probs) == 239
    assert np.allclose(np.diff(trace.times), 1 / 60) and np.allclose(trace.probs.sum(1), 1)
    assert np.allclose(trace.features[::2], slow.features, atol=1e-2)
    assert len(SolveTrace.load(path.parent / SolveRecord.load(path).trace).times) == 120  # kept


# ---------------------------------------------------------------------------------- the queue
def _solve(folder: Path, stamp: str, video: bool = False, **kw) -> str:
    record = SolveRecord(MOVES, start_state=SOLVED, solved=True, **kw)
    if video:
        (folder / f"solve_{stamp}.mp4").write_bytes(b"video")
        record.video, record.video_start = f"solve_{stamp}.mp4", 0.0
    folder.mkdir(parents=True, exist_ok=True)
    record.save(folder / f"solve_{stamp}.json")
    return f"solve_{stamp}"


class Stages:
    """Stand-in stages that note what ran, in order."""

    def __init__(self, fail_read=False, fail_heal=False):
        self.ran, self.fail_read, self.fail_heal = [], fail_read, fail_heal

    def read(self, path, models):
        self.ran.append(("reading", Path(path).stem))
        if self.fail_read:
            raise RuntimeError("no frames")
        _video_trace(models=models.reading).save(video_trace_path(Path(path)))
        return {"frames": 40}

    def heal(self, path, models, note=None, retry=False):
        self.ran.append(("retry" if retry else "healing", Path(path).stem))
        if self.fail_heal:
            raise ValueError("search broke")
        record = SolveRecord.load(path)
        healing = Healing(record.moves[:1], 0.9, True, "healed")
        healing.verified = True
        source = "video" if video_trace_path(Path(path)).exists() else "live"
        return outcome(record, healing, models, source, note)


def _queue(folder, stages, **kw):
    kw.setdefault("can_read", lambda: True)
    return HealQueue(
        folder, kw.pop("models", MODELS), executor=ThreadPoolExecutor(1), read=stages.read,
        heal=stages.heal, **kw,
    )  # fmt: skip


def _drain(queue, rounds=400):
    out = []
    for _ in range(rounds):
        out += queue.poll()
        if not len(queue):
            return out
        time.sleep(0.005)
    raise AssertionError("the queue did not empty")


def _apply(folder, done):
    for path, fields in done:
        record = SolveRecord.load(path)
        for k, v in fields.items():
            setattr(record, k, v)
        record.save(path)


def test_a_solve_with_video_is_read_again_then_healed(tmp_path):
    sid = _solve(tmp_path, "20261219_100000", video=True)
    stages = Stages()
    queue = _queue(tmp_path, stages)
    queue.add(sid)
    assert queue.state(sid) == "queued" and queue.waiting() == [sid]
    queue.poll()
    assert queue.state(sid) == "reading"
    done = _drain(queue)
    assert stages.ran == [("reading", sid), ("healing", sid)]
    ((path, fields),) = done
    assert path == tmp_path / f"{sid}.json" and fields["healing"]["status"] == "verified"
    assert fields["healing"]["source"] == "video" and queue.state(sid) is None
    # the healing code changed: nothing is queued, the solve is stale until it is asked for
    # again; its video was read with these models already
    _apply(tmp_path, done)
    assert not queue.stale(SolveRecord.load(path))
    queue.set_models(Models(MODELS.turn, MODELS.sequence, "3"))
    assert queue.waiting() == [] and queue.stale(SolveRecord.load(path))
    queue.add(sid)
    _apply(tmp_path, _drain(queue))
    assert stages.ran[2:] == [("healing", sid)] and not queue.stale(SolveRecord.load(path))


def test_a_slow_cameras_video_is_read_again_if_it_was_read_off_the_clock(tmp_path):
    sid, stages = _solve(tmp_path, "20261219_100000", video=True), Stages()
    queue = _queue(tmp_path, stages)
    old = _video_trace(models=MODELS.reading)
    old.times = np.arange(120) / 30
    old.save(video_trace_path(tmp_path / f"{sid}.json"))
    queue.add(sid)
    _drain(queue)
    assert stages.ran == [("reading", sid), ("healing", sid)]
    queue.add(sid)  # now it is on the clock: once is enough
    _drain(queue)
    assert stages.ran[2:] == [("healing", sid)]


def test_a_video_read_before_the_stickers_went_through_the_pose_is_read_again(tmp_path):
    sid, stages = _solve(tmp_path, "20261219_100000", video=True), Stages()
    queue = _queue(tmp_path, stages)
    _trace(models=MODELS.reading).save(video_trace_path(tmp_path / f"{sid}.json"))
    queue.add(sid)
    _drain(queue)
    assert stages.ran == [("reading", sid), ("healing", sid)]


def test_a_failed_reading_still_heals_and_a_failed_healing_says_so(tmp_path):
    sid = _solve(tmp_path, "20261219_100000", video=True)
    queue = _queue(tmp_path, Stages(fail_read=True))
    queue.add(sid)
    done = _drain(queue)
    info = done[0][1]["healing"]
    assert info["status"] == "verified" and info["source"] == "live"
    assert "no frames" in info["read_error"] and "no frames" in info["note"]
    queue = _queue(tmp_path, Stages(fail_heal=True))
    queue.add(sid)
    ((_, fields),) = _drain(queue)
    assert fields["healing"]["status"] == "failed" and "search broke" in fields["healing"]["note"]
    assert "hold" not in fields  # the record's hold stays
    video_trace_path(tmp_path / f"{sid}.json").unlink()  # read by the queue before
    queue = _queue(tmp_path, Stages(fail_read=True, fail_heal=True))
    queue.add(sid)
    ((_, fields),) = _drain(queue)
    assert "no frames" in fields["healing"]["read_error"]


def test_order_is_priority_then_first_asked_first(tmp_path):
    old = _solve(tmp_path, "20261215_100000")
    a = _solve(tmp_path, "20261219_100000")
    b = _solve(tmp_path, "20261219_110000")
    c = _solve(tmp_path, "20261219_120000")
    stages = Stages()
    queue = _queue(tmp_path, stages)
    queue.add(old, OLD)
    queue.add(a, NEW)
    queue.add(b, AGAIN)
    queue.add(c, NEW)
    _drain(queue)
    assert [s for _, s in stages.ran] == [a, c, b, old]


def test_the_queue_survives_a_restart(tmp_path):
    a, b = _solve(tmp_path, "20261219_100000"), _solve(tmp_path, "20261219_110000")
    queue = _queue(tmp_path, Stages())
    queue.add(a, OLD)
    queue.add(b)
    data = json.loads((tmp_path / "queue.json").read_text())
    assert {row["id"] for row in data["items"]} == {a, b}
    again = _queue(tmp_path, Stages())  # the app was closed before any work
    assert again.waiting() == [a, b] and again.state(b) == "queued"
    stages = Stages()
    _drain(_queue(tmp_path, stages))
    assert [s for _, s in stages.ran] == [b, a]
    assert json.loads((tmp_path / "queue.json").read_text())["items"] == []
    # a queue the app filled itself (version 1: every solve, never asked for) is not taken
    old = {"version": 1, "models": MODELS.name, "items": [{"id": a, "priority": 2, "added": 1.0}]}
    (tmp_path / "queue.json").write_text(json.dumps(old))
    assert _queue(tmp_path, Stages()).waiting() == []


def test_scan_queues_what_was_never_healed_or_healed_with_other_models(tmp_path):
    timed = _solve(tmp_path, "20261219_100000", time=12.3)
    old = _solve(tmp_path, "20261215_100000")
    healed = _solve(tmp_path, "20261219_110000")
    other = _solve(tmp_path, "20261219_120000")
    dnf = _solve(tmp_path, "20261219_130000")
    for sid, models in ((healed, MODELS.name), (other, "turn_v6 + seq_v3")):
        record = SolveRecord.load(tmp_path / f"{sid}.json")
        record.healing = {"status": "unsure", "models": models, "source": "live"}
        record.save(tmp_path / f"{sid}.json")
    record = SolveRecord.load(tmp_path / f"{dnf}.json")
    record.solved = False
    record.save(tmp_path / f"{dnf}.json")
    queue = _queue(tmp_path, Stages())
    assert queue.scan() == 0 and queue.waiting() == []  # the app's: nothing but when asked
    assert queue.scan(queue=True) == 3 and queue.waiting() == sorted([timed, old, other])
    assert queue._items[timed].priority == AGAIN and queue._items[old].priority == OLD
    assert queue.scan(queue=True) == 0


def test_a_solve_healed_before_its_video_could_be_read_is_healed_again(tmp_path):
    sid = _solve(tmp_path, "20261219_100000", video=True)
    record = SolveRecord.load(tmp_path / f"{sid}.json")
    record.healing = {"status": "unsure", "models": MODELS.name, "source": "live"}
    record.save(tmp_path / f"{sid}.json")
    assert _queue(tmp_path, Stages(), can_read=lambda: False).scan(queue=True) == 0
    assert _queue(tmp_path, Stages()).scan(queue=True) == 1
    (tmp_path / "queue.json").unlink()
    _trace().save(video_trace_path(tmp_path / f"{sid}.json"))  # read; healing then failed
    assert _queue(tmp_path, Stages()).scan(queue=True) == 0


def test_new_models_queue_nothing_and_heal_what_is_asked_for_with_them(tmp_path):
    sid = _solve(tmp_path, "20261219_100000")
    current = {"models": MODELS}
    clock = [0.0]
    stages = Stages()
    queue = _queue(tmp_path, stages, models=lambda: current["models"], clock=lambda: clock[0])
    queue.add(sid)
    _apply(tmp_path, _drain(queue))
    current["models"] = Models(MODELS.turn, "models/seq_v5.pt", "2")
    queue.poll()
    assert queue.models.sequence == MODELS.sequence  # asked only every CHECK seconds
    clock[0] = HealQueue.CHECK + 1
    queue.poll()
    assert queue.models.sequence == "models/seq_v5.pt" and not len(queue)
    assert queue.stale(SolveRecord.load(tmp_path / f"{sid}.json"))
    queue.add(sid)
    done = _drain(queue)
    assert done[0][1]["healing"]["models"] == "turn_v6 + seq_v5 + heal 2"
    queue.add(sid)
    queue.poll()  # healing with seq_v5 ...
    queue.set_models(Models(MODELS.turn, "models/seq_v6.pt", "2"))  # ... when seq_v6 comes
    done = _drain(queue)
    assert [f["healing"]["models"] for _, f in done] == ["turn_v6 + seq_v5 + heal 2"]


def test_a_retry_asked_for_after_a_failure_is_passed_to_the_healing(tmp_path):
    a, b = _solve(tmp_path, "20261219_100000"), _solve(tmp_path, "20261219_110000")
    stages = Stages()
    queue = _queue(tmp_path, stages)
    queue.add(a, retry=True)
    queue.add(b)
    assert json.loads((tmp_path / "queue.json").read_text())["items"][0]["retry"] is True
    assert _queue(tmp_path, Stages())._items[a].retry  # it survives a restart
    _drain(queue)
    assert stages.ran == [("retry", a), ("healing", b)]


def test_removed_while_running_is_dropped_and_added_while_running_goes_again(tmp_path):
    sid = _solve(tmp_path, "20261219_100000")
    stages = Stages()
    queue = _queue(tmp_path, stages)
    queue.add(sid)
    queue.poll()
    queue.remove(sid)
    assert _drain(queue) == []
    video = _solve(tmp_path, "20261219_110000", video=True)
    queue.add(video)
    queue.poll()  # reading its video ...
    (tmp_path / f"{video}.json").unlink()  # ... when it is deleted
    queue.remove(video)
    assert _drain(queue) == [] and not video_trace_path(tmp_path / f"{video}.json").exists()
    queue.add(sid)
    queue.poll()
    queue.add(sid)  # e.g. a DNF taken back while it was being healed
    assert len(_drain(queue)) == 2


def test_deleted_and_unsolved_solves_leave_the_queue(tmp_path):
    a, b = _solve(tmp_path, "20261219_100000"), _solve(tmp_path, "20261219_110000")
    queue = _queue(tmp_path, Stages())
    queue.add(a)
    queue.add(b)
    (tmp_path / f"{b}.json").unlink()
    record = SolveRecord.load(tmp_path / f"{a}.json")
    record.solved = False
    record.save(tmp_path / f"{a}.json")
    assert _drain(queue) == [] and not len(queue)


def test_nothing_starts_while_paused(tmp_path):
    sid = _solve(tmp_path, "20261219_100000")
    attempt = [True]
    stages = Stages()
    queue = _queue(tmp_path, stages, paused=lambda: attempt[0])
    queue.add(sid)
    queue.poll()
    assert queue.state(sid) == "queued" and queue.snapshot()["paused"] and stages.ran == []
    attempt[0] = False
    _drain(queue)
    assert stages.ran == [("healing", sid)]


# ---------------------------------------------------------------------------------- progress
def test_progress_reports_are_few_never_go_back_and_tell_a_new_step_at_once():
    sink, now = Queue(), [0.0]
    progress = Progress("solve_1", "healing", sink, every=0.25, clock=lambda: now[0])
    progress(0.1, "pass 1 of 3 · stretch 1 of 40")
    progress(0.2, "pass 1 of 3 · stretch 2 of 40")  # too soon after the last: not sent
    now[0] = 0.3
    progress(0.15, "pass 1 of 3 · stretch 3 of 40")  # sent, but the fraction does not go back
    progress(0.95, "verifying")  # another kind of step: at once
    progress(1.0, "verifying")  # the end: at once
    got = [sink.get_nowait() for _ in range(sink.qsize())]
    assert {r[:3] for r in got} == {("solve_1", "healing", progress.made)}
    assert [r[3:] for r in got] == [
        (0.1, "pass 1 of 3 · stretch 1 of 40"),
        (0.2, "pass 1 of 3 · stretch 3 of 40"),
        (0.95, "verifying"),
        (1.0, "verifying"),
    ]
    Progress("solve_1", "reading", sink=object())(0.5, "frame 1")  # a broken sink stops nothing
    assert progress_for("x/solve_1.json", "reading") is None  # nobody listens in this process


class Reporting(Stages):
    """Stand-in stages that report half their work done, then wait for ``go``."""

    TEXT = {"reading": "frame 30 of 60", "healing": "verifying"}

    def __init__(self):
        super().__init__()
        self.reported = {k: threading.Event() for k in self.TEXT}
        self.go = {k: threading.Event() for k in self.TEXT}

    def _work(self, path, stage):
        progress = progress_for(path, stage)
        progress(0.5, self.TEXT[stage])
        self.reported[stage].set()
        assert self.go[stage].wait(10)
        progress(1.0, "done")

    def read(self, path, models):
        self._work(path, "reading")
        return super().read(path, models)

    def heal(self, path, models, note=None):
        self._work(path, "healing")
        return super().heal(path, models, note)


def _until(queue, test, rounds=400):
    for _ in range(rounds):
        queue.poll()
        if test():
            return
        time.sleep(0.005)
    raise AssertionError("not reached")


def test_the_snapshot_shows_the_running_solves_progress_and_each_waiting_solves_place(
    tmp_path, monkeypatch
):
    sink, now = Queue(), [100.0]
    monkeypatch.setattr(healer, "_PROGRESS", sink)  # what the worker's initializer sets
    old = _solve(tmp_path, "20261215_100000")
    a = _solve(tmp_path, "20261219_100000", video=True)
    b = _solve(tmp_path, "20261219_110000", video=True)
    stages = Reporting()
    queue = _queue(tmp_path, stages, clock=lambda: now[0], progress=sink)
    queue.add(old, OLD)
    queue.add(b)
    queue.add(a)
    queue.poll()  # the first asked for first: reading b's video
    assert queue.snapshot()["progress"]["fraction"] == 0.0
    assert stages.reported["reading"].wait(5)
    now[0] += 30
    queue.poll()  # the report arrives
    snap = queue.snapshot()
    assert (snap["current"], snap["stage"], snap["length"]) == (b, "reading", 3)
    p = snap["progress"]
    assert p["stage"] == p["step"] == "reading" and p["stages"] == ["reading", "healing"]
    assert (p["fraction"], p["text"], p["elapsed"]) == (0.5, "frame 30 of 60", 30.0)
    # what is left: the reading (half done in 30 s, and readings usually take EXPECT), healing
    assert p["left"] == round(queue._stage_left("reading", 0.5, 30.0) + EXPECT["healing"])
    assert p["overall"] == pytest.approx(30 / (30 + p["left"]), abs=0.002)
    assert snap["queued"] == [
        {"id": a, "position": 1, "wait": p["left"]},
        {"id": old, "position": 2,
         "wait": round(p["left"] + EXPECT["reading"] + EXPECT["healing"])},
    ]  # fmt: skip
    first = p["overall"]
    now[0] += 10
    stages.go["reading"].set()
    _until(queue, lambda: queue.state(b) == "healing")
    assert list(queue._times["reading"]) == [40.0] and queue.expect("reading") == 40.0
    assert stages.reported["healing"].wait(5)
    now[0] += 20
    sink.put((b, "reading", time.time(), 0.9, "late"))  # another stage's report: not this one's
    queue.poll()
    p = queue.snapshot()["progress"]
    assert (p["stage"], p["step"], p["stages"]) == ("healing", "verifying", ["reading", "healing"])
    assert (p["fraction"], p["text"], p["elapsed"]) == (0.5, "verifying", 60.0)
    assert p["overall"] >= first  # the solve's progress never goes back
    assert queue.snapshot()["queued"][0] == {"id": a, "position": 1, "wait": p["left"]}
    stages.go["reading"].clear()  # a's reading will wait half way
    stages.reported["reading"].clear()
    stages.go["healing"].set()
    _until(queue, lambda: queue.state(b) is None)
    assert list(queue._times["healing"]) == [20.0] and not queue._spent
    # the next stage is a's: b's last reports, come late, are not taken for it
    _until(queue, lambda: queue.state(a) == "reading")
    sink.put((b, "healing", time.time(), 1.0, "done"))
    assert stages.reported["reading"].wait(5)
    queue.poll()
    p = queue.snapshot()["progress"]
    assert (p["fraction"], p["text"]) == (0.5, "frame 30 of 60")
    stages.go["reading"].set()
    _drain(queue)
    assert queue.snapshot()["progress"] is None and queue.snapshot()["queued"] == []


def test_a_late_report_of_an_earlier_run_of_the_same_stage_is_not_taken(tmp_path, monkeypatch):
    sink = Queue()
    monkeypatch.setattr(healer, "_PROGRESS", sink)
    sid = _solve(tmp_path, "20261219_100000")
    stages = Reporting()
    queue = _queue(tmp_path, stages, progress=sink)
    old = time.time()  # made before this run was handed to the worker
    queue.add(sid)
    queue.poll()
    assert stages.reported["healing"].wait(5)
    sink.put((sid, "healing", old, 0.95, "verifying"))  # the run before's, come late
    queue.poll()
    p = queue.snapshot()["progress"]
    assert (p["fraction"], p["text"], p["step"]) == (0.5, "verifying", "verifying")
    stages.go["healing"].set()
    _drain(queue)


def test_once_checking_the_step_does_not_go_back(tmp_path, monkeypatch):
    sink = Queue()
    monkeypatch.setattr(healer, "_PROGRESS", sink)
    sid = _solve(tmp_path, "20261219_100000")
    stages = Reporting()
    queue = _queue(tmp_path, stages, progress=sink)
    queue.add(sid)
    queue.poll()
    assert stages.reported["healing"].wait(5)
    queue.poll()
    p, made = queue.snapshot()["progress"], queue._run.made
    assert (p["fraction"], p["step"]) == (0.5, "verifying")
    sink.put((sid, "healing", made, 0.6, "pass 1 of 3 · from the live reading"))
    sink.put((sid, "healing", made, 0.55, "behind"))  # never back
    queue.poll()
    p = queue.snapshot()["progress"]
    assert (p["fraction"], p["step"]) == (0.6, "verifying")
    stages.go["healing"].set()
    _drain(queue)


@pytest.mark.parametrize(
    "answers, retry, made",
    [
        ([0.99, 0.99], False, 2),  # explained well: the video's moves and the live ones
        ([0.80, 0.80, 0.90, 0.80], False, 4),  # poorly: two more ways
        ([0.80, 0.80, 0.99], False, 3),  # the first of them explains it well
        ([None, None, None, None, 0.99], False, 5),  # nothing solved until the live reading
        ([0.90] * 7, "unsure", 7),  # a surer one is looked for: every attempt there is
    ],
)
def test_one_bar_for_all_attempts(tmp_path, monkeypatch, answers, retry, made):
    """However many attempts a healing takes, its progress only grows, and once there is an
    answer the rest is checking it."""
    record = SolveRecord(MOVES, start_state=SOLVED)
    if retry:
        record.healing = {"status": "unsure", "models": MODELS.name}
    path = SolveHistory(tmp_path).add(record, _trace())
    _trace(models="turn_v6 + seq_v4 tta").save(video_trace_path(path))
    monkeypatch.setattr(healer, "with_stickers", lambda live, video: live)
    left, reports = list(answers), Queue()
    monkeypatch.setattr(healer, "_PROGRESS", reports)
    monkeypatch.setattr(healer, "PROGRESS_EVERY", 0.0)
    first = Progress.__init__.__defaults__
    monkeypatch.setattr(Progress.__init__, "__defaults__", (0.0, *first[1:]))

    def fake_heal(record, trace, settings=None, progress=None):
        for f, text in ((0.0, "preparing"), (0.5, "pass 1 of 3"), (0.95, "verifying")):
            progress(f, text)
        got = left.pop(0)
        stats = {} if got is None else {"explained": got}
        return Healing(record.moves, 0.5, got is not None, "", stats=stats)

    monkeypatch.setattr(heal_module, "heal", fake_heal)
    healer.heal_stage(str(path), MODELS, retry=bool(retry))
    assert len(answers) - len(left) == made
    got = [reports.get_nowait() for _ in range(reports.qsize())]
    assert len({r[2] for r in got}) == 1  # one Progress
    fractions = [r[3] for r in got]
    assert fractions == sorted(fractions) and 0.75 < fractions[-1] < 1.0
    checking = [r[4].startswith("verifying") for r in got]
    solved = next(i for i, x in enumerate(answers) if x is not None)
    assert checking.index(True) == min(3 * (solved + 1), len(got) - 1) and all(
        checking[checking.index(True) :]
    )


def test_time_stopped_for_an_attempt_does_not_count(tmp_path, monkeypatch):
    sink, now, attempt = Queue(), [0.0], [False]
    monkeypatch.setattr(healer, "_PROGRESS", sink)
    sid = _solve(tmp_path, "20261219_100000")
    stages = Reporting()
    queue = _queue(tmp_path, stages, clock=lambda: now[0], progress=sink,
                   paused=lambda: attempt[0])  # fmt: skip
    queue._signal = lambda sig: True  # as if a worker process were stopped and let go
    queue.add(sid)
    queue.poll()
    assert stages.reported["healing"].wait(5)
    now[0], attempt[0] = 10.0, True
    queue.poll()  # an attempt begins: stopped at 10 s
    now[0] = 70.0
    snap = queue.snapshot()
    assert snap["paused"] and snap["progress"]["elapsed"] == 10.0
    attempt[0] = False
    queue.poll()  # let go at 70 s
    now[0] = 75.0
    assert queue.snapshot()["progress"]["elapsed"] == 15.0
    stages.go["healing"].set()
    _drain(queue)
    assert list(queue._times["healing"]) == [15.0]


def test_healing_times_of_the_records_set_the_first_estimates(tmp_path):
    for k, seconds in enumerate((60.0, 90.0, 300.0)):
        sid = _solve(tmp_path, f"2026121{k}_100000")
        record = SolveRecord.load(tmp_path / f"{sid}.json")
        record.healing = {"status": "unsure", "models": MODELS.name, "seconds": seconds}
        record.save(tmp_path / f"{sid}.json")
    queue = _queue(tmp_path, Stages())
    queue.scan()
    assert queue.expect("healing") == 90.0 and queue.expect("reading") == EXPECT["reading"]


def _reporting(path, models, note=None):
    """A healing stage in a real process: reports its progress for about two seconds."""
    progress = progress_for(path, "healing")
    for i in range(200):
        progress(i / 200, f"step {i} of 200")
        time.sleep(0.01)
    return {"healed": None, "healing": {"status": "failed", "note": "reported"}}


def test_a_worker_processs_progress_reaches_the_snapshot(tmp_path):
    sid = _solve(tmp_path, "20261219_100000")
    queue = HealQueue(tmp_path, heal=_reporting, can_read=lambda: False)
    seen, done = [], []
    try:
        queue.add(sid)
        deadline = time.monotonic() + 60
        while not done and time.monotonic() < deadline:
            done = queue.poll()
            p = queue.snapshot()["progress"]
            if p is not None and p["fraction"] > 0:
                seen.append((p["fraction"], p["text"]))
            time.sleep(0.05)
    finally:
        queue.finish(5)
    assert done and done[0][1]["healing"]["note"] == "reported"
    fractions = [f for f, _ in seen]
    assert len(set(fractions)) >= 3 and fractions == sorted(fractions)
    assert all(text.startswith("step ") for _, text in seen)


# ------------------------------------------------------------------ retries
def test_a_retry_tries_other_settings_until_one_reaches_solved(tmp_path, monkeypatch):
    record = SolveRecord(MOVES, start_state=SOLVED)
    path = SolveHistory(tmp_path).add(record, _trace())
    _trace(models="turn_v6 + seq_v4 tta").save(video_trace_path(path))  # covers the solve
    seen = []

    def fake_heal(record, trace, settings=None, progress=None):
        seen.append(("video" if "tta" in trace.models else "live", settings.chain))
        if progress is not None:
            progress(0.5, "pass 1 of 3")
        solves = not settings.chain  # only healing 4.0's assumptions reach solved
        return Healing(record.moves, 0.5, solves, "healed" if solves else "failed")

    monkeypatch.setattr(heal_module, "heal", fake_heal)
    out = healer.heal_stage(str(path), MODELS)  # the usual healing: video, then live
    assert seen == [("video", True), ("live", True)] and out["healing"]["status"] == "failed"
    assert "retried" not in out["healing"] and out["healing"]["source"] == "video"
    seen.clear()
    reports = Queue()
    monkeypatch.setattr(healer, "_PROGRESS", reports)
    out = healer.heal_stage(str(path), MODELS, retry=True)
    assert seen == [("video", True), ("live", True), ("video", False)]
    info = out["healing"]
    assert info["status"] == "unsure" and info["source"] == "video" and info["retried"]
    assert info["note"].endswith("healed on retry: healing 4.0's assumptions")
    got = [reports.get_nowait() for _ in range(reports.qsize())]
    texts = [r[4] for r in got]
    assert texts[0] == "pass 1 of 3" and "pass 1 of 3 · healing 4.0's assumptions" in texts
    assert len({r[2] for r in got}) == 1  # one Progress for all: the bar goes on
    seen.clear()  # without a video: no other reading to try
    video_trace_path(path).unlink()
    healer.heal_stage(str(path), MODELS, retry=True)
    assert seen == [("live", True), ("live", False)]


def test_a_retry_of_an_unsure_solve_keeps_a_verified_healing_else_the_surest(tmp_path, monkeypatch):
    record = SolveRecord(MOVES, start_state=SOLVED, healing={"status": "unsure"})
    path = SolveHistory(tmp_path).add(record, _trace())
    _trace(models="turn_v6 + seq_v4 tta").save(video_trace_path(path))
    seen, results = [], {}

    def fake_heal(record, trace, settings=None, **kw):
        key = ("video" if "tta" in trace.models else "live", settings.chain)
        seen.append(key)
        confidence, solves, verified = results[key]
        return Healing(record.moves, confidence, solves, "note", verified=verified)

    monkeypatch.setattr(heal_module, "heal", fake_heal)

    def retry(*rows):
        seen.clear()
        keys = [("video", True), ("live", True), ("video", False), ("live", False)]
        results.update(zip(keys, rows, strict=True))
        return healer.heal_stage(str(path), MODELS, retry=True)["healing"]

    # an unsolved one never wins, however confident; a surer one does
    info = retry((0.4, True, False), (0.9, False, False), (0.6, True, False), (0.5, True, False))
    assert len(seen) == 4 and info["confidence"] == 0.6 and info["source"] == "video"
    assert info["note"].endswith("healed on retry: healing 4.0's assumptions") and info["retried"]
    # none surer: the usual healing stays
    info = retry((0.5, True, False), (0.5, True, False), (0.5, True, False), (0.2, True, False))
    assert len(seen) == 4 and info["source"] == "video" and info["note"] == "note"
    # a verified one wins and ends the search
    info = retry((0.6, True, False), (0.3, True, True), (0.9, True, False), (0.9, True, False))
    assert len(seen) == 2 and info["status"] == "verified" and info["source"] == "live"


# ------------------------------------------------------------------ pausing a real worker
def _write_count(path, i):
    """In one step: a worker stopped in the middle of a plain write leaves an empty file."""
    part = Path(path).with_suffix(".part")
    part.write_text(str(i))
    part.replace(Path(path).with_suffix(".count"))


def _count(path, models, note=None):
    """A stage in a real process: counts in a file for about two seconds."""
    for i in range(200):
        _write_count(path, i)
        time.sleep(0.01)
    return {"healed": None, "healing": {"status": "failed", "note": "counted"}}


def test_the_worker_is_stopped_while_paused(tmp_path):
    sid = _solve(tmp_path, "20261219_100000")
    attempt = [False]
    queue = HealQueue(tmp_path, heal=_count, can_read=lambda: False, paused=lambda: attempt[0])
    try:
        queue.add(sid)
        queue.poll()
        counter = tmp_path / f"{sid}.count"
        deadline = time.monotonic() + 30
        while not counter.exists() and time.monotonic() < deadline:  # the worker starts
            time.sleep(0.05)
        assert counter.exists() and queue._pid.value > 0
        queue.pause()
        time.sleep(0.1)
        before = counter.read_text()
        time.sleep(0.4)
        assert counter.read_text() == before  # stopped
        queue.poll()  # not paused any more: it goes on
        deadline = time.monotonic() + 30
        while counter.read_text() == before and time.monotonic() < deadline:
            time.sleep(0.05)
        assert counter.read_text() != before
        done = _drain(queue, rounds=1000)
        assert done[0][1]["healing"]["note"] == "counted"
    finally:
        queue.finish(5)


def _slow_then_quick(path, models, note=None):
    """A stage in a real process: a solve with a ``.slow`` file beside it takes a minute."""
    slow = Path(path).with_suffix(".slow").exists()
    for i in range(6000 if slow else 1):
        _write_count(path, i)
        time.sleep(0.01)
    return {"healed": None, "healing": {"status": "failed", "note": "counted"}}


def test_a_solve_taken_out_while_healed_ends_its_worker_and_the_next_starts(tmp_path):
    slow, quick = _solve(tmp_path, "20261219_100000"), _solve(tmp_path, "20261219_110000")
    (tmp_path / f"{slow}.slow").touch()
    queue = HealQueue(tmp_path, heal=_slow_then_quick, can_read=lambda: False)
    try:
        queue.add(slow)
        queue.add(quick)
        queue.poll()
        deadline = time.monotonic() + 30
        while not (tmp_path / f"{slow}.count").exists() and time.monotonic() < deadline:
            time.sleep(0.05)
        pid = queue._pid.value
        assert pid > 0 and queue.state(slow) == "healing"
        queue.pause()  # stopped for an attempt: it is ended all the same
        (tmp_path / f"{slow}.json").unlink()  # deleted
        queue.remove(slow)
        assert queue.state(slow) is None and queue.waiting() == [quick]
        time.sleep(0.5)
        with pytest.raises(ProcessLookupError):
            os.kill(pid, 0)
        done = _drain(queue, rounds=4000)  # a new worker heals the next one
        assert [p.stem for p, _ in done] == [quick] and queue._pid.value not in (0, pid)
    finally:
        queue.finish(5)


def test_a_worker_stopped_at_close_is_ended(tmp_path):
    sid = _solve(tmp_path, "20261219_100000")
    queue = HealQueue(tmp_path, heal=_count, can_read=lambda: False)
    queue.add(sid)
    queue.poll()
    deadline = time.monotonic() + 30
    while not queue._pid.value and time.monotonic() < deadline:
        time.sleep(0.05)
    pid = queue._pid.value
    queue.pause()
    assert queue.finish(0.2) == []
    time.sleep(0.5)
    with pytest.raises(ProcessLookupError):
        os.kill(pid, 0)
    assert queue.poll() == [] and queue._executor is None  # closed: nothing starts again
    assert HealQueue(tmp_path).waiting() == [sid]  # waits for the next start
