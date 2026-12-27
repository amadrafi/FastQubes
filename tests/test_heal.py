import json
from dataclasses import replace

import numpy as np
import pytest

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.data.cfop import fake_sightings, fake_trace, simulate_solve
from mlcube.moves import heal as H
from mlcube.moves.heal import Settings, canonical, heal, settled, spelling, verify
from mlcube.moves.hold import Hold
from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import FACES, apply_move, apply_sequence

FAST = Settings(window=400, widest=2000, beam=400, passes=1)


@pytest.fixture(scope="module")
def solve():
    return simulate_solve(np.random.default_rng(11))


def record_of(solve, moves, **kw) -> SolveRecord:
    kw = {"start_state": solve.start_state, "hold": solve.hold, "view": "overhead",
          "solved": True} | kw  # fmt: skip
    return SolveRecord(moves=moves, **kw)


def timed(text: str, gap: float = 0.5) -> list[TimedMove]:
    return [TimedMove(m, i * gap, i * gap + 0.1) for i, m in enumerate(parse_sequence(text))]


def test_canonical_spelling():
    assert canonical("U U".split()) == canonical(["U2"])
    assert canonical("U D R".split()) == canonical("D U R".split())
    assert canonical("R U U' R'".split()) == ()
    assert canonical("R L".split()) != canonical("R U".split())


def test_spelling_tells_what_canonical_merges():
    """Healed moves become training labels: six D are not six D', nor three D2."""
    assert canonical(timed("D D D D D D")) == canonical(timed("D' D' D' D' D' D'"))
    assert spelling(timed("D D D D D D")) != spelling(timed("D' D' D' D' D' D'"))
    assert spelling(timed("U D R")) == spelling(timed("D U R"))
    assert spelling(timed("U U", gap=0.12)) == spelling(timed("U2"))  # quick flicks: a double
    assert spelling(timed("U U", gap=1.0)) != spelling(timed("U2"))
    # how the solved cube ends up held does not matter
    assert spelling(timed("R U y")) == spelling(timed("R U"))
    assert spelling(timed("R Dw'")) == spelling(timed("R U'")) == settled("R U' x".split())


def test_right_moves_are_kept(solve):
    healing = heal(record_of(solve, solve.moves), settings=FAST)
    assert healing.solves and healing.fixes == 0
    assert spelling(healing.moves) == spelling(solve.moves)
    assert "solved as heard" in healing.note
    assert not healing.verified  # no colours seen: nothing to verify against


def test_a_wrong_missed_and_invented_move_are_healed(solve):
    moves = list(solve.moves)
    m = moves[20]
    moves[20] = TimedMove(Move(m.move.base, {1: 3, 3: 1, 2: 1}[m.move.turns]), m.start, m.end)
    del moves[33]
    moves.insert(10, TimedMove(Move("D"), moves[9].end + 0.01, moves[9].end + 0.05))
    healing = heal(record_of(solve, moves), settings=FAST)
    assert healing.solves and record_of(solve, moves).solves(healing.moves)
    # the same turns of the cube; with no trace, "R L' R'" with R missed may be read as "L'"
    assert canonical(healing.moves) == canonical(solve.moves)
    assert {c.kind for c in healing.changes} >= {"changed", "removed"} and healing.fixes >= 3
    assert all(a.start <= b.start for a, b in zip(healing.moves, healing.moves[1:], strict=False))


def test_without_a_hold_all_are_tried(solve):
    healing = heal(record_of(solve, solve.moves, hold=None), settings=FAST)
    assert healing.solves and Hold.parse(healing.hold) == solve.hold


def test_from_probabilities_and_sightings(solve):
    rng = np.random.default_rng(2)
    trace = fake_trace(solve.moves, 0.0, rng)
    trace.sightings = fake_sightings(solve, rng)
    healing = heal(record_of(solve, solve.moves), trace, FAST)
    assert healing.solves and spelling(healing.moves) == spelling(solve.moves)
    v = healing.verification
    assert v["checkpoints"] > 5 and v["contradictions"] == 0 and v["margin"] > 0
    assert healing.status in ("verified", "unsure")
    # the chance that the cube went otherwise is what the rivals' calibrated odds add up to
    other = [x for x in healing.rivals if x.apart]
    assert v["risk"] == pytest.approx(sum(np.exp(-x.odds(FAST)) for x in other), rel=1e-2)
    assert healing.verified == (v["risk"] <= FAST.risk and not v["short"] and not v["crowded"])
    assert 0 <= v["certain"] <= 1 and v["unsure_moves"] <= len(healing.moves)


def test_progress_is_told_and_never_goes_back(solve):
    rng = np.random.default_rng(2)
    trace = fake_trace(solve.moves, 0.0, rng)
    trace.sightings = fake_sightings(solve, rng)
    told = []
    plain = heal(record_of(solve, solve.moves), trace, FAST)
    healing = heal(record_of(solve, solve.moves), trace, FAST,
                   progress=lambda f, text: told.append((f, text)))  # fmt: skip
    fractions = [f for f, _ in told]
    assert fractions == sorted(fractions) and 0.0 <= min(fractions) and max(fractions) <= 1.0
    assert told[0] == (0.0, "preparing") and told[-1] == (H.SEARCHED, "verifying")
    texts = [text for _, text in told[1:-1]]
    assert all(t.startswith("pass 1 of 1 · ") for t in texts)
    assert any("back from solved, stretch" in t for t in texts)
    n = healing.stats["stretches"]
    assert texts[-1].endswith(f"stretch {n} of {n}")
    assert spelling(healing.moves) == spelling(plain.moves)  # the same answer, told or not
    assert healing.verified == plain.verified
    unsolved, told = simulate_solve(np.random.default_rng(13)), []
    failed = heal(record_of(solve, []), fake_trace(unsolved.moves, 0.0, rng), FAST,
                  progress=lambda f, text: told.append((f, text)))  # fmt: skip
    assert not failed.solves and [f for f, _ in told] == sorted(f for f, _ in told)
    assert "verifying" not in [text for _, text in told]


def test_progress_over_several_passes(monkeypatch):
    class Search:  # three stretches back, four forward, in every pass
        progress = None

        def run(self):
            for i in range(1, 4):
                self.progress("back", i, 3)
            for j in range(1, 5):
                self.progress("forward", j, 4)

        def relist(self, w, width):
            pass

        def solved(self):
            return False

    monkeypatch.setattr(H, "_too_short", lambda search, s: [("stretch", 10)])
    told = []
    t0 = H.clock.perf_counter()
    out = H._search(Search(), Settings(passes=3), t0, lambda f, text: told.append((f, text)))
    fractions = [f for f, _ in told]
    assert out == {"passes": 3} and fractions == sorted(fractions)
    assert fractions[-1] == pytest.approx(H.SEARCHED)
    assert (pytest.approx(H.SEARCHED / 2), "pass 2 of 3 · listing readings again") in told
    assert told[-1][1] == "pass 3 of 3 · stretch 4 of 4"
    assert H._pass_share(1, 1) == (0.0, H.SEARCHED)


def test_calibrated_odds():
    x = H.Rival(behind=10.0, colour=4.0, read=5.0, apart=True, spelling=())
    s = Settings(trace_scale=0.5, colour_scale=0.8)
    assert x.odds(s) == pytest.approx(0.5 * 6.0 + 0.8 * 4.0)


def test_reading_mistakes_healed_between_checkpoints(solve):
    rng = np.random.default_rng(3)
    trace = fake_trace(solve.moves, 0.3, rng)
    trace.sightings = fake_sightings(solve, rng)
    healing = heal(record_of(solve, []), trace, Settings(window=1500, beam=1500, passes=1))
    assert healing.solves and spelling(healing.moves) == spelling(solve.moves)


def test_nothing_to_heal_from(solve):
    assert heal(record_of(solve, solve.moves, solved=False), settings=FAST) is None
    assert heal(record_of(solve, solve.moves, start_state=None), settings=FAST) is None


def test_moves_of_another_solve_are_not_passed_off_as_healed(solve):
    other = simulate_solve(np.random.default_rng(12))
    healing = heal(record_of(solve, other.moves), settings=FAST)
    assert not healing.solves and healing.confidence == 0 and not healing.verified
    assert healing.note.startswith("could not be matched") and healing.status == "failed"
    assert [m.move for m in healing.moves] == [m.move for m in other.moves]


def test_no_solved_state_with_a_trace_is_a_failure_not_a_crash(solve):
    rng = np.random.default_rng(4)
    other = simulate_solve(np.random.default_rng(13))
    trace = fake_trace(other.moves, 0.0, rng)
    healing = heal(record_of(solve, []), trace, FAST)
    assert healing is not None and not healing.solves and healing.status == "failed"


def test_result_goes_into_the_record(solve, tmp_path):
    record = record_of(solve, solve.moves)
    healing = heal(record, settings=FAST)
    record.healed, record.healing = healing.moves, healing.to_dict()
    json.dumps(record.healing)
    record.save(tmp_path / "s.json")
    back = SolveRecord.load(tmp_path / "s.json")
    assert back.solves() and back.healing["note"] == healing.note
    assert {"confidence", "solves", "changes", "note", "verified", "status",
            "verification"} <= set(back.healing)  # fmt: skip
    assert back.healing["version"] == H.VERSION


def test_another_end_than_solved(solve):
    """A drill of known moves ends where its moves take it: heal towards that state."""
    truth = solve.moves[:30]
    held = apply_sequence(solve.hold.orient(solve.start_state), [m.move for m in truth])
    end = apply_sequence(held, invert_sequence(parse_sequence(Hold.of(held).rotations)))
    moves = list(truth)
    m = moves[12]
    moves[12] = TimedMove(Move(m.move.base, {1: 3, 3: 1, 2: 1}[m.move.turns]), m.start, m.end)
    healing = heal(record_of(solve, moves), settings=FAST, target=end)
    assert healing.solves and spelling(healing.moves) == spelling(truth)
    assert not heal(record_of(solve, truth), settings=FAST).solves  # it does not end solved


def test_verify_a_move_list(solve):
    rng = np.random.default_rng(2)
    trace = fake_trace(solve.moves, 0.0, rng)
    trace.sightings = fake_sightings(solve, rng)
    record = record_of(solve, solve.moves)
    good = verify(record, trace, solve.moves, FAST)
    assert good["solves"] and good["same_as_healing"]
    bad = verify(record, trace, solve.moves[:-3], FAST)
    assert not bad["verified"] and not bad["same_as_healing"]


def test_index_matching_finds_what_brute_force_finds():
    rng = np.random.default_rng(0)
    cols = rng.integers(0, 6, (300, 54)).astype(np.uint8)
    at = rng.integers(0, 54, (40, 9))
    seen = rng.integers(0, 6, 9)
    cols[17, at[5]] = seen  # an exact match
    cols[200, at[7]] = seen
    cols[200, at[7][3]] = (seen[3] + 1) % 6  # one sticker off
    rows, cands = H._matches(cols, at, seen)
    wrong = (cols[:, at] != seen[None, None]).sum(-1)  # (rows, cands)
    want = set(zip(*np.nonzero(wrong <= 1), strict=True))
    assert set(zip(rows.tolist(), cands.tolist(), strict=True)) == want
    assert (17, 5) in want and (200, 7) in want


def test_listing_merges_equal_readings_and_finds_the_truth(solve):
    rng = np.random.default_rng(5)
    trace = fake_trace(solve.moves[:8], 0.0, rng)
    s = Settings()
    slots = H.slots_from_trace(trace, H.SolverView("overhead"), s)
    windows = H._windows(slots, [], (float(trace.times[0]), float(trace.times[-1])), s)
    positions = [p for w in windows for p in w.positions]
    c = H._enumerate(positions, s, 2000, H._language_models("cfop"))
    seqs = [tuple(int(m) for m in row if m != H.NO_MOVE) for row in c.moves]
    assert len(set(seqs)) == len(seqs)
    assert tuple(H.MOVE_INDEX[m.move] for m in solve.moves[:8]) in seqs[:3]


def test_trace_round_trip_keeps_what_healing_reads(solve, tmp_path):
    rng = np.random.default_rng(6)
    trace = fake_trace(solve.moves, 0.2, rng)
    trace.sightings = fake_sightings(solve, rng, strip=True)
    trace.save(tmp_path / "t.npz")
    back = SolveTrace.load(tmp_path / "t.npz")
    s = Settings()
    slots = H.slots_from_trace(back, H.SolverView("overhead"), s)
    points = H.checkpoints(back, slots, s)
    assert len(points) > 5 and any(p.clear for p in points)
    assert any(len(p.facelets) > 9 for p in points)  # the side strip was used


def test_stickers_nobody_saw_count_neither_way(solve):
    """A drill's start is known only where it was seen: those stickers show no colour."""
    from mlcube.data import cfop

    seen = "".join("?" if 27 <= i < 36 and i != 31 else c for i, c in enumerate(solve.start_state))
    unknown = cfop.unknown_stickers(solve.start_state, seen)
    assert unknown.sum() == 8  # the bottom face but its centre
    cols = cfop.colours(cfop.from_facelets(solve.start_state)[None], unknown)[0]
    assert (cols[27:36] == cfop.UNKNOWN).sum() == 8 and cols[31] == 3
    assert (cols[:27] != cfop.UNKNOWN).all() and (cols[36:] != cfop.UNKNOWN).all()
    rng = np.random.default_rng(2)
    trace = fake_trace(solve.moves, 0.0, rng)
    trace.sightings = fake_sightings(solve, rng)
    record = record_of(solve, solve.moves)
    healing = heal(record, trace, FAST, seen=solve.start_state)  # nothing unknown: the same
    assert spelling(healing.moves) == spelling(heal(record, trace, FAST).moves)
    healing = heal(record, trace, FAST, seen=seen)
    assert healing.solves and spelling(healing.moves) == spelling(solve.moves)


def _checkpoint(readings: list[int], sure: float = 0.99, source: str = "video") -> H.Checkpoint:
    """A checkpoint of len(readings) sightings, each reading sticker 0 as that colour."""
    from mlcube.moves.hold import Sighting

    sightings = []
    for i, c in enumerate(readings):
        up = np.full((9, 6), np.log((1 - sure) / 5))
        up[np.arange(9), [c] + [0] * 8] = np.log(sure)
        sightings.append(Sighting(0.5 + 0.02 * i, np.full(24, -np.log(24)), up))
    n = len(sightings)
    trace = SolveTrace(times=np.linspace(0, 1, 61), probs=np.eye(55)[np.zeros(61, int)],
                       sightings=sightings, source=source)  # fmt: skip
    (point,) = H.checkpoints(trace, [], Settings())
    assert point.sightings == n
    return point


def test_a_checkpoint_contradicts_only_where_sightings_agree():
    """One sure sighting is wrong 3-15% of the time (fitted on drills): it never contradicts.
    Six that agree do."""
    right = np.zeros(9, int)
    wrong = right.copy()
    wrong[0] = 2
    one = _checkpoint([0])
    assert not one.clear and one.contradictions(wrong) == 0
    six = _checkpoint([0] * 6)
    assert six.clear and six.contradictions(wrong) == 1 and six.contradictions(right) == 0
    assert six.contradictions(np.r_[6, right[1:]]) == 0  # a colour nobody knows
    split = _checkpoint([0, 0, 0, 2, 2, 2])
    assert split.firm[0] == 0 and split.sure[0] < 0.7
    # the more sightings agree, the more a mismatch costs
    cost = [p.best_fit() - p.fit(wrong[None], np.zeros(1, int))[0] for p in (one, six)]
    assert cost[0] < cost[1]


def test_last_layer_found_and_the_solvers_own_learned():
    from mlcube.data.cfop import HOME as home
    from mlcube.data.cfop import OLL, PLL, sequence_permutation, stage_of, to_facelets

    for seed in range(4):
        sv = simulate_solve(np.random.default_rng(seed))
        parts = H.last_layer_parts(record_of(sv, sv.moves), sv.moves)
        known = {a for t in (OLL, PLL) for algs in t.values() for a in algs}
        assert parts and all(alg in known for _, alg in parts)
    # an algorithm in no table: the T permutation for the left hand; solves ending with it
    own = H.cfop.mirrored(PLL["T"][0])
    hold = Hold("D", "F")
    solves = []
    for auf in ("", "U"):
        perm, h = sequence_permutation(H.cfop._tidy(f"{own} {auf}"), H.HOLD_INDEX[hold])
        inv = np.argsort(perm)  # the case the moves solve
        start = to_facelets(inv[home].astype(np.uint8))
        assert stage_of(inv[home][None].astype(np.uint8), np.array([H.HOLD_INDEX[hold]]))[0] >= 5
        record = SolveRecord(moves=[], start_state=start, hold=hold, view="overhead", solved=True)
        moves = timed(H.cfop._tidy(f"{own} {auf}"))
        assert record.solves(moves)
        solves.append((record, moves, str(hold), False))
    once = H.learn_algorithms(solves[:1])
    assert once["learned"] == [] and len(once["candidates"]) == 1
    twice = H.learn_algorithms(solves)
    (alg,) = twice["learned"]
    assert twice["new"] == [alg]
    assert H.learn_algorithms(solves[:1] + [(*solves[0][:3], True)])["learned"] == [alg]
    algs, _, _ = H._last_layer((alg,))
    assert tuple(H.MOVE_INDEX[m] for m in parse_sequence(alg)) in algs


def test_a_cross_the_reader_missed_is_healed_from_the_stage_it_must_finish(solve):
    """People do the cross in one fast go and the reader hears little of it: healing offers
    every near-shortest cross and keeps the one the colours after it show."""
    rng = np.random.default_rng(4)
    crossed = solve.stages[0][1]
    heard = solve.moves[:1] + solve.moves[crossed:]  # all but the first cross move unheard
    trace = fake_trace(heard, 0.0, rng)
    trace.sightings = fake_sightings(solve, rng)
    healing = heal(record_of(solve, []), trace, Settings(window=1500, beam=1500, passes=1))
    assert healing.solves and spelling(healing.moves) == spelling(solve.moves)


def test_the_cross_is_judged_at_the_pause_a_cross_shows_not_at_a_look_before_it(solve):
    """People stop mid-cross too: the cross is judged at the first pause whose colours a cross
    from the start state shows, and states without a cross are not marked down before it."""
    rng = np.random.default_rng(5)
    crossed = solve.stages[0][1]
    mid = crossed // 2

    def later(moves, after, by):
        return [replace(m, start=m.start + by, end=m.end + by) if i >= after else m
                for i, m in enumerate(moves)]  # fmt: skip

    moves = later(later(solve.moves, mid, 0.8), crossed, 0.8)  # a look mid-cross, then a pause
    paused = replace(solve, moves=moves)
    trace = fake_trace(moves, 0.0, rng)
    trace.sightings = fake_sightings(paused, rng)
    search, _ = H._prepare(record_of(paused, []), trace, Settings(passes=1), None)
    assert moves[crossed - 1].end <= search.cross_at < moves[crossed].start
    look = [p for p in search.points if search._paused(p) and p.end <= moves[mid].start]
    assert look and not any(search._judged(p) for p in look)


def _sighting(t: float, hold: str) -> H.Sighting:
    p = np.full(24, 0.01 / 23)
    p[H.HOLD_INDEX[Hold(hold[0], hold[1])]] = 0.99
    return H.Sighting(t, np.log(p))


def test_a_tilt_to_look_is_not_a_move_and_its_colours_are_not_the_top():
    trace = SolveTrace(np.arange(0, 3, 1 / 60), np.zeros((180, 55)))
    trace.sightings = [_sighting(t, "DF") for t in np.arange(0, 1.0, 0.05)]
    trace.sightings += [_sighting(t, "FU") for t in np.arange(1.0, 1.28, 0.05)]  # tipped back
    trace.sightings += [_sighting(t, "DF") for t in np.arange(1.3, 3.0, 0.05)]
    x = H.MOVES.index(Move("x"))
    slots = [H.Slot(1.05, 1.1, np.zeros(H.N_MOVES), np.log(0.9), np.log(0.1), x)]
    spans = H.tilts(trace, slots, Settings())
    assert len(spans) == 1 and spans[0][0] < 1.0 < 1.3 <= spans[0][1] + 1e-9
    seen, slots = H._untilted(trace, slots, Settings())
    assert all(str(s.hold)[0] == "D" for s in seen.sightings)
    assert np.exp(slots[0].real) == pytest.approx(Settings().tilt_real)
    # a turn of a layer heard in between: the tilt itself, misread (made unlikely, not ruled
    # out); three: a real change (the x, heard with the same top before and after it, still did
    # nothing)
    turn = H.Slot(1.1, 1.15, np.zeros(H.N_MOVES), 0.0, -9.0, H.MOVES.index(Move("R")))
    assert H.tilts(trace, [*slots, turn], Settings()) == spans
    _, again = H._untilted(trace, [*slots, turn], Settings())
    assert np.exp(again[1].real) == pytest.approx(Settings().tilt_real)
    more = [replace(turn, start=t, end=t + 0.03) for t in (1.12, 1.16, 1.2)]
    assert all(b <= 1.1 + 1e-9 for _, b in H.tilts(trace, [*slots, *more], Settings()))


def _top(t: float, colours: list[int], hold: str = "DF") -> H.Sighting:
    x = _sighting(t, hold)
    up = np.full((9, 6), np.log(0.01 / 5))
    up[np.arange(9), colours] = np.log(0.99)
    return H.Sighting(t, x.hold_logp, up)


def test_a_look_at_the_back_slots_is_not_a_move():
    # the cube turned about the vertical to look at a back slot and back: the top's stickers
    # are seen turned a quarter, then exactly as before, and nothing is heard but a turn of the
    # top (the reader's guess at the cube turning)
    top = [1, 1, 2, 1, 3, 3, 1, 3, 0]
    turned = [top[i] for i in H._QUARTER]
    trace = SolveTrace(np.arange(0, 3, 1 / 60), np.zeros((180, 55)))
    trace.sightings = [_top(t, top) for t in np.arange(0, 1.0, 0.05)]
    trace.sightings += [_top(t, turned) for t in np.arange(1.0, 1.7, 0.05)]
    trace.sightings += [_top(t, top) for t in np.arange(1.9, 3.0, 0.05)]
    u = H.MOVES.index(Move("U"))
    slots = [H.Slot(1.75, 1.8, np.zeros(H.N_MOVES), np.log(0.9), np.log(0.1), u)]
    spans = H.tilts(trace, slots, Settings())
    assert len(spans) == 1 and spans[0][0] < 1.0 < 1.65 < 1.9 <= spans[0][1] + 1e-9
    seen, slots = H._untilted(trace, slots, Settings())
    assert not any(1.0 <= s.time < 1.7 for s in seen.sightings)
    assert np.exp(slots[0].real) == pytest.approx(Settings().tilt_real)
    # a turn of a layer heard in a quick look: the look itself, misread (a layer really turned
    # would have left the top otherwise); in a long one, or the top not as before: a change
    r = H.Slot(1.2, 1.25, np.zeros(H.N_MOVES), 0.0, -9.0, H.MOVES.index(Move("R")))
    assert H._looks(trace, [*slots, r], Settings())
    slow = SolveTrace(trace.times, trace.probs)
    slow.sightings = [s for s in trace.sightings if s.time < 1.7]
    slow.sightings += [_top(t, top) for t in np.arange(2.7, 3.0, 0.05)]
    assert H._looks(slow, slots, Settings()) and not H._looks(slow, [*slots, r], Settings())
    slow.sightings = [s for s in slow.sightings if s.time < 1.7]
    assert not H._looks(slow, slots, Settings())


def test_a_quick_tilt_heard_as_turns_of_layers_is_not_a_move():
    # tipped to see a back slot and set back, the top exactly as before: the reader heard the
    # tilt as turns of layers (R, L'), which did nothing
    top = [3, 3, 1, 3, 3, 2, 3, 0, 3]
    side = [2] * 9  # another face on top while tipped
    trace = SolveTrace(np.arange(0, 3, 1 / 60), np.zeros((180, 55)))
    trace.sightings = [_top(t, top) for t in np.arange(0, 1.0, 0.05)]
    trace.sightings += [_top(t, side, "RU") for t in np.arange(1.0, 1.4, 0.05)]
    trace.sightings += [_top(t, top) for t in np.arange(1.5, 3.0, 0.05)]
    heard = [
        H.Slot(t, t + 0.05, np.zeros(H.N_MOVES), np.log(0.9), np.log(0.1), H.MOVES.index(m))
        for t, m in ((1.05, Move.parse("R")), (1.42, Move.parse("L'")))
    ]
    spans = H.tilts(trace, heard, Settings())
    assert len(spans) == 1 and spans[0][0] < 1.0 and spans[0][1] >= 1.5 - 1e-9
    seen, slots = H._untilted(trace, heard, Settings())
    assert not any(1.0 <= s.time < 1.45 for s in seen.sightings)
    assert all(np.exp(sl.real) == pytest.approx(Settings().tilt_real) for sl in slots)


def test_the_cross_colour_is_taken_from_the_top_seen():
    # yellow on top through the solve: a white cross; white on top: a yellow one
    trace = SolveTrace(np.arange(0, 10, 1 / 60), np.zeros((600, 55)))
    slots = [H.Slot(t, t + 0.05, np.zeros(H.N_MOVES), 0.0, -9.0, 0) for t in np.arange(0, 9, 0.5)]
    trace.sightings = [_sighting(t, "DF") for t in np.arange(0, 10, 0.1)]
    assert H.cross_colour(trace, slots, Settings()) == "U"
    trace.sightings = [_sighting(t, "UF") for t in np.arange(0, 10, 0.1)]
    assert H.cross_colour(trace, slots, Settings()) == "D"
    assert H.cross_colour(trace, slots, Settings(cross_auto=False)) == "U"
    # no colour on top most of the time: as set
    trace.sightings = [_sighting(t, "UF" if t < 4.3 else "RF") for t in np.arange(0, 10, 0.1)]
    assert H.cross_colour(trace, slots, Settings(cross="F")) == "F"


def test_a_wider_pass_that_loses_the_solved_path_does_not_replace_it(monkeypatch):
    class Search:  # the first pass reaches solved, the second, wider one does not
        progress, runs = None, 0
        layers = [type("L", (), {"alpha": np.array([1.0])})()]

        def run(self):
            self.runs += 1

        def relist(self, w, width):
            pass

        def solved(self):
            return self.runs == 1

        def snapshot(self):
            return ("pass", self.runs)

        def restore(self, snap):
            self.restored = snap

    monkeypatch.setattr(H, "_too_short", lambda search, s: [("stretch", 10)])
    search = Search()
    H._search(search, Settings(passes=2), H.clock.perf_counter())
    assert search.runs == 2 and search.restored == ("pass", 1)


def test_stickers_read_through_the_pose_count_whatever_was_heard_beside_them(solve):
    """Every side counts, and a doubt of the move model's does not take a clear picture away."""
    trace = fake_trace(solve.moves, 0.0, np.random.default_rng(1))
    held = solve.hold.orient(solve.start_state)
    faces = np.full((54, 6), np.log(0.004))
    faces[np.arange(54), [FACES.index(c) for c in held]] = np.log(0.98)
    faces[27:45] = np.nan  # the bottom and the left are out of sight
    t = float(trace.times[0]) + 0.1
    trace.probs[:20] = 1 / trace.probs.shape[1]  # the model has no idea what happens here
    trace.sightings = [H.Sighting(t, np.full(24, -np.log(24)), faces[:9], faces)] * 3
    assert H.checkpoints(trace, [], H.Settings()) == []
    trace.stickers = "pose"
    (point,) = H.checkpoints(trace, [], H.Settings())
    assert set(point.facelets) == set(range(27)) | set(range(45, 54))


def test_an_answer_is_judged_by_the_pictures_it_explains(solve):
    states = [solve.hold.orient(solve.start_state)]
    for m in solve.moves:
        states.append(apply_move(states[-1], m.move))
    trace = fake_trace(solve.moves, 0.0, np.random.default_rng(1))
    trace.sightings = []
    for m, state in zip(solve.moves, states[1:], strict=True):
        faces = np.full((54, 6), np.nan)
        for f in (*range(9), *range(45, 51)):
            faces[f] = np.log(0.004)
            faces[f, FACES.index(state[f])] = np.log(0.98)
        trace.sightings.append(H.Sighting(m.end - 1e-3, np.full(24, -np.log(24)), None, faces))
    record = record_of(solve, solve.moves)
    assert H.explained(record, trace, solve.moves, solve.hold) == 1.0
    assert H.explained(record, trace, solve.moves, str(solve.hold)) == 1.0
    k = len(solve.moves) // 2  # a turn left out half way: nothing fits from there on
    k = next(i for i in range(k, len(solve.moves)) if solve.moves[i].move.base in "RLUDFB")
    without = solve.moves[:k] + solve.moves[k + 1 :]
    assert 0.3 < H.explained(record, trace, without, solve.hold) < 0.7


def test_the_view_the_video_shows_goes_before_the_one_set_by_hand(solve):
    trace = fake_trace(solve.moves, 0.0, np.random.default_rng(1))
    record = replace(record_of(solve, solve.moves), view="facing")
    assert H._view(record, trace).name == "facing" and H._view(record, None).name == "facing"
    trace.view = "overhead"
    assert H._view(record, trace).name == "overhead"


def test_calm_leaves_out_what_was_seen_where_a_move_was_heard(solve):
    trace = fake_trace(solve.moves, 0.0, np.random.default_rng(1))
    held = solve.hold.orient(solve.start_state)
    faces = np.full((54, 6), np.log(0.004))
    faces[np.arange(54), [FACES.index(c) for c in held]] = np.log(0.98)
    hold = np.full(24, -np.log(24))
    first = (solve.moves[0].start + solve.moves[0].end) / 2
    before = float(trace.times[0]) + 0.1
    trace.sightings = [H.Sighting(t, hold, faces[:9], faces) for t in (before, first)]
    trace.stickers = "pose"
    record = record_of(solve, solve.moves)
    points = {
        calm: H._prepare(record, trace, Settings(calm=calm, stages=False), None)[0].points
        for calm in (False, True)
    }
    assert sum(p.sightings for p in points[False]) == 2
    assert [p.time for p in points[True]] == [pytest.approx(before)]
