import random
from datetime import datetime

import numpy as np
import pytest

from mlcube.analytics.history import SolveHistory
from mlcube.analytics.solve import SolveRecord
from mlcube.moves.hold import Hold
from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import SOLVED, apply_move, apply_sequence
from mlcube.ui.replay import (
    DOWN,
    ESC,
    LEFT,
    NONE,
    RIGHT,
    UP,
    HistoryScreen,
    Player,
    Typesetter,
    display_spans,
    out_of_place,
    outcome,
)

SCRAMBLE = "R U F2 L' D B"


def timed(text: str, gap: float = 0.25, length: float = 0.1, t: float = 10.0) -> list[TimedMove]:
    out = []
    for m in parse_sequence(text):
        out.append(TimedMove(m, t, t + length))
        t += length + gap
    return out


AS_SCANNED = Hold()


def solve_record(moves: str, hold: Hold | None = AS_SCANNED, **kw) -> SolveRecord:
    """A record of the scrambled cube; ``SOLUTION`` solves it held as scanned."""
    m = timed(moves)
    return SolveRecord(moves=m, start=m[0].start if m else None,
                       start_state=apply_sequence(SOLVED, SCRAMBLE), hold=hold,
                       view="overhead", **kw)  # fmt: skip


SOLUTION = " ".join(str(m) for m in invert_sequence(parse_sequence(SCRAMBLE)))


# ---------- player ----------
def test_player_ends_in_the_state_the_moves_give():
    moves = timed("R U R' U' Rw x M2 y'")
    p = Player(moves, SOLVED)
    assert p.frame(p.finish).state == apply_sequence(SOLVED, "R U R' U' Rw x M2 y'")
    assert p.frame(p.begin).state == SOLVED and p.frame(p.begin).current is None


def test_overlapping_moves_still_end_right():
    rng = random.Random(3)
    moves, t = [], 0.0
    for m in parse_sequence("R U R' F' L D2 M E' S Rw' z U2 B"):
        d = rng.uniform(0.02, 0.2)
        moves.append(TimedMove(m, t, t + d))
        t += rng.uniform(-0.1, 0.1) + d  # many start before the last one ends
    p = Player(moves, SOLVED, t0=0.0)
    s, e = p.starts, p.ends
    assert np.all(s[1:] >= e[:-1] - 1e-12) and np.all(e >= s)
    want = SOLVED
    for k, m in enumerate(moves):
        want = apply_move(want, m.move)
        assert p.frame(float(e[k])).state == want


def test_short_turns_are_widened_into_free_time_only():
    moves = [TimedMove(Move.parse("R"), 1.0, 1.02), TimedMove(Move.parse("U"), 1.05, 1.07)]
    s, e = display_spans(moves, 0.0)
    assert e[0] - s[0] > 0.05 and e[0] <= s[1] and s[0] < 1.0
    assert (s[0] + e[0]) / 2 == pytest.approx(1.01, abs=0.03)  # still when it happened


def test_mid_move_and_pauses():
    moves = timed("R U", gap=1.0, length=0.4)
    p = Player(moves, SOLVED)
    mid = p.frame(0.2)
    assert mid.move == Move.parse("R") and 0.3 < mid.progress < 0.7 and mid.current == 0
    gap = p.frame(0.9)
    assert gap.move is None and gap.done == 1 and gap.current == 0


def test_transport_play_speed_step_scrub():
    moves = timed("R U F L D B", gap=0.3, length=0.2)
    p = Player(moves, SOLVED)
    p.play()
    p.tick(100.0)
    p.speed = 0.5
    p.tick(101.0)
    assert p.t == pytest.approx(p.begin + 0.5)
    p.step(1)
    assert not p.playing and p.frame().done == 1
    p.step(3)
    assert p.frame().done == 4
    p.step(-1)
    assert p.frame().done == 3
    p.seek(p.starts[3] + 0.05)  # mid-move: back goes to its start
    p.step(-1)
    assert p.frame().done == 3 and p.frame().move is None
    p.step(-10)
    assert p.t == p.begin
    p.scrub(1000.0)
    assert p.t == p.finish and p.frame().done == 6
    p.play()  # at the end: from the start again
    assert p.t == p.begin and p.playing
    p.tick(200.0)
    p.tick(300.0)
    assert p.t == p.finish and not p.playing


def test_empty_player():
    p = Player([], SOLVED)
    assert p.frame().state == SOLVED and p.last_end == 0.0
    p.step(1)
    p.step(-1)
    assert p.frame().done == 0


# ---------- whether moves solve the cube ----------
def test_out_of_place_counts_stickers():
    assert out_of_place(SOLVED) == 0
    assert out_of_place(apply_sequence(SOLVED, "x y2")) == 0
    assert out_of_place(apply_move(SOLVED, "R")) == 12
    assert out_of_place(apply_move(SOLVED, "M")) == 12


def test_outcome_with_and_without_a_hold():
    good = solve_record(SOLUTION)
    assert outcome(good, good.moves).solved is True
    bad = solve_record(SOLUTION + " R")
    o = outcome(bad, bad.moves)
    assert o.solved is False and o.misplaced == 12
    # held another way and not recorded: found by trying all 24 holds. Held with D on top
    # and B in front, these moves solve it: first a rotation back, then the solution.
    back = " ".join(str(m) for m in invert_sequence(parse_sequence(Hold("D", "B").rotations)))
    held = solve_record(f"{back} {SOLUTION}", hold=None)
    o = outcome(held, held.moves)
    assert o.solved and o.found and o.hold == Hold("D", "B")
    assert outcome(SolveRecord(moves=good.moves), good.moves).solved is None


# ---------- the screen ----------
def screen_for(folder, **kw) -> HistoryScreen:
    return HistoryScreen(SolveHistory(folder), text=TEXT, **kw)


TEXT = Typesetter()  # one glyph cache for every test


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720)])
def test_empty_folder(tmp_path, size):
    s = screen_for(tmp_path / "none")
    s.open()
    img = s.render(*size, 0.0)
    assert img.shape == (size[1], size[0], 3) and img.dtype == np.uint8
    for k in (UP, DOWN, LEFT, RIGHT, ord(" "), ord("h"), ord("3"), NONE):
        assert s.key(k)
    assert not s.key(ord("b"))


def history_with(tmp_path) -> SolveHistory:
    h = SolveHistory(tmp_path)
    healed = solve_record(SOLUTION.replace("U'", "U", 1) + " F", solved=True)
    healed.healed = timed(SOLUTION)
    healed.healing = {"confidence": 0.8, "note": "one move read wrong, one extra"}
    h.add(healed, when=datetime(2026, 12, 18, 10, 0, 0))
    h.add(SolveRecord(moves=[], view="overhead"), when=datetime(2026, 12, 18, 11, 0, 0))
    rng = random.Random(0)
    many = timed(" ".join(rng.choice(["R", "U'", "F2", "M", "Rw", "x", "E'"]) for _ in range(200)))
    h.add(SolveRecord(moves=many, view="overhead"), when=datetime(2026, 12, 18, 12, 0, 0))
    no_hold = solve_record(SOLUTION + " U", hold=None)
    h.add(no_hold, when=datetime(2026, 12, 17, 9, 0, 0))
    return h


@pytest.mark.parametrize("size", [(1920, 1080), (1280, 720)])
def test_every_solve_renders_at_both_sizes(tmp_path, size):
    s = HistoryScreen(history_with(tmp_path), text=TEXT)
    s.open()
    assert s.entries[0].path.name == "solve_20261218_120000.json"
    now = 0.0
    for index in range(len(s.entries)):
        for at in ("start", "mid", "end"):
            p = s.player
            p.seek({"start": p.begin, "mid": (p.begin + p.finish) / 2, "end": p.finish}[at])
            img = s.render(*size, now)
            assert img.shape == (size[1], size[0], 3)
            now += 0.04
        if s.solve.healed is not None:
            assert s.key(ord("h")) and s.render(*size, now).shape[0] == size[1]
        s.key(DOWN)
        assert s.selected == min(index + 1, len(s.entries) - 1)


def test_keys(tmp_path):
    s = HistoryScreen(history_with(tmp_path), text=TEXT)
    s.open(tmp_path / "solve_20261218_100000.json")
    assert s.solve.healed is not None and s.player is s.solve.healed.player
    assert s.player.playing  # plays when opened
    s.key(ord(" "))
    assert not s.player.playing
    s.key(RIGHT)
    s.key(ord("."))
    assert s.player.frame().done == 2
    s.key(LEFT)
    assert s.player.frame().done == 1
    s.key(ord("1"))
    assert s.player.speed == 0.25
    t = s.player.t
    s.key(ord("h"))  # as read, at the same moment
    assert s.player is s.solve.read.player and s.player.t == pytest.approx(t)
    assert s.player.speed == 0.25
    s.key(ord("]"))
    assert s.player.t == pytest.approx(t + 1.0)
    s.key(ord("0"))
    assert s.player.t == s.player.begin
    assert s.selected == 2
    s.key(UP)
    assert s.selected == 1
    s.key(ord("k"))
    s.key(ord("k"))
    assert s.selected == 0
    s.key(ord("j"))
    assert s.selected == 1
    for k in (ord("q"), ord("b"), ESC):
        assert not s.key(k)


def test_healed_marks_and_verdicts(tmp_path):
    s = HistoryScreen(history_with(tmp_path), text=TEXT)
    s.open(tmp_path / "solve_20261218_100000.json")
    read, healed = s.solve.read, s.solve.healed
    assert read.outcome.solved is False and healed.outcome.solved is True
    assert read.marks.count("changed") == 1 and read.marks.count("removed") == 1
    assert healed.marks.count("changed") == 1 and "added" not in healed.marks
    text = " ".join(line for line, *_ in s._verdict_lines(healed))
    assert "Solved" in text and "80% sure" in text and "one move read wrong" in text
    text = " ".join(line for line, *_ in s._verdict_lines(read))
    assert "Not solved" in text and "stickers out of place" in text


def test_missing_hold_is_said(tmp_path):
    h = SolveHistory(tmp_path)
    rec = solve_record(SOLUTION + " R")
    rec.hold = None
    h.add(rec)
    s = HistoryScreen(h, text=TEXT)
    s.open()
    text = " ".join(line for line, *_ in s._verdict_lines(s.solve.read))
    assert "orientation was not recorded" in text and "12 stickers" in text


def test_new_and_healed_files_show_up_while_open(tmp_path):
    h = SolveHistory(tmp_path)
    first = h.add(solve_record(SOLUTION + " R"), when=datetime(2026, 12, 18, 9, 0, 0))
    s = HistoryScreen(h, text=TEXT)
    s.open()
    s.render(640, 360, 0.0)
    healed = SolveRecord.load(first)
    healed.healed, healed.healing = timed(SOLUTION), {"confidence": 0.9}
    h.update(first, healed)
    h.add(solve_record(SOLUTION), when=datetime(2026, 12, 18, 9, 5, 0))
    s._folder_stamp = None  # some file systems keep the folder's time to the second
    s.render(640, 360, 5.0)
    assert len(s.entries) == 2 and s.entries[s.selected].path == first
    assert s.solve.healed is not None


def test_renders_without_pillow(tmp_path):
    s = HistoryScreen(history_with(tmp_path), text=Typesetter(pillow=False))
    s.open()
    assert s.render(1280, 720, 0.0).shape == (720, 1280, 3)
