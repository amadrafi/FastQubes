import re

import numpy as np
import pytest

from mlcube.analytics import scramble
from mlcube.analytics.scramble import new_scramble, random_state, scramble_state
from mlcube.data.cfop import from_facelets
from mlcube.state.cube import SOLVED, apply_move, apply_sequence, is_solved

FACE_TURN = re.compile(r"^[URFDLB]['2]?$")


def test_scramble_state_is_the_scramble_from_solved():
    assert scramble_state("") == SOLVED
    assert scramble_state("R") == apply_move(SOLVED, "R")
    state = scramble_state("R U' F2 D B' L2")
    assert state[4::9] == "URFDLB"  # white up, green in front: centres stay put
    assert is_solved(apply_sequence(state, "L2 B D' F2 U R'"))


def test_random_states_are_legal_and_spread():
    kociemba = pytest.importorskip("kociemba")
    rng = np.random.default_rng(0)
    states = [random_state(rng) for _ in range(20)]
    assert len(set(states)) == 20
    for state in states:
        from_facelets(state)  # every piece once
        assert is_solved(apply_sequence(state, kociemba.solve(state)))  # no twist/flip/parity


def test_kociemba_undoes_a_scramble():
    kociemba = pytest.importorskip("kociemba")
    rng = np.random.default_rng(1)
    for _ in range(5):
        text = new_scramble(rng)
        moves = text.split()
        assert all(FACE_TURN.match(m) for m in moves)
        assert all(a[0] != b[0] for a, b in zip(moves, moves[1:], strict=False))
        assert scramble.MIN_MOVES <= len(moves) <= 24
        state = scramble_state(text)
        assert state != SOLVED and is_solved(apply_sequence(state, kociemba.solve(state)))


def test_same_seed_same_scramble():
    pytest.importorskip("kociemba")
    assert new_scramble(np.random.default_rng(7)) == new_scramble(np.random.default_rng(7))


def test_nearly_solved_states_are_drawn_again(monkeypatch):
    pytest.importorskip("kociemba")
    draws = iter([SOLVED, scramble_state("R U F"), random_state(np.random.default_rng(2))])
    monkeypatch.setattr(scramble, "random_state", lambda rng: next(draws))
    text = new_scramble()
    assert len(text.split()) >= scramble.MIN_MOVES and next(draws, None) is None
