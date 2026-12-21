"""WCA-style random-state scrambles for the 3x3.

A random-state scramble is a uniformly random legal cube, not a random walk: random corner and
edge permutations of the same parity, random twists and flips whose sums are fixed. Kociemba's
two-phase solver (the ``kociemba`` package) solves it, and the solution backwards is the
scramble: plain face turns, about 19-21 of them.

    text = new_scramble()                    # "R U' F2 ..."
    state = scramble_state(text)             # 54 facelets, Kociemba URFDLB order

Faces are named by centre colour in the Western scheme (U white, R red, F green, D yellow,
L orange, B blue), and a scramble is done in the WCA orientation, white up and green in front.
"""

from __future__ import annotations

import threading

import numpy as np

from mlcube.data.cfop import PLACES, to_facelets
from mlcube.moves.notation import format_sequence, invert_sequence, parse_sequence
from mlcube.state.cube import SOLVED, apply_sequence

# States the solver finishes in fewer moves than this are drawn again. The WCA's scrambler and
# csTimer only reject the nearly solved (a move or two); a random state this close happens about
# once in 10^8 draws, so the filter costs nothing and keeps a scramble from ever looking trivial.
MIN_MOVES = 12

_lock = threading.Lock()  # the native solver loads its tables on first use; one call at a time


def _parity(perm: np.ndarray) -> int:
    """0 for an even permutation, 1 for an odd one."""
    seen, odd = np.zeros(len(perm), bool), 0
    for i in range(len(perm)):
        j, length = i, 0
        while not seen[j]:
            seen[j], j, length = True, int(perm[j]), length + 1
        odd ^= (length - 1) & 1 if length else 0
    return odd


def random_state(rng: np.random.Generator | None = None) -> str:
    """A uniformly random legal cube as 54 facelets (Kociemba URFDLB, centres in place)."""
    rng = rng or np.random.default_rng()
    corners, edges = rng.permutation(8), rng.permutation(12)
    if _parity(corners) != _parity(edges):
        edges[[0, 1]] = edges[[1, 0]]  # a bijection between the halves: still uniform
    twist = rng.integers(0, 3, 8)
    twist[-1] = -twist[:-1].sum() % 3
    flip = rng.integers(0, 2, 12)
    flip[-1] = flip[:-1].sum() % 2
    # The integer cube of ``data.cfop``: where each piece's first (U/D, else F/B) sticker is.
    state = np.zeros(20, np.uint8)
    for i in range(8):
        state[i] = PLACES[corners[i]][twist[i]]
    for i in range(12):
        state[8 + i] = PLACES[8 + edges[i]][flip[i]]
    return to_facelets(state)


def _solve(state: str) -> str:
    import kociemba  # optional dependency (the ``solver`` extra)

    with _lock:
        return kociemba.solve(state)


def new_scramble(rng: np.random.Generator | None = None) -> str:
    """A random-state scramble in face-turn notation, e.g. ``"R U' F2 ..."``."""
    rng = rng or np.random.default_rng()
    while True:
        state = random_state(rng)
        if state == SOLVED:  # kociemba answers a solved cube with a long identity
            continue
        solution = parse_sequence(_solve(state))
        if len(solution) >= MIN_MOVES:
            return format_sequence(invert_sequence(solution))


def scramble_state(text: str) -> str:
    """The cube after ``text`` from solved, white up and green in front: 54 facelets."""
    return apply_sequence(SOLVED, text)
