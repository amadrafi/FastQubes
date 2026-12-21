"""``facing.top_fit``: whether the top face as read fits a state in any of the 24 holds."""

import math

import numpy as np

from mlcube.moves.facing import top_fit
from mlcube.moves.hold import HOLDS, Hold
from mlcube.state.cube import FACES, apply_sequence

from .helpers import scrambled

STATE = scrambled()


def _read(top: str, p: float = 0.95) -> np.ndarray:
    """A clear reading of a top face (9 letters, Kociemba U order as held)."""
    logp = np.full((9, 6), math.log((1 - p) / 5))
    for k, c in enumerate(top):
        logp[k, FACES.index(c)] = math.log(p)
    return logp


def test_the_right_state_fits_in_its_hold():
    hold = Hold("D", "R")
    fit = top_fit(_read(hold.orient(STATE)[:9]), STATE)
    i = HOLDS.index(hold)
    assert fit.sure == 9 and fit.wrong[i] == 0
    assert fit.logl[i] == fit.logl.max()


def test_one_move_more_fits_no_hold():
    hold = Hold("D", "R")
    held = hold.orient(STATE)
    seen = apply_sequence(held, "R")[:9]  # the cube got one more turn of a side next to the top
    fit = top_fit(_read(seen), STATE)
    assert fit.wrong.min() >= 2


def test_a_turn_of_the_top_itself_looks_like_another_hold():
    """Only the top is read: U turns, like D turns, cannot be told from the scramble."""
    held = Hold("U", "F").orient(STATE)
    fit = top_fit(_read(apply_sequence(held, "U")[:9]), STATE)
    assert fit.wrong.min() == 0


def test_unclear_and_unknown_stickers_count_nowhere():
    flat = np.full((9, 6), math.log(1 / 6))
    fit = top_fit(flat, STATE)
    assert fit.sure == 0 and (fit.wrong == 0).all()
    hold = Hold("U", "F")
    unknown = STATE[:9].replace(STATE[0], "?") + STATE[9:]  # some of U not known
    fit = top_fit(_read(apply_sequence(hold.orient(STATE), "R")[:9]), unknown)
    assert fit.wrong[HOLDS.index(hold)] <= 3
