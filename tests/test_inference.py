import numpy as np
import pytest

from mlcube.state.cube import SOLVED
from mlcube.state.inference import CENTRES, infer_state

from .helpers import FACE_LAB, scrambled, state_to_lab


@pytest.mark.parametrize("state", [SOLVED, scrambled(), scrambled("R U R' U' F2 D L'")])
def test_clean_readings(state):
    res = infer_state(state_to_lab(state), np.ones(54, bool))
    assert res["state"] == state
    assert res["corrected"] == []
    assert res["filled"] == []


def test_noisy_readings():
    state = scrambled()
    res = infer_state(state_to_lab(state, noise=6.0, seed=1), np.ones(54, bool))
    assert res["state"] == state


def test_occluded_stickers_are_inferred():
    state = scrambled()
    rng = np.random.default_rng(3)
    non_centres = [i for i in range(54) if i not in CENTRES]
    hidden = rng.choice(non_centres, size=8, replace=False)
    seen = np.ones(54, bool)
    seen[hidden] = False
    res = infer_state(state_to_lab(state), seen)
    assert res["state"] == state
    assert sorted(res["filled"]) == sorted(hidden.tolist())


def test_whole_face_skipped():
    state = scrambled()
    seen = np.ones(54, bool)
    seen[45:54] = False  # B face never scanned
    lab = state_to_lab(state)
    lab[45:54] = 0
    res = infer_state(lab, seen)
    assert res["state"] == state


def test_misread_sticker_is_corrected():
    state = scrambled()
    lab = state_to_lab(state)
    # read a non-centre sticker as the wrong colour
    i = next(i for i in range(54) if i not in CENTRES and state[i] == "R")
    lab[i] = FACE_LAB["L"]  # red read as orange
    res = infer_state(lab, np.ones(54, bool))
    assert res["state"] == state
    assert i in res["corrected"]
    assert i in res["uncertain"]
