import pytest

from mlcube.moves.notation import invert_sequence, parse_sequence
from mlcube.state import cube
from mlcube.state.cube import SOLVED, apply_move, apply_sequence, facelet_name
from mlcube.state.inference import CORNER_FACELETS, EDGE_FACELETS

from .helpers import SCRAMBLE, scrambled


def test_piece_tables_match_geometry():
    # every corner / edge's facelets must sit on the same physical cubie
    for facelets in CORNER_FACELETS + EDGE_FACELETS:
        assert len({tuple(cube._POS[i]) for i in facelets}) == 1


@pytest.mark.parametrize("base", list("RLUDFBMESxyz") + ["Rw", "Uw", "Fw"])
def test_four_quarter_turns_is_identity(base):
    assert apply_sequence(SOLVED, " ".join([base] * 4)) == SOLVED


def test_single_quarter_turn_changes_state():
    for base in "RLUDFBMES":
        assert apply_move(SOLVED, base) != SOLVED


def test_r_move_known_result():
    s = apply_move(SOLVED, "R")
    # U face's right column takes the F colour; F's right column takes D.
    assert s[0:9] == "UUFUUFUUF"
    assert s[18:27] == "FFDFFDFFD"


def test_sexy_move_order_six():
    assert apply_sequence(SOLVED, "R U R' U' " * 6) == SOLVED


def test_scramble_then_inverse():
    moves = parse_sequence(SCRAMBLE)
    assert apply_sequence(scrambled(), invert_sequence(moves)) == SOLVED


def test_rotations_preserve_solved_faces():
    s = apply_move(SOLVED, "y")
    assert all(len(set(s[9 * i : 9 * i + 9])) == 1 for i in range(6))
    assert s[18:27] == "R" * 9  # front now shows the old right face


def test_wide_equals_face_plus_slice():
    assert apply_move(SOLVED, "Rw") == apply_sequence(SOLVED, "R M'")


def test_facelet_name():
    assert facelet_name(0) == "U1"
    assert facelet_name(53) == "B9"


def test_matches_kociemba_solver():
    kociemba = pytest.importorskip("kociemba")
    solution = kociemba.solve(scrambled())
    assert apply_sequence(scrambled(), solution) == SOLVED
