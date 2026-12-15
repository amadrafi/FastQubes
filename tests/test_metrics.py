import math

from mlcube.moves.metrics import align, move_key
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.turns import CameraTurn, TimedMove


def test_identical_sequences():
    al = align("R U R' U'", "R U R' U'")
    assert (al.matches, al.errors, al.accuracy) == (4, 0, 1.0)


def test_substitution_insertion_deletion():
    truth = "R U R' U' F"
    al = align("R U2 R' U' F", truth)
    assert (al.substitutions, al.errors) == (1, 1)
    al = align("R U R' D U' F", truth)
    assert (al.insertions, al.deletions, al.substitutions) == (1, 0, 0)
    al = align("R R' U' F", truth)
    assert (al.insertions, al.deletions, al.substitutions) == (0, 1, 0)
    assert math.isclose(al.accuracy, 0.8)


def test_ops_pair_items_in_order():
    al = align("R F", "R U F")
    assert al.ops == [(0, 0), (None, 1), (1, 2)]
    assert align("", "R U").deletions == 2
    assert align("R U", "").insertions == 2


def test_items_of_any_kind():
    moves = parse_sequence("R U2")
    timed = [TimedMove(m, i, i + 0.1) for i, m in enumerate(moves)]
    assert align(timed, "R U2").accuracy == 1.0
    assert align(moves, [str(m) for m in moves]).accuracy == 1.0
    assert move_key(Move.parse("r'")) == "Rw'"


def test_camera_turn_doubles_either_way():
    a = [CameraTurn(0, 1, 2, 0.0, 0.1), CameraTurn(1, -1, -1, 0.2, 0.3)]
    b = [CameraTurn(0, 1, -2, 0.0, 0.1), CameraTurn(1, -1, -1, 0.2, 0.3)]
    assert align(a, b).accuracy == 1.0
    c = [CameraTurn(0, 1, 2, 0.0, 0.1), CameraTurn(1, -1, 1, 0.2, 0.3)]
    assert align(c, b).substitutions == 1


def test_timing_errors_of_matched_moves():
    truth = [CameraTurn(0, 1, 1, 1.0, 1.1), CameraTurn(1, 1, 1, 2.0, 2.1)]
    dec = [CameraTurn(0, 1, 1, 1.02, 1.08), CameraTurn(1, 1, -1, 2.0, 2.1)]
    al = align(dec, truth)
    assert al.substitutions == 1  # the second turn went the wrong way: not timed
    assert len(al.start_errors) == len(al.end_errors) == 1
    assert math.isclose(al.start_errors[0], 0.02) and math.isclose(al.end_errors[0], -0.02)
    assert math.isclose(al.timing_error, 0.02)
    assert math.isnan(align("R", "R").timing_error)
