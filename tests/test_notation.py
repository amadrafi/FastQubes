import pytest

from mlcube.moves.notation import Move, format_sequence, invert_sequence, parse_sequence


@pytest.mark.parametrize(
    "token, base, turns",
    [
        ("R", "R", 1),
        ("U'", "U", 3),
        ("F2", "F", 2),
        ("Rw", "Rw", 1),
        ("r'", "Rw", 3),
        ("M2", "M", 2),
        ("y", "y", 1),
    ],
)
def test_parse(token, base, turns):
    m = Move.parse(token)
    assert (m.base, m.turns) == (base, turns)


@pytest.mark.parametrize("bad", ["Q", "R3", "R''", "", "Mw"])
def test_parse_invalid(bad):
    with pytest.raises(ValueError):
        Move.parse(bad)


def test_round_trip():
    alg = "R U R' U' Rw2 M' x"
    assert format_sequence(parse_sequence(alg)) == alg


def test_invert_sexy_move():
    assert format_sequence(invert_sequence(parse_sequence("R U R' U'"))) == "U R U' R'"


def test_move_types():
    assert Move.parse("x").is_rotation
    assert Move.parse("E").is_slice
    assert Move.parse("Lw").is_wide
