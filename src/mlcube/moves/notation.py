"""Standard (WCA / Singmaster) Rubik's cube move notation."""

from __future__ import annotations

import re
from dataclasses import dataclass

FACES = "RLUDFB"
SLICES = "MES"
ROTATIONS = "xyz"

_MOVE_RE = re.compile(r"^(?P<base>[RLUDFB]w|[RLUDFBrludfbMESxyz])(?P<amount>2|')?$")


@dataclass(frozen=True)
class Move:
    """A single move, e.g. ``R``, ``U'``, ``F2``, ``Rw``, ``M'``, ``y``.

    ``turns`` is the number of clockwise quarter turns: 1, 2 or 3 (3 == prime).
    """

    base: str
    turns: int = 1

    def __post_init__(self) -> None:
        if self.turns not in (1, 2, 3):
            raise ValueError(f"turns must be 1, 2 or 3, got {self.turns}")

    @classmethod
    def parse(cls, token: str) -> Move:
        match = _MOVE_RE.match(token.strip())
        if not match:
            raise ValueError(f"Invalid move: {token!r}")
        base = match["base"]
        if len(base) == 1 and base in FACES.lower():
            base = base.upper() + "w"  # r -> Rw
        amount = match["amount"]
        turns = {None: 1, "2": 2, "'": 3}[amount]
        return cls(base, turns)

    @property
    def is_rotation(self) -> bool:
        return self.base in ROTATIONS

    @property
    def is_slice(self) -> bool:
        return self.base in SLICES

    @property
    def is_wide(self) -> bool:
        return self.base.endswith("w")

    def inverse(self) -> Move:
        return Move(self.base, 4 - self.turns if self.turns != 2 else 2)

    def __str__(self) -> str:
        return self.base + {1: "", 2: "2", 3: "'"}[self.turns]


def parse_sequence(text: str) -> list[Move]:
    """Parse a space-separated algorithm, e.g. ``"R U R' U'"``."""
    return [Move.parse(tok) for tok in text.split()]


def format_sequence(moves: list[Move]) -> str:
    return " ".join(str(m) for m in moves)


def invert_sequence(moves: list[Move]) -> list[Move]:
    return [m.inverse() for m in reversed(moves)]
