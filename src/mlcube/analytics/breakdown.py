"""What one solve was made of, for the analytics page: stage times, pauses, the last layer's
cases, how short the cross could have been.

    breakdown(record)      # None unless its best moves take the start state to solved

Only facts of single solves are worked out here; the page averages them over whichever solves are
picked (``web/src/analytics.ts``). Times are seconds from the timer start.

- A pause is a stretch of the solve over ``solve.PAUSE`` seconds in which no turn is under way.
  Healed moves can overlap or lie before the timer start (the cube turned in inspection), so
  pauses are the gaps in all moves together, inside the solve, not the gaps between one move and
  the next in the list.
- ``look`` of a stage is its recognition (``cfop.stages``), None when the stage has no moves (a
  skip, or two stages finished by one move): there was nothing to recognise.
- Cases are read off the cube at the end of F2L and of OLL, so they hold whichever algorithm was
  used. ``SKIP``: that stage was already done.
"""

from __future__ import annotations

from functools import cache

from mlcube.analytics.cfop import boundaries, stages
from mlcube.analytics.solve import PAUSE, SolveRecord
from mlcube.data.cfop import OLL, PLL, fewest_cross_moves, from_facelets
from mlcube.moves.hold import HOLDS, Hold
from mlcube.moves.notation import invert_sequence, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import FACES, SOLVED, apply_sequence

SKIP = "skip"
# The top layer's side stickers, once round the cube: F, R, B, L, each from its left to its right.
_RING = [*range(18, 21), *range(9, 12), *range(45, 48), *range(36, 39)]


def pauses_within(
    moves: list[TimedMove], start: float, end: float, threshold: float = PAUSE
) -> list[tuple[float, float]]:
    """Stretches of [start, end] over ``threshold`` seconds with no turn under way, from the
    start to the last move: waiting for the first turn is a pause, the hand going to the timer
    after the last one is not."""
    out, at = [], start
    for m in sorted(moves, key=lambda m: m.start):
        until = min(m.start, end)
        if until - at > threshold:
            out.append((at, until))
        at = max(at, m.end)
    return out


# ---- the last layer's cases ----------------------------------------------------------------------


def _oll_key(held: str) -> tuple:
    """Where the top colour is on the top and round it, the same however the top is turned."""
    top = held[4]
    face = "".join("x" if c == top else "." for c in held[:9])
    ring = "".join("x" if held[i] == top else "." for i in _RING)
    keys = []
    for _ in range(4):
        keys.append((face, ring))
        face = "".join(face[i] for i in (6, 3, 0, 7, 4, 1, 8, 5, 2))  # a quarter turn clockwise
        ring = ring[3:] + ring[:3]
    return min(keys)


def _pll_key(held: str) -> tuple:
    """Which side each sticker round the top belongs to, the same however the top is turned and
    from whichever side it is seen."""
    side = {held[9 * FACES.index(f) + 4]: i for i, f in enumerate("FRBL")}
    ring = [side[held[i]] for i in _RING]
    return min(
        tuple((c + turn) % 4 for c in ring[3 * at :] + ring[: 3 * at])
        for at in range(4)
        for turn in range(4)
    )


def _before(alg: str) -> str:
    """The cube that ``alg`` solves."""
    return apply_sequence(SOLVED, invert_sequence(parse_sequence(alg)))


@cache
def _cases() -> tuple[dict, dict]:
    oll = {_oll_key(_before(algs[0])): name for name, algs in OLL.items()}
    pll = {_pll_key(_before(algs[0])): name for name, algs in PLL.items()}
    return oll, pll


def oll_case(held: str) -> str | None:
    """The OLL case ("1" to "57") of a cube held with its first two layers done and the last on
    top; ``SKIP`` when that is oriented already, None when it is no such cube."""
    key = _oll_key(held)
    return SKIP if key[0] == "x" * 9 else _cases()[0].get(key)


def pll_case(held: str) -> str | None:
    """The PLL case ("Aa" to "Z") of a cube held with only the last layer's places to do;
    ``SKIP`` when it is solved but for a turn of the top."""
    if _oll_key(held)[0] != "x" * 9:
        return None
    key = _pll_key(held)
    return SKIP if key == _pll_key(SOLVED) else _cases()[1].get(key)


@cache
def picture(kind: str, name: str) -> dict[str, str]:
    """The case seen from above: colour letters of the top ("U", 9) and of the stickers beside it
    as drawn round it: "B" and "F" from left to right, "L" and "R" from far to near. With the last
    layer yellow (D of the usual colours). For OLL everything but the top colour is "."."""
    alg = (OLL if kind == "oll" else PLL)[name][0]
    held = apply_sequence(SOLVED, [*parse_sequence("z2"), *invert_sequence(parse_sequence(alg))])
    sides = {
        "U": held[:9],
        "B": held[45:48][::-1],
        "L": held[36:39],
        "R": held[9:12][::-1],
        "F": held[18:21],
    }
    if kind == "oll":
        top = held[4]
        sides = {f: "".join(c if c == top else "." for c in s) for f, s in sides.items()}
    return sides


# ---- one solve -----------------------------------------------------------------------------------


def _scanned(held: str) -> str:
    """The same cube with its centres in their own places."""
    return apply_sequence(held, invert_sequence(parse_sequence(Hold.of(held).rotations)))


def _upright(held: str, bottom: str) -> str:
    """The same cube held with the centre ``bottom`` at the bottom."""
    return next(h for h in HOLDS if h.face("D") == bottom).orient(_scanned(held))


def breakdown(record: SolveRecord, held: str | None = None) -> dict | None:
    """``{"stages": [{"start", "end", "look", "moves"}] (seven, as ``cfop.NAMES``),
    "pauses": [[start, end]], "oll", "pll": case or None, "cross_best": fewest face turns the
    cross needed, "rotations"}``; None when the best moves do not solve the start state. ``held``:
    the cube before the first move as held, when that is known better than the record says."""
    moves, held = record.best_moves, held or record.held_state
    split = boundaries(held, moves)
    if split is None:
        return None
    colour, ends = split
    t0 = record.start if record.start is not None else moves[0].start
    parts = stages(held, moves, t0)

    def after(n: int) -> str:
        return _upright(apply_sequence(held, [m.move for m in moves[:n]]), colour)

    length = record.time if record.time is not None else parts[-1]["end"]
    return {
        "stages": [
            {
                "start": s["start"],
                "end": s["end"],
                "look": s["recognition"] if s["range"][0] < s["range"][1] else None,
                "moves": s["moves"],
            }
            for s in parts
        ],
        "pauses": [[a - t0, b - t0] for a, b in pauses_within(moves, t0, t0 + length)],
        "oll": oll_case(after(ends[5])),
        "pll": pll_case(after(ends[6])),
        "cross_best": fewest_cross_moves(from_facelets(_scanned(held)), FACES.index(colour)),
        "rotations": sum(m.move.is_rotation for m in moves),
    }
