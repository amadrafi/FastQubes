"""A solve split into CFOP stages: Cross, F2L 1-4, OLL, PLL, with time, moves and TPS of each.

    stages(record.held_state, record.best_moves, record.start)

How far the cube is after each move comes from ``data.cfop.stage_of`` (the integer cube that
healing uses), worked out for each of the six colours as the cross colour. Stages are judged
against the centres, so it does not matter how the cube is held: a cross solved on top, or
turned to the bottom with x2 later, counts the same.

- Stage k ends at the first move from the end of stage k-1 after which the cube is that far
  (cross; cross and 1, 2, 3, 4 pairs; last layer oriented). Any pair counts, in any order, and
  a pair broken and made again belongs to the stage that makes it again. A rotation after the
  move that finishes a stage starts the next one. PLL ends with the last move: the final turn
  of the top (AUF) is part of PLL.
- The cross colour is found, not assumed: the colour whose stages are reached earliest over
  the whole solve (the least sum of the moves done at the end of Cross to OLL; then the last
  layer oriented first, then four pairs, ...; then the colour held at the bottom at the start).
  A cross solved for a moment by chance does not win over the one the solve is built on (its
  pairs come late), nor does the face opposite a last ``R U R'`` (for which the cube is solved
  but for R one move early), and a solver who changes colour midway gets the colour finished.
- Stages are always all seven, in order. One move that finishes two stages (two pairs at
  once, an X-cross) or a skip (OLL skip, PLL skip without AUF, a cross solved in the scramble)
  leaves the later stage with no moves: ``moves`` 0, ``start == end``, ``tps`` None.
- Times are seconds from ``t0`` (the timer start). A stage starts where the one before ended
  (the Cross at 0), so the stages tile the solve; ``recognition`` is the pause from there to the
  stage's first move (any move, a rotation too); ``tps`` is STM over ``end - start``, pause
  included. ``range`` is the stage's moves as ``[first, last + 1]`` indices into ``moves``.
"""

from __future__ import annotations

import numpy as np

from mlcube.analytics.solve import move_count
from mlcube.data.cfop import BOTTOM, HOME, MOVE_INDEX, from_facelets, stage_of, turn
from mlcube.moves.hold import HOLD_INDEX, Hold
from mlcube.moves.notation import invert_sequence, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import FACES, apply_sequence

NAMES = ("Cross", "F2L 1", "F2L 2", "F2L 3", "F2L 4", "OLL", "PLL")


def boundaries(held_state: str | None, moves: list[TimedMove]) -> tuple[str, list[int]] | None:
    """The cross colour (a face letter, as the start state names colours) and eight move counts:
    0, then the number of moves done at the end of each stage (the last is ``len(moves)``).
    None without a start state or moves, for a start state that is no cube, or when the moves
    do not end solved."""
    if held_state is None or not moves:
        return None
    try:
        hold = Hold.of(held_state)
        scanned = apply_sequence(held_state, invert_sequence(parse_sequence(hold.rotations)))
        state = from_facelets(scanned)
    except ValueError:
        return None
    n = len(moves)
    states, holds = np.zeros((n + 1, 20), np.uint8), np.zeros(n + 1, np.int64)
    states[0], holds[0] = state, HOLD_INDEX[hold]
    for i, m in enumerate(moves):
        s, h = turn(states[i : i + 1], holds[i : i + 1], np.array([MOVE_INDEX[m.move]]))
        states[i + 1], holds[i + 1] = s[0], h[0]
    if not (states[n] == HOME).all():
        return None
    start_bottom = int(BOTTOM[holds[0]])
    best = None
    for colour in range(6):
        # Any hold with this colour at the bottom: stage_of judges the cross by the bottom.
        held = np.full(n + 1, int(np.flatnonzero(BOTTOM == colour)[0]))
        level = stage_of(states, held)
        ends = [0]
        for k in range(1, 7):  # every level is reached: the end is solved
            ends.append(ends[-1] + int(np.flatnonzero(level[ends[-1] :] >= k)[0]))
        key = (sum(ends), ends[:0:-1], colour != start_bottom, colour)
        if best is None or key < best[0]:
            best = (key, colour, [*ends, n])
    return FACES[best[1]], best[2]


def stages(
    held_state: str | None, moves: list[TimedMove], t0: float | None = None
) -> list[dict] | None:
    """``[{"name", "start", "end", "moves", "tps", "recognition", "range"}]`` for the seven
    stages (module docstring), or None when the moves do not take ``held_state`` (the cube
    before the first move, as held) to solved. ``t0``: the timer start, default the first
    move's start."""
    split = boundaries(held_state, moves)
    if split is None:
        return None
    _, ends = split
    t0 = moves[0].start if t0 is None else t0
    out, start = [], 0.0
    for name, a, b in zip(NAMES, ends, ends[1:], strict=False):
        part = moves[a:b]
        end = max(start, part[-1].end - t0) if part else start
        stm = move_count(part, "STM")
        out.append(
            {
                "name": name,
                "start": start,
                "end": end,
                "moves": stm,
                "tps": stm / (end - start) if end > start else None,
                "recognition": max(0.0, part[0].start - t0 - start) if part else 0.0,
                "range": [a, b],
            }
        )
        start = end
    return out
