"""Compare a decoded move sequence with ground truth.

Sequences are aligned by edit distance (Levenshtein: substitution, insertion and deletion
each cost 1), as word error rate is in speech recognition. Accuracy is
``1 - edit distance / len(truth)``, so a sequence with extra moves can score below 0.

Items can be ``CameraTurn``, ``TimedMove``, ``Move`` or notation strings (``"R'"``, or a
whole sequence as one space-separated string). CameraTurns compare by layer and quarter
turns, with +2 and -2 equal (a double is the same move either way). Timing errors are
reported for matched items that carry ``start`` and ``end``.
"""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from dataclasses import dataclass, field

import numpy as np

from mlcube.moves.notation import Move
from mlcube.moves.turns import CameraTurn, TimedMove


def move_key(item) -> Hashable:
    """What has to agree for two items to count as the same move."""
    if isinstance(item, CameraTurn):
        q = 2 if abs(item.quarter_turns) == 2 else item.quarter_turns
        return (item.axis, item.layer, q)
    if isinstance(item, TimedMove):
        return str(item.move)
    if isinstance(item, Move):
        return str(item)
    if isinstance(item, str):
        return str(Move.parse(item))
    return item


def _items(seq) -> list:
    return seq.split() if isinstance(seq, str) else list(seq)


@dataclass
class Alignment:
    """Result of ``align``. ``ops`` lists (decoded index, truth index) pairs in order: both
    set for a match or substitution, truth None for an insertion, decoded None for a
    deletion."""

    n_truth: int
    n_decoded: int
    matches: int
    substitutions: int
    insertions: int
    deletions: int
    ops: list[tuple[int | None, int | None]] = field(repr=False)
    start_errors: np.ndarray = field(repr=False)  # decoded - truth, seconds, per match
    end_errors: np.ndarray = field(repr=False)

    @property
    def errors(self) -> int:
        return self.substitutions + self.insertions + self.deletions

    @property
    def accuracy(self) -> float:
        return 1.0 - self.errors / max(self.n_truth, 1)

    @property
    def timing_error(self) -> float:
        """Mean absolute start and end error of matched moves, seconds (nan if untimed)."""
        errs = np.abs(np.concatenate([self.start_errors, self.end_errors]))
        return float(errs.mean()) if errs.size else float("nan")

    def summary(self) -> str:
        return (
            f"acc {self.accuracy:.2%}  ({self.n_truth} true, {self.n_decoded} decoded: "
            f"{self.substitutions} sub, {self.insertions} ins, {self.deletions} del)  "
            f"timing {1000 * self.timing_error:.0f} ms"
        )


def align(decoded: Sequence | str, truth: Sequence | str) -> Alignment:
    """Edit-distance alignment of ``decoded`` against ``truth``."""
    dec, tru = _items(decoded), _items(truth)
    a, b = [move_key(x) for x in dec], [move_key(x) for x in tru]
    n, m = len(a), len(b)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0] = np.arange(n + 1)
    d[0, :] = np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(
                d[i - 1, j - 1] + (a[i - 1] != b[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1
            )
    ops: list[tuple[int | None, int | None]] = []
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (a[i - 1] != b[j - 1]):
            ops.append((i - 1, j - 1))
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            ops.append((i - 1, None))
            i -= 1
        else:
            ops.append((None, j - 1))
            j -= 1
    ops.reverse()
    matched = [(x, y) for x, y in ops if x is not None and y is not None and a[x] == b[y]]
    timed = [
        (dec[x], tru[y])
        for x, y in matched
        if hasattr(dec[x], "start") and hasattr(tru[y], "start")
    ]
    return Alignment(
        n_truth=m,
        n_decoded=n,
        matches=len(matched),
        substitutions=sum(x is not None and y is not None and a[x] != b[y] for x, y in ops),
        insertions=sum(y is None for _, y in ops),
        deletions=sum(x is None for x, _ in ops),
        ops=ops,
        start_errors=np.array([p.start - q.start for p, q in timed]),
        end_errors=np.array([p.end - q.end for p, q in timed]),
    )
