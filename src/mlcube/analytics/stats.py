"""Session statistics of a timer: best, worst, mean and WCA averages (ao5, ao12, ao50, ao100).

    session_stats([12.1, 11.4, float("inf"), 13.0, 10.9])   # results oldest first

A result is ``SolveRecord.result``: seconds with a +2 already added, ``inf`` for a DNF, None for
a solve that was not timed (skipped). WCA rules for an average of n: sort the n results, drop
the best and the worst ceil(5% of n) (1 for ao5 and ao12, 3 for ao50, 5 for ao100), take the mean
of the rest. A DNF is the worst result; with more DNFs than worst ones dropped the average is a
DNF. The mean is over the solves that are not DNFs.

Values are seconds, ``"DNF"``, or None when there are too few solves. ``aoN`` is the latest N
solves, ``best_aoN`` the best N in a row over the session. Nothing is rounded.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np

AVERAGES = (5, 12, 50, 100)
DNF = "DNF"


def trimmed(n: int) -> int:
    """How many results an average of ``n`` drops at each end."""
    return math.ceil(0.05 * n)


def _value(x: float) -> float | str:
    return DNF if math.isinf(x) else float(x)


def rolling_averages(results: np.ndarray, n: int) -> np.ndarray:
    """Every average of ``n`` in a row (``inf``: a DNF average); empty with fewer results."""
    if len(results) < n:
        return np.empty(0)
    k = trimmed(n)
    windows = np.sort(np.lib.stride_tricks.sliding_window_view(results, n), axis=1)
    dnf = np.isinf(windows).sum(1) > k
    middle = windows[:, k : n - k]
    out = np.full(len(windows), np.inf)
    out[~dnf] = middle[~dnf].mean(1)
    return out


def running(results: Sequence[float | None], n: int) -> list[float | str | None]:
    """The average of ``n`` ending at each of ``results``; None for the first ``n - 1``. For
    results that were all timed (no None among them), so that each keeps its place."""
    rolling = rolling_averages(np.array(results, float), n)
    return [None] * (len(results) - len(rolling)) + [_value(x) for x in rolling]


def session_stats(results: Sequence[float | None]) -> dict:
    """The contract's stats dict for ``results`` (oldest first); see the module docstring."""
    times = np.array([r for r in results if r is not None], float)
    finite = times[np.isfinite(times)]
    out: dict = {"count": len(times)}
    if len(times):
        out["best"] = float(finite.min()) if len(finite) else DNF
        out["worst"] = DNF if len(finite) < len(times) else float(finite.max())
    else:
        out["best"] = out["worst"] = None
    out["mean"] = float(finite.mean()) if len(finite) else None
    rolling = {n: rolling_averages(times, n) for n in AVERAGES}
    for n, r in rolling.items():
        out[f"ao{n}"] = _value(r[-1]) if len(r) else None
    for n, r in rolling.items():
        out[f"best_ao{n}"] = _value(r.min()) if len(r) else None
    return out
