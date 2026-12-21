"""Find when each move of a known sequence happened in a clip (forced alignment).

A drill clip says which moves were made, not when. Given the turn model's outputs for every
frame, this finds the timing that explains them best: a path that is idle or inside one move
at every frame, with the moves in the known order. Each move scores how well its frames name
its layer and how well their angles follow a smooth turn. Knowing the order makes this far
more reliable than free decoding, so even a weak model can label fast clips for training a
better one.

A double can be one motion or two flicks, either way round; all versions compete.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mlcube.moves.turn_model import class_index
from mlcube.moves.turns import QUARTER, CameraTurn


@dataclass
class Alignment:
    turns: list[CameraTurn]  # when each known move happened; a two-flick double is two turns
    move_index: list[int]  # which known move each turn belongs to
    cost: float  # mean cost per frame: compare camera views, or clips
    turn_cost: list[float]  # mean cost per frame of each turn: a high one was poorly seen


def smooth_turn(x: np.ndarray) -> np.ndarray:
    """Share of a turn done at share ``x`` of its time: slow, fast, slow."""
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def _versions(q: int) -> list[tuple[int, ...]]:
    return [(q,)] if abs(q) == 1 else [(2,), (-2,), (1, 1), (-1, -1)]


def align_moves(
    times: np.ndarray,
    outputs: np.ndarray,
    moves: list[tuple[int, int, int]],
    min_turn: float = 0.045,
    max_turn: float = 0.6,
    two_flicks: float = 2.0,
    angle_sigma: float = math.radians(15),
    angle_clip: float = math.radians(40),
    floor: float = 0.02,
) -> Alignment:
    """``outputs``: (frames, N_OUT) raw turn-model outputs. ``moves``: the known (axis, layer,
    quarter turns), camera-aligned. A turn lasts ``min_turn`` to ``max_turn`` seconds and at
    least 2 frames; reading a double as two flicks costs ``two_flicks`` extra."""
    times, out = np.asarray(times, float), np.asarray(outputs, float)
    n = len(times)
    turning = np.clip(1 / (1 + np.exp(-out[:, 0])), floor, 1 - floor)
    logits = out[:, 1:10] - out[:, 1:10].max(1, keepdims=True)
    probs = np.exp(logits) / np.exp(logits).sum(1, keepdims=True)
    angle = np.arctan2(out[:, 10::2], out[:, 11::2]) / 4  # (n, 9): each layer's own angle
    idle_sum = np.concatenate([[0.0], np.cumsum(-np.log(1 - turning))])
    dt = float(np.median(np.diff(times)))
    shortest = max(2, int(round(min_turn / dt)))
    longest = max(shortest, min(n, int(round(max_turn / dt))))

    def segments(k: int, q: int) -> np.ndarray:
        """(n, longest + 1) cost of one turn of class k by q over frames [i, i + length)."""
        name = np.cumsum(-np.log(turning) - np.log((1 - floor) * probs[:, k] + floor / 9))
        name = np.concatenate([[0.0], name])
        cost = np.full((n, longest + 1), np.inf)
        for length in range(shortest, longest + 1):
            if length > n:
                break
            i = np.arange(n - length + 1)
            # Frame centres sit half a frame inside the turn's ends.
            track = q * QUARTER * smooth_turn((np.arange(length) + 0.5) / length)
            seen = np.lib.stride_tricks.sliding_window_view(angle[:, k], length)
            err = np.abs((seen - track + QUARTER / 2) % QUARTER - QUARTER / 2)
            fit = 0.5 * (np.minimum(err, angle_clip) ** 2).sum(1) / angle_sigma**2
            cost[i, length] = name[i + length] - name[i] + fit
        return cost

    cache: dict[tuple[int, int], np.ndarray] = {}
    # best[i]: least cost of everything before frame i, with the moves so far done by then.
    best = idle_sum.copy()
    trace: list[dict] = []
    for axis, layer, q in moves:
        k = class_index(axis, layer)
        options = []
        for version in _versions(q):
            cur, steps = best, []
            for quarter in version:
                if (k, quarter) not in cache:
                    cache[(k, quarter)] = segments(k, quarter)
                seg = cache[(k, quarter)]
                ended, start = np.full(n + 1, np.inf), np.zeros(n + 1, int)
                for length in range(shortest, longest + 1):
                    cand = cur[: n - length + 1] + seg[: n - length + 1, length]
                    better = cand < ended[length:]
                    ended[length:][better] = cand[better]
                    start[length:][better] = np.flatnonzero(better)
                # Idle for any time after the turn: least of (ended at j) + idle over j .. i.
                rel = ended - idle_sum
                last = np.zeros(n + 1, int)
                run = np.minimum.accumulate(rel)
                last = np.maximum.accumulate(np.where(rel == run, np.arange(n + 1), 0))
                steps.append((quarter, start, last))
                cur = run + idle_sum
            options.append((cur + two_flicks * (len(version) - 1), steps))
        stack = np.stack([c for c, _ in options])
        pick = np.argmin(stack, axis=0)
        best = stack[pick, np.arange(n + 1)]
        trace.append({"pick": pick, "steps": [s for _, s in options]})
    if not np.isfinite(best[n]):
        raise ValueError(f"{len(moves)} moves do not fit into {n} frames")

    turns, index, costs, i = [], [], [], n
    for m in range(len(moves) - 1, -1, -1):
        axis, layer, _ = moves[m]
        for quarter, start, last in reversed(trace[m]["steps"][trace[m]["pick"][i]]):
            end = int(last[i])
            i = int(start[end])
            seg = cache[(class_index(axis, layer), quarter)]
            costs.append(float(seg[i, end - i]) / (end - i))
            t0, t1 = times[i] - dt / 2, times[end - 1] + dt / 2
            turns.append(CameraTurn(axis, layer, quarter, float(t0), float(t1)))
            index.append(m)
    return Alignment(turns[::-1], index[::-1], float(best[n]) / n, costs[::-1])
