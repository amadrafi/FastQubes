"""Writes down the moves in a stream of frames, the way a speech recogniser writes words.

A small network reads the turn model's inner features of a few neighbouring frames and says,
for every frame, "nothing to write" or one move (``mlcube.moves.tokens``: faces, slices, wide
moves and whole-cube turns). It is trained with CTC (connectionist temporal classification),
which needs only the order of the moves in a clip, not when they happened: exactly what a drill
recording knows. That replaces reading exact layer angles, which fails at speed: a quarter turn
can last three frames, so being one frame off is 30 degrees.

The network sees only a few frames to either side (``context_of`` its blocks). With many it
would learn the drills' algorithms by heart instead of watching the cube; with too few it
cannot tell a double done as two flicks from a single turn. It is also the delay of the live
output. Several networks trained from different starts can vote (their probabilities are
averaged), which is steadier than any one of them.

Those few frames are 1/60 s apart in everything it was trained on. A slower camera shows every
turn in fewer frames, as if it were made faster, and most moves are lost: on the test drills 29%
right at 30 fps against 76% at 60. ``on_clock`` puts its frames back on a 60 Hz clock, with mixed
ones between them (68%); ``SequenceDecoder`` does the same as they arrive.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import IO

import numpy as np

from mlcube.moves.tokens import BLANK, N_TOKENS, parts, token

BLOCKS = ((1, 5), (2, 5), (1, 3))  # (dilation, kernel) of each layer: 7 frames to either side
FPS = 60.0
JOIN = 12  # two flicks of one layer at most this many frames apart are one double (0.2 s)
# Frames are only mixed in for a slow camera: at 60 fps an uneven clock looks like lost frames,
# and mixing there cost 3 points on the test drills. No 60 fps recording here comes above 19 ms.
SLOW = 0.022  # seconds: a usual gap between frames above this is a slow camera
HOLE = 0.1  # seconds: longer gaps are holes, and stay holes
RECENT = 31  # gaps the usual one is taken from
FIRST = 7  # the first gaps are judged together, when this many are in


def context_of(blocks) -> int:
    """Frames to either side that can affect one frame's output."""
    return sum(dilation * (kernel // 2) for dilation, kernel in blocks)


def _to_mix(recent: Sequence[float], gap: float) -> int:
    """How many frames to mix in between two that are ``gap`` seconds apart, after ``recent``
    gaps (this one included)."""
    usual = [g for g in recent if g <= HOLE]
    if gap > HOLE or not usual or float(np.median(usual)) <= SLOW:
        return 0
    return max(int(gap * FPS + 0.5) - 1, 0)


def on_clock(times: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The rows that put a stream of frames on a 60 Hz clock, if its camera is slow: (a, b, w),
    where row i is frame a[i] and frame b[i] mixed (``mix``), w[i] of the latter. Every frame is
    there as it is (a == b); at 60 fps nothing else is. Doing it twice changes nothing more."""
    gaps = np.diff(np.asarray(times, float))
    a, b, w = ([0], [0], [0.0]) if len(times) else ([], [], [])
    for i, gap in enumerate(gaps):
        end = max(i + 1, FIRST)
        n = _to_mix(gaps[max(0, end - RECENT) : end], gap) + 1
        a += [i] * (n - 1) + [i + 1]
        b += [i + 1] * n
        w += [k / n for k in range(1, n)] + [0.0]
    return np.array(a, int), np.array(b, int), np.array(w, float)


def mix(x: np.ndarray, rows: tuple[np.ndarray, np.ndarray, np.ndarray]) -> np.ndarray:
    """``x`` (one entry per frame) at the rows of ``on_clock``, in its own dtype."""
    a, b, w = rows
    x = np.asarray(x)
    out = x[b]
    between = a != b
    if between.any():
        share = w[between].reshape(-1, *[1] * (x.ndim - 1))
        out[between] = (1 - share) * x[a[between]] + share * x[b[between]]
    return out


def build_sequence_net(n_in: int, width: int = 160, dropout: float = 0.3, blocks=BLOCKS):
    """(batch, n_in, frames) features -> (batch, N_TOKENS, frames) scores."""
    from torch import nn

    class FrameNorm(nn.LayerNorm):
        """Normalises each frame on its own: across time it would leak the whole clip."""

        def forward(self, x):
            return super().forward(x.transpose(1, 2)).transpose(1, 2)

    def block(dilation: int, kernel: int):
        pad = dilation * (kernel // 2)
        return nn.Sequential(
            nn.Conv1d(width, width, kernel, padding=pad, dilation=dilation),
            FrameNorm(width), nn.SiLU(), nn.Dropout(dropout),
        )  # fmt: skip

    class SequenceNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("mean", _zeros(n_in))
            self.register_buffer("std", _zeros(n_in) + 1)
            self.enter = nn.Sequential(nn.Dropout(dropout), nn.Conv1d(n_in, width, 1), nn.SiLU())
            self.blocks = nn.ModuleList([block(d, k) for d, k in blocks])
            self.leave = nn.Conv1d(width, N_TOKENS, 1)

        def forward(self, x):
            x = self.enter((x - self.mean[None, :, None]) / self.std[None, :, None])
            for b in self.blocks:
                x = x + b(x)
            return self.leave(x)

    def _zeros(n):
        import torch

        return torch.zeros(n)

    return SequenceNet()


@dataclass(frozen=True)
class Heard:
    """One move as written down: its token, the frames that said it, and how sure they were."""

    token: int
    first: int
    last: int
    score: float  # highest probability over those frames


def read_out(probs: np.ndarray, offset: int = 0) -> list[Heard]:
    """(frames, N_TOKENS) probabilities -> moves: the most likely symbol of each frame, with
    repeats merged and blanks dropped."""
    best = probs.argmax(1)
    out, i = [], 0
    while i < len(best):
        j = i
        while j + 1 < len(best) and best[j + 1] == best[i]:
            j += 1
        if best[i] != BLANK:
            score = float(probs[i : j + 1, best[i]].max())
            out.append(Heard(int(best[i]), i + offset, j + offset, score))
        i = j + 1
    return out


def move_prior(undo: float = 0.0, again: float = 0.0, insert: float = 0.0) -> np.ndarray:
    """(N_TOKENS, N_TOKENS - 1) log-weights of writing move ``b`` (columns: token b - 1) after
    ``a`` (rows; row 0: nothing written yet). ``insert`` is added to every move: below 0 it asks
    for more evidence before writing one down. ``undo``: ``b`` turns back what ``a`` turned,
    which a solver almost never does. ``again``: any other move of the same layers that cannot
    be the second flick of a double (``a`` was already a double, or they differ)."""
    w = np.full((N_TOKENS, N_TOKENS - 1), float(insert))
    for a in range(1, N_TOKENS):
        axis, layers, q = parts(a)
        for b in range(1, N_TOKENS):
            x, lb, qb = parts(b)
            if x != axis or lb != layers:
                continue
            if (q + qb) % 4 == 0:
                w[a, b - 1] += undo
            elif not (q == qb and q != 2):
                w[a, b - 1] += again
    return w


def decode(probs: np.ndarray, prior: np.ndarray | None = None, offset: int = 0) -> list[Heard]:
    """The most likely moves under a ``move_prior``: the best path through the CTC states
    (each move, and the pause after it), where starting a move costs its prior. With a prior of
    zeros this is ``read_out``."""
    n_moves = N_TOKENS - 1
    prior = np.zeros((N_TOKENS, n_moves)) if prior is None else prior
    logp = np.log(np.maximum(probs, 1e-12))
    # Move states 0..n_moves-1 (in token b = state + 1); pause states: 0 before any move, then
    # 1..n_moves after token b.
    move = np.full(n_moves, -np.inf)
    pause = np.full(N_TOKENS, -np.inf)
    pause[0] = 0.0
    move_from = np.zeros((len(probs), n_moves), np.int32)  # -1 stay, k: pause k, -2-k: move k
    pause_from = np.zeros((len(probs), N_TOKENS), bool)  # True: came from that move
    other = ~np.eye(n_moves, dtype=bool)
    for i in range(len(probs)):
        via_pause = pause[:, None] + prior  # (N_TOKENS, n_moves)
        via_move = np.where(other, move[:, None] + prior[1:], -np.inf)
        k_pause, k_move = via_pause.argmax(0), via_move.argmax(0)
        best_pause = via_pause[k_pause, np.arange(n_moves)]
        best_move = via_move[k_move, np.arange(n_moves)]
        options = np.stack([move, best_pause, best_move])
        pick = options.argmax(0)
        move_from[i] = np.choose(pick, [np.full(n_moves, -1), k_pause, -2 - k_move])
        from_move = np.concatenate([[False], move > pause[1:]])
        pause_from[i] = from_move
        pause = np.where(from_move, np.concatenate([[-np.inf], move]), pause) + logp[i, 0]
        move = options.max(0) + logp[i, 1:]
    # Trace back the best path: (frame, token or 0) per frame.
    path = np.zeros(len(probs), int)
    in_move = move.max() > pause.max()
    state = int(move.argmax()) if in_move else int(pause.argmax())
    for i in range(len(probs) - 1, -1, -1):
        if in_move:
            path[i] = state + 1
            came = move_from[i, state]
            if came >= 0:
                in_move, state = False, int(came)
            elif came <= -2:
                state = -2 - int(came)
        else:
            if pause_from[i, state]:
                in_move, state = True, state - 1
    out = []
    starts = [i for i in range(len(path)) if path[i] and (
        i == 0 or path[i - 1] != path[i] or move_from[i, path[i] - 1] != -1)]  # fmt: skip
    for a, b in zip(starts, [*starts[1:], len(path)][: len(starts)], strict=True):
        end = a
        while end + 1 < b and path[end + 1] == path[a]:
            end += 1
        t = int(path[a])
        out.append(Heard(t, a + offset, end + offset, float(probs[a : end + 1, t].max())))
    return out


def join_doubles(heard: list[Heard], gap: int) -> list[Heard]:
    """Two quarter turns of the same layers in the same direction, at most ``gap`` frames from
    the end of one to the start of the next, are one double done as two flicks: M' M' is M2."""
    out: list[Heard] = []
    for h in heard:
        p = out[-1] if out else None
        if p and p.token == h.token and parts(h.token)[2] != 2 and h.first - p.last <= gap:
            axis, layers, _ = parts(h.token)
            out[-1] = Heard(token(axis, layers, 2), p.first, h.last, min(p.score, h.score))
        else:
            out.append(h)
    return out


def align_tokens(probs: np.ndarray, tokens: list[int]) -> list[Heard]:
    """Where each token of a known sequence is written: the most likely path through the
    (frames, N_TOKENS) probabilities that writes exactly ``tokens``. The scores show which
    moves the network recognises for itself (near 1) and which only the known order explains."""
    logp = np.log(np.maximum(probs, 1e-12))
    n, states = len(probs), [BLANK]
    for t in tokens:
        states += [int(t), BLANK]
    S = len(states)
    emit = logp[:, states]  # (n, S): states alternate blank, move, blank, ...
    best = np.full(S, -np.inf)
    best[:2] = emit[0, :2]
    back = np.zeros((n, S), np.int8)
    # From one move straight to the next, unless they are the same symbol.
    jump = np.array([s >= 3 and s % 2 == 1 and states[s] != states[s - 2] for s in range(S)])
    for i in range(1, n):
        one = np.concatenate([[-np.inf], best[:-1]])
        two = np.where(jump, np.concatenate([[-np.inf] * 2, best[:-2]]), -np.inf)
        back[i] = np.argmax([best, one, two], axis=0)
        best = np.max([best, one, two], axis=0) + emit[i]
    s = S - 1 if best[S - 1] >= best[S - 2] else S - 2
    if not np.isfinite(best[s]):
        raise ValueError(f"{len(tokens)} moves do not fit into {n} frames")
    path = [s]
    for i in range(n - 1, 0, -1):
        s -= int(back[i, s])
        path.append(s)
    path = np.array(path[::-1])
    out = []
    for m, t in enumerate(tokens):
        at = np.flatnonzero(path == 2 * m + 1)
        out.append(Heard(int(t), int(at[0]), int(at[-1]), float(probs[at, t].max())))
    return out


def weights_of(path: str | Path) -> tuple[dict, list[dict[str, np.ndarray]]]:
    """The configuration and each voting network's weights, from a ``.pt``
    (``scripts/train_sequence_model.py``; needs PyTorch) or a ``.npz`` (``save_weights``)."""
    path = Path(path)
    if path.suffix == ".npz":
        with np.load(path, allow_pickle=False) as f:
            config, nets = json.loads(str(f["config"])), [{} for _ in range(int(f["nets"]))]
            for key in f.files:
                net, _, name = key.partition("/")
                if name:
                    nets[int(net)][name] = f[key]
        return config, nets
    import torch

    ckpt = torch.load(str(path), map_location="cpu", weights_only=True)
    states = ckpt.get("state_dicts") or [ckpt["state_dict"]]
    return ckpt["config"], [{k: v.float().numpy() for k, v in s.items()} for s in states]


def save_weights(source: str | Path, target: str | Path | IO[bytes]) -> None:
    """The model as a ``.npz``, which runs without PyTorch: what the installed app has."""
    config, nets = weights_of(source)
    arrays = {f"{i}/{k}": v for i, net in enumerate(nets) for k, v in net.items()}
    np.savez(target, config=json.dumps(config), nets=len(nets), **arrays)


class SequenceModel:
    """Trained weights (``weights_of``) on numpy arrays.

    The network of ``build_sequence_net`` written out in matrix products. NumPy hands those to
    Accelerate, Apple's own library, which runs them on the CPU's matrix unit; the network is so
    small that sending it to the GPU or Neural Engine would take longer than computing it."""

    def __init__(self, path: str | Path):
        self.config, nets = weights_of(path)
        self.name = Path(path).stem
        self.blocks = tuple(tuple(b) for b in self.config.get("blocks", BLOCKS))
        self.context = context_of(self.blocks)
        self._nets = [self._prepare(net) for net in nets]

    def _prepare(self, w: dict[str, np.ndarray]) -> dict:
        def matrix(conv: np.ndarray) -> np.ndarray:  # (out, in, kernel) -> (kernel * in, out)
            return np.ascontiguousarray(conv.transpose(2, 1, 0).reshape(-1, conv.shape[0]))

        return {
            "mean": w["mean"], "std": w["std"],
            "enter": (matrix(w["enter.1.weight"]), w["enter.1.bias"]),
            "leave": (matrix(w["leave.weight"]), w["leave.bias"]),
            "blocks": [
                (matrix(w[f"blocks.{i}.0.weight"]), w[f"blocks.{i}.0.bias"],
                 w[f"blocks.{i}.1.weight"], w[f"blocks.{i}.1.bias"])
                for i in range(len(self.blocks))
            ],
        }  # fmt: skip

    def _forward(self, net: dict, x: np.ndarray, pad: bool) -> np.ndarray:
        """(frames, n_in) -> (frames, N_TOKENS) probabilities. Without ``pad`` each layer gives
        only the frames it has all neighbours for: ``context`` fewer at either end."""
        weight, bias = net["enter"]
        x = _silu((x - net["mean"]) / net["std"] @ weight + bias)
        for (dilation, kernel), (weight, bias, gain, shift) in zip(
            self.blocks, net["blocks"], strict=True
        ):
            side = dilation * (kernel // 2)
            wide = np.pad(x, ((side, side), (0, 0))) if pad else x
            n = len(wide) - 2 * side
            near = np.concatenate([wide[k * dilation :][:n] for k in range(kernel)], axis=1)
            y = near @ weight + bias
            y -= y.mean(1, keepdims=True)
            y /= np.sqrt((y * y).mean(1, keepdims=True) + 1e-5)  # LayerNorm's epsilon
            x = wide[side : side + n] + _silu(y * gain + shift)
        weight, bias = net["leave"]
        x = x @ weight + bias
        x = np.exp(x - x.max(1, keepdims=True))
        return x / x.sum(1, keepdims=True)

    def _vote(self, features: np.ndarray, pad: bool) -> np.ndarray:
        x = np.asarray(features, np.float32)
        return sum(self._forward(net, x, pad) for net in self._nets) / len(self._nets)

    def probabilities(self, features: np.ndarray) -> np.ndarray:
        """(frames, n_in) -> (frames, N_TOKENS)."""
        return self._vote(features, pad=True)

    def middle(self, features: np.ndarray) -> np.ndarray:
        """(2 * context + 1, n_in) -> (N_TOKENS,): the frame in the middle only, which is all the
        live reader wants, in a third of the time."""
        return self._vote(features, pad=False)[0]


def _silu(x: np.ndarray) -> np.ndarray:
    return x / (1 + np.exp(-x))


class SequenceDecoder:
    """Streaming: one frame's features in, the moves that are now certain out.

    A frame's output is final once ``model.context`` later frames are in: that is the delay.
    Frames of a slow camera are put on a 60 Hz clock as they come (``on_clock``: the same rows).
    Its first ``FIRST`` gaps say whether it is slow; nothing could be decided before that anyway.
    ``blank`` weighs "nothing" against the moves before the best is taken: above 1 a move needs
    clearer evidence. ``log`` keeps (time, probabilities, features) of every frame decided, mixed
    ones too; ``reset`` leaves it."""

    def __init__(self, model: SequenceModel, blank: float = 1.0):
        self.model, self.context, self.blank = model, model.context, blank
        self.log: list[tuple[float, np.ndarray, np.ndarray]] = []
        self.reset()

    def reset(self) -> None:
        self._x: deque[np.ndarray] = deque(maxlen=2 * self.context + 1)
        self._t: deque[float] = deque(maxlen=2 * self.context + 1)
        self._run: list | None = None  # token, start time, last time, score of the open run
        self._early: list[tuple[np.ndarray, float]] | None = []  # until the camera's rate is known
        self._gaps: deque[float] = deque(maxlen=RECENT)
        self._last: tuple[np.ndarray, float] | None = None  # the last frame read

    def update(self, features: np.ndarray, t: float) -> list[tuple[int, float, float, float]]:
        """Returns (token, start, end, score) of each move finished by this frame."""
        if self._early is None:
            self._gaps.append(t - self._last[1])
            return self._read(features, t)
        self._early.append((features, t))
        return self._begin() if len(self._early) > FIRST else []

    def _begin(self) -> list[tuple[int, float, float, float]]:
        """The first frames, once their gaps have told the camera's rate."""
        early, self._early = self._early, None
        self._gaps.extend(b[1] - a[1] for a, b in zip(early, early[1:], strict=False))
        return [move for features, t in early for move in self._read(features, t)]

    def _read(self, features: np.ndarray, t: float) -> list[tuple[int, float, float, float]]:
        """A frame, after the mixed ones that belong before it."""
        out = []
        if self._last is not None:
            before, t0 = self._last
            n = _to_mix(self._gaps, t - t0) + 1
            for k in range(1, n):
                out += self._push((1 - k / n) * before + k / n * features, t0 + (t - t0) * k / n)
        self._last = (features, t)
        return out + self._push(features, t)

    def _push(self, features: np.ndarray, t: float) -> list[tuple[int, float, float, float]]:
        if not self._x:  # before the first frame: the same cube, at rest
            for i in range(self.context):
                self._x.append(features)
                self._t.append(t - (self.context - i) / FPS)
        self._x.append(features)
        self._t.append(t)
        return self._decide() if len(self._x) == self._x.maxlen else []

    def _decide(self) -> list[tuple[int, float, float, float]]:
        p = self.model.middle(np.stack(self._x))
        k = int(np.argmax(np.concatenate([[p[BLANK] * self.blank], p[1:]])))
        t, done = self._t[self.context], []
        seen = self._x[self.context]
        self.log.append((t, np.asarray(p, np.float16), np.asarray(seen, np.float16)))
        if self._run is not None and k == self._run[0]:
            self._run[2], self._run[3] = t, max(self._run[3], float(p[k]))
            return []
        if self._run is not None:
            done.append(tuple(self._run))
        self._run = None if k == BLANK else [k, t, t, float(p[k])]
        return done

    def flush(self) -> list[tuple[int, float, float, float]]:
        """End of the clip: the last frames, as if the cube then stayed still."""
        out = self._begin() if self._early else []
        if self._x:
            last, t = self._x[-1], self._t[-1]
            for i in range(self.context):
                out += self._push(last, t + (i + 1) / FPS)
        if self._run is not None:
            out.append(tuple(self._run))
        self.reset()
        return out
