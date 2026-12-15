"""Synthetic turn-model output: ground-truth turns -> a realistic ``TurnEstimate`` stream.

Used to test and tune the move decoder, and to evaluate the full pipeline before there is
labelled real footage. Two steps, both seeded:

1. ``schedule`` (or ``random_turns``) times a list of layer turns like a solver at a given
   TPS: each layer moves along a smooth minimum-jerk angle profile, doubles take longer,
   the next turn on another axis may start before the last one settles (corner cutting),
   and there are occasional recognition pauses.
2. ``simulate`` samples that motion at a frame rate, the way a turn model would report it:
   the most out-of-line layer is the one seen, its angle is wrapped to [-45, 45) degrees
   with noise, ``turning`` rises with how visibly out of line it is (so it dips when a double
   passes 90 degrees), labels flicker in short bursts, frames are dropped (singly and in
   bursts, when the cube is lost), and the idle cube gives false turning blips.

Every knob is in ``TurnModelNoise`` and ``SolveStyle``; ``NOISE`` has presets (clean,
moderate, lossy, heavy). ``FrameTruth`` records what each returned frame really showed, to
score a turn model frame by frame or to tell decoder errors from perception errors.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mlcube.moves.turns import QUARTER, CameraTurn, TurnEstimate, wrap_angle

N_LAYERS = 9


@dataclass(frozen=True)
class SolveStyle:
    """How the simulated solver turns."""

    tps: float = 6.0  # moves per second while executing (pauses not counted)
    double_prob: float = 0.2  # share of moves that are doubles
    slice_prob: float = 0.05  # share of moves that are slices (layer 0)
    busy: tuple[float, float] = (0.6, 0.85)  # share of a move's time slot the layer moves
    double_time: float = 1.5  # a double's slot relative to a quarter's
    cut_prob: float = 0.5  # chance the next turn, if on another axis, starts before this ends
    overlap: tuple[float, float] = (0.0, 0.25)  # by this share of the current turn's duration
    pause_prob: float = 0.05  # chance of a pause after a move
    pause: tuple[float, float] = (0.3, 1.0)  # pause length range, seconds
    skew: tuple[float, float] = (0.8, 1.25)  # per-turn time warp of the profile (asymmetry)


@dataclass(frozen=True)
class TurnModelNoise:
    """How the simulated turn model errs."""

    angle_sigma_deg: float = 4.0  # angle noise
    turning_logit_sigma: float = 0.7  # noise on ``turning`` in logit space
    visible_deg: float = 6.0  # out-of-line angle at which ``turning`` is 0.5
    idle_turning: float = 0.03  # ``turning`` of a cube at rest, before noise
    flicker_rate: float = 0.03  # chance per turning frame that a wrong-label burst starts
    flicker_frames: int = 2  # longest burst
    flicker_continue: float = 0.3  # chance a burst goes on for another frame
    flicker_conf: tuple[float, float] = (0.4, 0.75)  # confidence in the wrong label
    flicker_garbage: float = 0.5  # chance a flicker frame's angle is unrelated to the turn
    flicker_true_share: float = 0.5  # share of the leftover probability the true layer keeps
    drop_rate: float = 0.01  # chance a single frame is dropped
    drop_burst_rate: float = 0.0  # chance per frame that the cube is lost for a while
    drop_burst: tuple[float, float] = (0.03, 0.1)  # how long, seconds
    blip_rate: float = 0.3  # false turning blips per second of idle
    blip_frames: int = 2  # longest blip
    jitter: float = 0.1  # timestamp jitter, share of the frame period
    probs: bool = True  # fill ``axis_layer_probs`` (else only ``confidence``)


# moderate: 4 deg angle noise, 3% of turning frames flicker (mostly single frames), 1% of
# frames dropped, a false blip every 3 s. lossy: moderate, and the cube is lost for 30-100 ms
# once every 1000 frames (17 s at 60 fps). heavy: all of it worse.
NOISE = {
    "clean": TurnModelNoise(
        angle_sigma_deg=0.0,
        turning_logit_sigma=0.0,
        flicker_rate=0.0,
        drop_rate=0.0,
        drop_burst_rate=0.0,
        blip_rate=0.0,
        jitter=0.0,
    ),
    "moderate": TurnModelNoise(),
    "lossy": TurnModelNoise(drop_burst_rate=0.001),
    "heavy": TurnModelNoise(
        angle_sigma_deg=8.0,
        turning_logit_sigma=1.2,
        flicker_rate=0.1,
        flicker_frames=3,
        flicker_continue=0.5,
        flicker_conf=(0.5, 0.9),
        drop_rate=0.03,
        drop_burst_rate=0.003,
        drop_burst=(0.05, 0.25),
        blip_rate=1.0,
        flicker_true_share=0.2,
    ),
}


def random_layer_turns(
    n: int, rng: np.random.Generator, double_prob: float = 0.2, slice_prob: float = 0.05
) -> list[tuple[int, int, int]]:
    """``n`` random (axis, layer, quarter_turns), never the same layer twice in a row (that
    would be one move in notation). Doubles turn either way."""
    out: list[tuple[int, int, int]] = []
    while len(out) < n:
        axis = int(rng.integers(3))
        layer = 0 if rng.random() < slice_prob else int(rng.choice((-1, 1)))
        if out and out[-1][:2] == (axis, layer):
            continue
        amount = 2 if rng.random() < double_prob else 1
        out.append((axis, layer, amount * int(rng.choice((-1, 1)))))
    return out


def schedule(
    layer_turns: list[tuple[int, int, int]],
    rng: np.random.Generator,
    style: SolveStyle = SolveStyle(),
    start: float = 0.5,
) -> list[CameraTurn]:
    """Time (axis, layer, quarter_turns) like a solver turning at ``style.tps``: the moves
    span exactly ``len / tps`` seconds from first start to last end, plus pauses."""
    n = len(layer_turns)
    rel: list[tuple[float, float]] = []  # (start, end) before scaling and pauses
    t = 0.0
    for i, (axis, _, q) in enumerate(layer_turns):
        slot = (style.double_time if abs(q) == 2 else 1.0) * rng.uniform(0.85, 1.15)
        duration = slot * rng.uniform(*style.busy)
        rel.append((t, t + duration))
        step = slot
        if i + 1 < n and layer_turns[i + 1][0] != axis and rng.random() < style.cut_prob:
            # Corner cutting: the next layer starts before this one has settled.
            step = duration * (1 - rng.uniform(*style.overlap))
        t += step
    if not rel:
        return []
    scale = n / style.tps / max(max(e for _, e in rel), 1e-9)
    turns: list[CameraTurn] = []
    offset = start
    for (axis, layer, q), (s, e) in zip(layer_turns, rel, strict=True):
        turns.append(CameraTurn(axis, layer, q, offset + s * scale, offset + e * scale))
        if rng.random() < style.pause_prob:
            offset += rng.uniform(*style.pause)
    return turns


def random_turns(
    n: int, rng: np.random.Generator, style: SolveStyle = SolveStyle(), start: float = 0.5
) -> list[CameraTurn]:
    """``n`` random turns timed by ``style``."""
    return schedule(
        random_layer_turns(n, rng, style.double_prob, style.slice_prob), rng, style, start
    )


def _profile(u: float, skew: float) -> float:
    """Minimum-jerk 0 -> 1 over u in [0, 1], time-warped by ``skew`` (1 = symmetric)."""
    u = min(max(u, 0.0), 1.0) ** skew
    return u**3 * (10 - 15 * u + 6 * u * u)


def turn_angle(turn: CameraTurn, t: float, skew: float = 1.0) -> float:
    """True angle (radians, right-handed about +axis) of ``turn``'s layer at time ``t``."""
    u = (t - turn.start) / max(turn.end - turn.start, 1e-9)
    return turn.quarter_turns * QUARTER * _profile(u, skew)


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def _logit(p: float) -> float:
    p = min(max(p, 1e-6), 1 - 1e-6)
    return math.log(p / (1 - p))


@dataclass(frozen=True)
class FrameTruth:
    """What a simulated frame really showed, to score turn models or diagnose decoders."""

    timestamp: float
    turn: CameraTurn | None  # the most out-of-line layer's turn; None when all are aligned
    angle: float  # its true angle, wrapped to [-pi/4, pi/4)
    visible: bool  # out of line enough that ``turning`` is above 0.5 before noise
    flicker: bool  # the reported layer is wrong
    garbage: bool  # the reported angle is unrelated to the turn
    blip: bool  # a false turning blip


def simulate(
    turns: list[CameraTurn],
    rng: np.random.Generator,
    fps: float = 60.0,
    noise: TurnModelNoise = TurnModelNoise(),
    t0: float | None = None,
    t1: float | None = None,
    skew: tuple[float, float] | None = (0.8, 1.25),
    truth: list[FrameTruth] | None = None,
) -> list[TurnEstimate]:
    """Per-frame turn estimates for ``turns`` seen at ``fps`` from ``t0`` to ``t1`` (default:
    0.5 s around the turns). ``skew`` draws each turn's profile asymmetry (None: symmetric).
    If ``truth`` is given, a ``FrameTruth`` is appended to it for every estimate returned."""
    turns = sorted(turns, key=lambda tr: tr.start)
    if t0 is None:
        t0 = (turns[0].start if turns else 0.0) - 0.5
    if t1 is None:
        t1 = (max(tr.end for tr in turns) if turns else 0.0) + 0.5
    skews = [rng.uniform(*skew) if skew else 1.0 for _ in turns]
    period = 1 / fps
    n_frames = int((t1 - t0) * fps) + 1
    out: list[TurnEstimate] = []
    lo = 0  # first turn that may still be active
    drop_until = -math.inf
    flicker_left, flicker_label = 0, 0
    blip_left = 0
    for k in range(n_frames):
        t = t0 + k * period + rng.uniform(-0.5, 0.5) * noise.jitter * period
        # Ground truth: the most out-of-line layer.
        while lo < len(turns) and turns[lo].end < t - 1.0:
            lo += 1
        best, best_off, best_angle = None, 0.0, 0.0
        for i in range(lo, len(turns)):
            tr = turns[i]
            if tr.start > t:
                break
            if tr.end < t:
                continue
            a = wrap_angle(turn_angle(tr, t, skews[i]))
            if best is None or abs(a) > best_off:
                best, best_off, best_angle = tr, abs(a), a
        # Dropped frames: still advance the random state of the turn model below.
        if rng.random() < noise.drop_burst_rate:
            drop_until = t + rng.uniform(*noise.drop_burst)
        dropped = t < drop_until or rng.random() < noise.drop_rate

        true_label = int(rng.integers(N_LAYERS))
        if best is not None:
            true_label = best.axis * 3 + best.layer + 1
            p = _sigmoid((math.degrees(best_off) - noise.visible_deg) / 1.5)
            p = max(p, noise.idle_turning)
            angle = best_angle
        else:
            p, angle = noise.idle_turning, 0.0
        idle = p < 0.5
        if idle and blip_left == 0 and rng.random() < noise.blip_rate * period:
            blip_left = int(rng.integers(1, noise.blip_frames + 1))
        label, conf = true_label, rng.uniform(0.75, 0.98)
        garbage = blip = flickered = False
        if idle and blip_left > 0:
            blip = True
            blip_left -= 1
            p = rng.uniform(0.6, 0.95)
            label, conf = int(rng.integers(N_LAYERS)), rng.uniform(0.4, 0.9)
            angle += rng.normal(0, math.radians(5))
            true_label = label
        elif idle:
            # A cube at rest (or a layer barely moving): the layer guess is weak.
            if best is None or rng.random() < 0.5:
                label = int(rng.integers(N_LAYERS))
            conf = rng.uniform(0.2, 0.5)
        else:
            if flicker_left == 0 and rng.random() < noise.flicker_rate:
                flicker_left = 1
                while flicker_left < noise.flicker_frames and rng.random() < noise.flicker_continue:
                    flicker_left += 1
                flicker_label = (true_label + int(rng.integers(1, N_LAYERS))) % N_LAYERS
            if flicker_left > 0:
                flicker_left -= 1
                label, conf = flicker_label, rng.uniform(*noise.flicker_conf)
                garbage = rng.random() < noise.flicker_garbage
                flickered = True
        turning = _sigmoid(_logit(p) + rng.normal(0, noise.turning_logit_sigma or 1e-12))
        if garbage:
            measured = rng.uniform(-math.pi / 4, math.pi / 4)
        else:
            measured = wrap_angle(angle + rng.normal(0, math.radians(noise.angle_sigma_deg)))
        probs = None
        if noise.probs:
            rest = rng.dirichlet(np.full(N_LAYERS, 0.5)) * (1 - conf)
            rest[label] = 0.0
            if label != true_label:
                share = noise.flicker_true_share * (1 - conf)
                rest *= (1 - conf - share) / max(rest.sum(), 1e-12)
                rest[true_label] += share
            else:
                rest *= (1 - conf) / max(rest.sum(), 1e-12)
            rest[label] = conf
            probs = rest.reshape(3, 3)
        if dropped:
            continue
        if truth is not None:
            truth.append(FrameTruth(float(t), best, best_angle, not idle, flickered, garbage, blip))
        out.append(
            TurnEstimate(
                timestamp=float(t),
                turning=float(turning),
                axis=label // 3,
                layer=label % 3 - 1,
                angle=float(measured),
                confidence=float(conf),
                axis_layer_probs=probs,
            )
        )
    return out


def simulate_solve(
    n: int,
    seed: int = 0,
    fps: float = 60.0,
    style: SolveStyle = SolveStyle(),
    noise: TurnModelNoise | str = "moderate",
) -> tuple[list[CameraTurn], list[TurnEstimate]]:
    """Convenience: ``n`` random turns and their estimate stream, from one seed."""
    rng = np.random.default_rng(seed)
    noise = NOISE[noise] if isinstance(noise, str) else noise
    turns = random_turns(n, rng, style)
    return turns, simulate(turns, rng, fps, noise, skew=style.skew)
