"""Per-frame turn estimates -> completed layer turns, streaming or offline.

Each frame's ``TurnEstimate`` says how likely it is that some layer is out of line, which
layer, and its angle modulo 90 degrees. Decoding has three stages.

1. Which layer is turning, frame by frame: an HMM with 10 states (idle, or one of the 9
   camera-aligned layers). Emissions are the turn model's probabilities used as scaled
   likelihoods (``turning`` for idle vs. turning; ``axis_layer_probs``, or ``confidence``
   spread over the rest, for the layer), mixed with a uniform floor so one confident wrong
   frame cannot dominate. Transitions are rates per second, so they adapt to the frame rate
   and to dropped frames. Leaving a state costs a transition: a turn starts and ends only
   when the evidence outweighs it. That is the hysteresis on ``turning``, and it votes over a
   turn's frames, so a frame or two of label flicker stays inside the turn. Layer-to-layer
   transitions handle corner cutting (the next layer starts before the last is seen to
   settle). Viterbi with survivor-path coalescence decides: a frame is final once every
   hypothesis agrees on it, usually one to three frames after the layer settles; ``max_lag``
   caps the wait.
2. How far each run of frames on one layer turned: a frame gives the angle only modulo 90
   degrees. By default (``method="fit"``) the run's angles are compared with a smooth turn by
   each of -2 .. 2 quarters, over all starts and durations; a quarter reads 0 -> 45, then
   -45 -> 0. Each frame's error is clipped, so no single reading decides. The real turn
   model's angles are often 10-20 degrees off near the middle of a turn, and there this
   decodes far more turns than exact unwrapping. Runs shorter than ``fit_min_frames``, and
   everything with ``method="track"``, use a second Viterbi instead: it adds the multiple of
   90 degrees to each frame that gives the track the least acceleration energy, from rest
   before the run to rest after it. That is better on clean angles and very fast flicks, but
   one wrong sign can cancel a turn. Frames confidently showing another layer may carry an
   unrelated angle and are left out (fit) or may be dropped at a fixed cost (track). Zero
   quarters (a blip, an aborted turn) emits nothing.
3. Doubles: one motion through 180 degrees is one run and gives ``X2`` directly. Two
   quarter turns of one layer in the same direction with at most ``merge_gap`` between them
   (and no lost frames) merge into one double: notation writes ``R R`` as ``R2``, and a
   double whose middle passes 90 degrees fast enough to look settled for a frame or two
   arrives this way. A longer pause keeps two quarters; ``R R'`` is never merged.

Output times: ``start``/``end`` are midway between the last frame at rest and the first
frame seen turning (and back), so they mark when the layer is visibly out of line: slow turns
read 20-40 ms shorter than they are.

Latency of the streaming decoder (60 fps, simulated, median / 90th percentile after the
layer settles): 75-110 / 110-160 ms at TPS 6-14, 140 ms at TPS 4. A turn becomes final one
to three frames after it settles; a quarter turn is then held until another layer starts
turning or ``merge_gap`` passes, in case it becomes a double. ``merge_gap=0`` emits quarters
at once (consecutive same-layer quarters then stay separate). Cost: 0.05 ms per frame on
average, a few ms at most when a long run closes. A gap in the estimates longer than
``max_gap`` (cube lost) closes everything and starts again from idle.

Accuracy on simulated streams (``mlcube.moves.simulate``, 3 random solves of 200 moves per
cell; accuracy = 1 - edit distance / moves, doubles, slices and corner cutting included;
noise presets in ``simulate.NOISE``: moderate = 4 deg angle noise, 3% label flicker, 1%
dropped frames, false blips; lossy = moderate plus losing the cube for 30-100 ms every 1000
frames; heavy = 8 deg, 10% flicker in longer, confident bursts, 3% drops plus losses, a blip
a second):

    noise     fps   TPS 4   TPS 6   TPS 8  TPS 10  TPS 12  TPS 14
    clean      40   100.0   100.0   100.0    97.2    80.0    54.2
    clean      60   100.0   100.0   100.0   100.0    99.7    97.7
    moderate   40    99.3    98.3    93.5    86.0    64.3    42.0
    moderate   60   100.0   100.0    99.8    98.2    94.2    87.2
    lossy      60    99.7    99.0    99.5    97.2    93.7    86.8
    heavy      60    76.7    78.0    80.0    73.2    71.5    62.8

With the real turn model see ``docs/findings/turn-tracking-real.html``
(``scripts/evaluate_turns.py``).

Where it breaks. Aliasing: the angle track needs about two frames inside a quarter turn to
tell +90 from -90; with one, its reading sits near 45 degrees and the direction is a coin
flip. A quarter turn at TPS 10 lasts 60-85 ms, so 30 fps fails from TPS 8 and 40 fps from
TPS 10, even without noise. Perception: at 60 fps and TPS 10-12 a turn spans two to four
frames, and once drops and flicker hit, a few percent of turns keep one or no frame showing
the right layer; those are mostly lost (on turns with two good frames the decoder stays above
99% at TPS 10). Losing the cube mid-turn hides the turn or its end, and a gap just before a
run can make a double the smoother reading of a quarter. Heavy noise: two or three confident
wrong labels relabel a short turn, and blips with noisy angles become spurious moves.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass, field, replace

import numpy as np

from mlcube.moves.turns import QUARTER, CameraTurn, TimedMove, TurnEstimate
from mlcube.moves.view import DEFAULT_VIEW, SolverView

N_LAYERS = 9  # layer index = axis * 3 + layer + 1
IDLE = 0  # HMM state 0; state j > 0 is layer index j - 1


def layer_index(axis: int, layer: int) -> int:
    return axis * 3 + layer + 1


@dataclass
class DecoderParams:
    """Tuning of ``TurnDecoder``. Rates are per second, times in seconds. Costs in the angle
    track are written as the second difference (degrees, at the frame rate) that costs as
    much, so they mean the same at any frame rate. Defaults tuned on ``simulate`` streams."""

    # HMM over which layer turns
    start_rate: float = 10.0  # idle -> some layer turning
    end_rate: float = 20.0  # turning -> idle
    switch_rate: float = 10.0  # turning -> another layer turning (corner cutting)
    turning_prior: float = 0.5  # prior P(turning) the turn model's outputs are relative to
    turning_clip: float = 0.02  # clip ``turning`` to [clip, 1 - clip]
    label_floor: float = 0.15  # weight of a uniform mix-in to the per-frame layer probabilities
    max_lag: float = 0.5  # streaming: force decisions on frames older than this
    max_gap: float = 0.3  # no estimates for this long (cube lost): close everything, restart
    # How far a run turned: "fit" compares its angles with whole turns (robust to readings that
    # are 10-20 degrees off), "track" unwraps them exactly (needs clean angles)
    method: str = "fit"
    fit_min_frames: int = 3  # shorter runs always use "track": too few readings to fit
    fit_sigma_deg: float = 8.0  # typical error of one angle reading
    fit_clip_deg: float = 35.0  # errors count at most this much, so one frame cannot decide
    fit_nothing: float = 0.0  # extra cost of calling a run no turn at all, in nats
    fit_double: float = 1.0  # extra cost of a double over a quarter turn
    # Exact angle track (short runs, or method "track")
    turn_prior_deg: float = 50.0  # cost of reading a run as no turn at all
    outlier_deg: float = 40.0  # cost of dropping a frame that shows another layer; drops
    # readings about outlier_deg / sqrt(6) (16 degrees) or more off the track
    max_quarters: int = 3  # candidates per frame: this many quarter turns either way
    settle_window: float = 0.15  # frames this close before / after a run set its start / end
    # Doubles
    merge_gap: float = 0.12  # same-layer same-direction quarters closer than this -> double


@dataclass
class _Frame:
    t: float
    turning: float
    label: int  # reported layer index 0..8
    angle: float
    probs: np.ndarray  # (9,) per-layer probability, raw


@dataclass
class _Run:
    label: int
    prev: _Frame | None  # last final frame before the run
    frames: list[_Frame] = field(default_factory=list)


def _frame(est: TurnEstimate) -> _Frame:
    label = layer_index(est.axis, est.layer)
    if est.axis_layer_probs is not None:
        probs = np.asarray(est.axis_layer_probs, float).reshape(N_LAYERS)
        probs = probs / max(probs.sum(), 1e-9)
    else:
        conf = min(max(float(est.confidence), 0.0), 1.0)
        probs = np.full(N_LAYERS, (1 - conf) / (N_LAYERS - 1))
        probs[label] = conf
    return _Frame(float(est.timestamp), float(est.turning), label, float(est.angle), probs)


class TurnDecoder:
    """Streaming decoder: feed every frame's estimate in time order (skip frames without a
    cube), get back the turns completed so far. ``flush`` at the end of the stream."""

    def __init__(self, params: DecoderParams | None = None) -> None:
        self.params = params or DecoderParams()
        self._reset()

    def _reset(self) -> None:
        self._delta: np.ndarray | None = None  # Viterbi log scores of the newest frame
        self._buf: list[_Frame] = []  # undecided frames
        self._bps: list[np.ndarray | None] = []  # backpointers into the previous frame
        self._last: _Frame | None = None  # newest final frame
        self._run: _Run | None = None
        self._pending: CameraTurn | None = None
        self._gap_t = -math.inf  # time of the latest frame after lost frames
        self._out: list[CameraTurn] = []
        self._dts: deque[float] = deque([1 / 60], maxlen=31)  # recent frame periods

    @property
    def _dt(self) -> float:
        """Typical frame period (median of recent ones, so dropped frames do not count)."""
        return float(np.median(self._dts))

    # ---- public API ----------------------------------------------------------------------

    def update(self, est: TurnEstimate) -> list[CameraTurn]:
        """Add one frame. Returns the turns completed (and decided) by this frame."""
        f = _frame(est)
        t_prev = self._buf[-1].t if self._buf else (self._last.t if self._last else None)
        if t_prev is not None:
            if f.t <= t_prev:
                return []  # out of order or duplicate
            dt = f.t - t_prev
            if dt > self.params.max_gap:
                self._finalize_all()
                self._delta = None
            else:
                self._dts.append(dt)
        self._step(f)
        self._decide()
        self._release_pending(self._last.t if self._last else f.t)
        return self._take()

    def flush(self) -> list[CameraTurn]:
        """End of stream: decide every remaining frame and return the last turns. The decoder
        is then empty and can start a new stream."""
        self._finalize_all()
        self._release_pending(math.inf)
        out = self._take()
        self._reset()
        return out

    # ---- stage 1: which layer (HMM) --------------------------------------------------------

    def _log_emission(self, f: _Frame) -> np.ndarray:
        p = self.params
        turning = min(max(f.turning, p.turning_clip), 1 - p.turning_clip)
        q = (1 - p.label_floor) * f.probs + p.label_floor / N_LAYERS
        e = np.empty(N_LAYERS + 1)
        e[IDLE] = math.log(1 - turning) - math.log(1 - p.turning_prior)
        e[1:] = math.log(turning) + np.log(q) - math.log(p.turning_prior / N_LAYERS)
        return e

    def _log_transition(self, dt: float) -> np.ndarray:
        """(from, to) log transition probabilities over ``dt`` seconds."""
        p = self.params
        start = 1 - math.exp(-p.start_rate * dt)
        leave = 1 - math.exp(-(p.end_rate + p.switch_rate) * dt)
        to_idle = leave * p.end_rate / (p.end_rate + p.switch_rate)
        T = np.full((N_LAYERS + 1, N_LAYERS + 1), (leave - to_idle) / (N_LAYERS - 1))
        T[IDLE, :] = start / N_LAYERS
        T[IDLE, IDLE] = 1 - start
        T[1:, IDLE] = to_idle
        np.fill_diagonal(T[1:, 1:], 1 - leave)
        return np.log(np.maximum(T, 1e-300))

    def _step(self, f: _Frame) -> None:
        e = self._log_emission(f)
        if self._delta is None:  # stream start, or after a long gap: idle is most likely
            prior = np.full(N_LAYERS + 1, math.log(0.1 / N_LAYERS))
            prior[IDLE] = math.log(0.9)
            self._delta = prior + e
            bp = None
        else:
            t_prev = self._buf[-1].t if self._buf else self._last.t
            scores = self._delta[:, None] + self._log_transition(f.t - t_prev)
            bp = np.argmax(scores, axis=0)
            self._delta = scores[bp, np.arange(N_LAYERS + 1)] + e
        self._delta -= self._delta.max()
        self._buf.append(f)
        self._bps.append(bp)

    def _path(self, end: int, state: int) -> list[int]:
        """States of buffered frames 0..end, tracing back from ``state`` at ``end``."""
        states = [state]
        for i in range(end, 0, -1):
            state = int(self._bps[i][state])
            states.append(state)
        return states[::-1]

    def _decide(self) -> None:
        """Finalize the frames every surviving hypothesis agrees on, then force any frame
        older than ``max_lag``."""
        paths = np.arange(N_LAYERS + 1)
        for i in range(len(self._buf) - 1, -1, -1):
            if np.all(paths == paths[0]):
                self._finalize(i + 1, self._path(i, int(paths[0])))
                break
            if i == 0 or self._bps[i] is None:
                break
            paths = self._bps[i][paths]
        if self._buf and self._buf[-1].t - self._buf[0].t > self.params.max_lag:
            n = sum(f.t < self._buf[-1].t - self.params.max_lag for f in self._buf)
            states = self._path(len(self._buf) - 1, int(np.argmax(self._delta)))
            self._finalize(n, states[:n])

    def _finalize(self, n: int, states: list[int]) -> None:
        for f, s in zip(self._buf[:n], states, strict=True):
            self._consume(f, s)
        del self._buf[:n], self._bps[:n]
        if self._bps:
            self._bps[0] = None  # its predecessor is final now

    def _finalize_all(self) -> None:
        if self._buf:
            self._finalize(
                len(self._buf), self._path(len(self._buf) - 1, int(np.argmax(self._delta)))
            )
        if self._run is not None:
            self._close_run(None, IDLE)

    # ---- stage 2: how far (angle unwrap per run) ------------------------------------------

    def _consume(self, f: _Frame, state: int) -> None:
        run = self._run
        if self._last is not None and f.t - self._last.t > 3 * self._dt:
            self._gap_t = f.t  # frames were lost here: do not merge turns across it
        if run is not None and state != run.label + 1:
            self._close_run(f, state)
        if state != IDLE and (self._run is None):
            if self._pending is not None and self._pending_label() != state - 1:
                self._emit(self._pending)
                self._pending = None
            self._run = _Run(state - 1, self._last)
        if self._run is not None:
            self._run.frames.append(f)
        self._last = f

    def _close_run(self, nxt: _Frame | None, nxt_state: int) -> None:
        run, self._run = self._run, None
        turn = self._measure(run, nxt, nxt_state)
        if turn is not None:
            self._candidate(turn)

    def _measure(self, run: _Run, nxt: _Frame | None, nxt_state: int) -> CameraTurn | None:
        p = self.params
        frames = run.frames
        # The track starts at rest at 0 on the frame before the run, and ends at rest on the
        # idle frame after it if that is near enough (after a longer gap, anything may have
        # happened). Frames confidently showing another layer turning may carry an angle about
        # something else: the track may drop them as outliers. All other frames are kept.
        t0 = run.prev.t if run.prev is not None else frames[0].t - self._dt
        times = [t0 - self._dt, t0] + [f.t for f in frames]
        angles = [0.0, 0.0] + [f.angle for f in frames]
        suspect = [False, False] + [f.label != run.label and f.turning >= 0.5 for f in frames]
        settled = nxt is not None and nxt_state == IDLE and nxt.t - frames[-1].t <= 4 * self._dt
        if settled:
            times.append(nxt.t)
            angles.append(nxt.angle)
            suspect.append(False)
        if p.method == "fit" and len(frames) >= p.fit_min_frames:
            keep = [not s for s in suspect]
            q = fit_turn(np.array(times)[keep], np.array(angles)[keep], self._dt, p)
            return self._turn(run, nxt, q)
        fixed = np.zeros(len(times), bool)
        fixed[:2] = True
        skip = np.where(suspect, math.radians(p.outlier_deg) ** 2 / self._dt**3, np.inf)
        theta, kept = unwrap_turn(
            np.array(times),
            np.array(angles),
            fixed,
            p.max_quarters,
            skip,
            rest_end=settled,
            zero_cost=math.radians(p.turn_prior_deg) ** 2 / self._dt**3,
        )
        return self._turn(run, nxt, round(theta[np.flatnonzero(kept)[-1]] / QUARTER))

    def _turn(self, run: _Run, nxt: _Frame | None, q: int) -> CameraTurn | None:
        """The run as ``q`` quarter turns (-2 .. 2), timed by its first and last frame."""
        if q == 0:
            return None
        frames, close = run.frames, self.params.settle_window
        start = frames[0].t
        if run.prev is not None and start - run.prev.t <= close:
            start = (start + run.prev.t) / 2
        end = frames[-1].t
        if nxt is not None and nxt.t - end <= close:
            end = (end + nxt.t) / 2
        axis, layer = divmod(run.label, 3)
        return CameraTurn(axis, layer - 1, q, start, end)

    # ---- stage 3: doubles ------------------------------------------------------------------

    def _pending_label(self) -> int:
        return layer_index(self._pending.axis, self._pending.layer)

    def _candidate(self, turn: CameraTurn) -> None:
        pend = self._pending
        if (
            pend is not None
            and (pend.axis, pend.layer) == (turn.axis, turn.layer)
            and pend.quarter_turns == turn.quarter_turns
            and abs(turn.quarter_turns) == 1
            and turn.start - pend.end <= self.params.merge_gap
            and self._gap_t <= pend.end
        ):
            self._pending = None
            self._emit(
                CameraTurn(turn.axis, turn.layer, 2 * turn.quarter_turns, pend.start, turn.end)
            )
            return
        if pend is not None:
            self._emit(pend)
            self._pending = None
        if abs(turn.quarter_turns) == 1 and self.params.merge_gap > 0:
            self._pending = turn
        else:
            self._emit(turn)

    def _release_pending(self, now: float) -> None:
        pend = self._pending
        if pend is None or now - pend.end <= self.params.merge_gap:
            return
        if self._run is not None and self._run.label == self._pending_label():
            return  # the same layer is turning again: it may still merge
        self._emit(pend)
        self._pending = None

    def _emit(self, turn: CameraTurn) -> None:
        self._out.append(turn)

    def _take(self) -> list[CameraTurn]:
        out, self._out = self._out, []
        return out


def fit_turn(times: np.ndarray, angles: np.ndarray, dt: float, p: DecoderParams) -> int:
    """Quarter turns (-2 .. 2) whose smooth motion best explains angles known modulo 90 degrees.

    A quarter turn reads 0 -> 45, then -45 -> 0 (the mirror image when turned the other way).
    Every start and duration on a half-frame grid is tried; the cost is the squared angle
    error in units of ``fit_sigma_deg``, clipped per frame, plus a prior per outcome.
    """
    sigma, clip = math.radians(p.fit_sigma_deg), math.radians(p.fit_clip_deg)

    def cost(track: np.ndarray) -> np.ndarray:
        err = (angles - track + QUARTER / 2) % QUARTER - QUARTER / 2
        return 0.5 * (np.minimum(np.abs(err), clip) ** 2).sum(-1) / sigma**2

    span = times[-1] - times[0]
    starts = np.arange(times[0] - dt, times[-1], dt / 2)
    lengths = np.arange(2 * dt, span + 3 * dt, dt / 2)
    s, d = (g.ravel()[:, None] for g in np.meshgrid(starts, lengths))
    ok = (s + d <= times[-1] + 2 * dt).ravel()  # the turn ends about when the run does
    x = np.clip((times[None] - s[ok]) / d[ok], 0, 1)
    motion = QUARTER * x * x * (3 - 2 * x)
    best_q, best = 0, float(cost(np.zeros_like(angles))) + p.fit_nothing
    for q in (1, -1, 2, -2) if len(motion) else ():
        c = float(cost(q * motion).min()) + (p.fit_double if abs(q) == 2 else 0.0)
        if c < best:
            best_q, best = q, c
    return best_q


def unwrap_turn(
    times: np.ndarray,
    angles: np.ndarray,
    fixed: np.ndarray,
    max_quarters: int = 3,
    skip_cost: np.ndarray | float = math.inf,
    max_skip: int = 2,
    rest_end: bool = False,
    zero_cost: float = 0.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Angles known modulo 90 degrees -> the continuous track with the least acceleration
    energy, sum((v2 - v1)^2 / mean(dt)) over consecutive kept points.

    A point may be dropped as an outlier at its ``skip_cost`` (per point, or one value for
    all; inf: always kept), at most ``max_skip`` in a row, so one wild reading cannot bend
    the track. ``fixed`` points are kept at their given angle. ``rest_end``: the last point
    is at rest (a turn ends with the layer stopped), so arriving there fast costs as much as
    stopping within one more frame. ``zero_cost`` is added to tracks that end where they
    started (a prior: a run the HMM found is more likely a turn than nothing); tracks cannot
    end more than two quarter turns away. Returns (angles, kept);
    dropped points get the candidate nearest the track around them.
    """
    n = len(times)
    ks = np.arange(-max_quarters, max_quarters + 1)
    nk = len(ks)
    cand = angles[:, None] + QUARTER * ks[None, :]  # (n, K)
    bad = np.where(fixed[:, None] & (ks[None, :] != 0), np.inf, 0.0)  # (n, K)
    kept = np.ones(n, bool)
    if n <= 2:  # nothing to bend: least motion
        idx = [int(np.argmin(bad[0] + np.abs(cand[0])))]
        if n == 2:
            idx.append(int(np.argmin(bad[1] + np.abs(cand[1] - cand[0, idx[0]]))))
        return cand[np.arange(n), idx], kept
    skip = np.broadcast_to(np.asarray(skip_cost, float), (n,)).copy()
    skip[fixed] = np.inf
    s_max = max_skip if np.isfinite(skip).any() else 0
    # cost[(j, i)][a, b]: least energy of a track whose last two kept points are j < i, at
    # candidates a and b; back[(j, i)][a, b]: the kept point before j and its candidate.
    cost = {(0, 1): bad[0][:, None] + bad[1][None, :]}
    back: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}
    for i in range(1, n - 1):
        for j in range(max(0, i - s_max - 1), i):
            if (j, i) not in cost:
                continue
            for m in range(i + 1, min(n, i + s_max + 2)):
                skipped = float(skip[i + 1 : m].sum())
                if math.isinf(skipped):
                    break
                d1, d2 = max(times[i] - times[j], 1e-4), max(times[m] - times[i], 1e-4)
                v1 = (cand[i][None, :, None] - cand[j][:, None, None]) / d1
                v2 = (cand[m][None, None, :] - cand[i][None, :, None]) / d2
                total = cost[(j, i)][:, :, None] + (v2 - v1) ** 2 / ((d1 + d2) / 2)
                total = total + bad[m][None, None, :] + skipped
                a = np.argmin(total, axis=0)  # (b, c)
                best = np.take_along_axis(total, a[None], 0)[0]
                if (i, m) not in cost:
                    cost[(i, m)], back[(i, m)] = best, (np.full((nk, nk), j), a)
                else:
                    better = best < cost[(i, m)]
                    pj, pa = back[(i, m)]
                    cost[(i, m)] = np.where(better, best, cost[(i, m)])
                    back[(i, m)] = (np.where(better, j, pj), np.where(better, a, pa))
    best_val, best_key, best_flat = math.inf, (0, 1), 0
    for (j, i), c in cost.items():
        skipped = float(skip[i + 1 :].sum())
        if i < n - 1 - s_max or math.isinf(skipped):
            continue
        if rest_end and i == n - 1:
            d1 = max(times[i] - times[j], 1e-4)
            c = c + ((cand[i][None, :] - cand[j][:, None]) / d1) ** 2 / d1
        quarters = np.abs(np.round(cand[i] / QUARTER))
        c = c + np.where(quarters == 0, zero_cost, np.where(quarters > 2, np.inf, 0.0))[None, :]
        flat = int(np.argmin(c))
        val = float(c.flat[flat]) + skipped
        if val < best_val:
            best_val, best_key, best_flat = val, (j, i), flat
    j, i = best_key
    kj, ki = np.unravel_index(best_flat, (nk, nk))
    idx = np.full(n, -1)
    idx[i], idx[j] = ki, kj
    while (j, i) != (0, 1):
        pj, pa = back[(j, i)]
        j, i, kj, ki = int(pj[kj, ki]), j, int(pa[kj, ki]), kj
        idx[j] = kj
    kept = idx >= 0
    theta = np.full(n, np.nan)
    theta[kept] = cand[kept, idx[kept]]
    for s in np.flatnonzero(~kept):
        guess = np.interp(times[s], times[kept], theta[kept])
        theta[s] = cand[s, np.argmin(np.abs(cand[s] - guess))]
    return theta, kept


def decode(
    estimates: Iterable[TurnEstimate], params: DecoderParams | None = None
) -> list[CameraTurn]:
    """Offline decoding of a whole stream (same algorithm, no lag limit)."""
    dec = TurnDecoder(replace(params or DecoderParams(), max_lag=math.inf))
    out: list[CameraTurn] = []
    for est in estimates:
        out += dec.update(est)
    return out + dec.flush()


def to_moves(turns: Iterable[CameraTurn], view: SolverView = DEFAULT_VIEW) -> list[TimedMove]:
    """Camera turns -> moves in the solver's notation for camera placement ``view``."""
    return [view.timed_move(t) for t in turns]
