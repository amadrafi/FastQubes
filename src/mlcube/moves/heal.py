"""Repairs the moves read during a solve, and says whether the repair can be trusted.

Reading moves makes mistakes: wrong, missed and invented moves (about a third of a real solve's
moves). But a solve starts from a known state and ends solved, and the camera sees the cube's
colours whenever it is still. ``heal`` finds the most likely moves that do all of that, and
``verify`` checks a move list against the same evidence.

What is used:

- the reading model's probabilities for every frame (``SolveTrace.probs``), turned into places
  where a move may have been made (``Slot``: what the reader wrote, or nearly wrote) and gaps
  between them where a move may have been missed (``Gap``). The reader's mistakes are modelled
  as fitted on drills: a double read for a single turn, other layers about the axis, turns
  missed in runs of moves, whole-cube rotations missed in pauses;
- checkpoints (``Checkpoint``): still moments whose colours were read, grouped. The state there
  should show the stickers seen on top and on the side towards the camera (``READ``), each
  weighed by how often stickers read that way were right on training drills (``STICKERS``: by
  how many sightings agree and how sure they were). A checkpoint may show another state (mid-
  move): then no state is held to it, so no single checkpoint moves a path by more than a few
  nats (``Checkpoint.fit``). Sightings near a turn are not used. Stickers of a drill's start
  that nobody saw (``heal(seen=...)``) count neither way;
- how people solve: which moves follow which (a prior that chooses among the moves a place may
  hold, ``_normaliser``), that nobody turns a layer straight back (``_again``), how far a CFOP
  solve is (which prior applies), and the last-layer algorithms: the tables', and the solver's
  own, learned from their healed solves (``learn_algorithms``, ``Settings.learned``).

The search: between two checkpoints there are few moves, so every reading of that stretch
within reach of the probabilities is listed (``_enumerate``: each slot kept, changed or
dropped, moves added in gaps), best first; a long stretch is cut in two. A beam over cube
states chains the stretches from the start state to solved, scoring each state against the
checkpoint that ends its stretch (by sticker index, ``_matches``, when there are many). A first
beam runs back from the solved end (``_look_back``), so that the forward beam keeps states whose
future fits however unlikely their past looked so far. OLL and PLL algorithms are offered whole
(``_offer``). Stretches whose list was too short are listed again, longer.

``verify`` and ``Healing.verified``: the answer starts at the start state, ends solved,
contradicts no firm sticker (read alike by several sightings, ``Settings.firm``), every stretch
was listed beyond it, and the explanations that track the cube otherwise (another state at a
checkpoint whose colours were read) are together unlikely: by calibrated odds
(``Rival.odds``: the search's scores are over-confident, the reading's about twice), below
``Settings.risk``. The calibration was fitted on training drills and simulated solves with
folds over clips and solves (``scripts/heal_solve.py --fit``). Stretches where other
explanations, together, keep more than that chance are listed as unsure
(``verification["unsure"]``, ``"certain"``: the share of moves outside them). Verified solves
become training data, so the threshold is set for verified-but-wrong to be essentially never,
not for coverage.
"""

from __future__ import annotations

import itertools
import math
import time as clock
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache

import numpy as np

from mlcube import fast
from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.data import cfop
from mlcube.data.algorithms import ALGORITHMS
from mlcube.data.cfop import (
    _PERM_OF,
    HELD_AT,
    HOME,
    MOVE_INDEX,
    MOVES,
    N_MOVES,
    NEXT_HOLD,
    NO_MOVE,
    PERMS,
    from_facelets,
    stage_of,
)
from mlcube.moves.hold import HOLD_INDEX, HOLDS, Hold, Sighting
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.sequence import FPS, JOIN
from mlcube.moves.tokens import BLANK, move_of, parts, token_of
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import SolverView
from mlcube.state.cube import _MOVE_AXES, FACES, SOLVED, apply_move, apply_sequence, is_solved

VERSION = "4.2"  # changes whenever healing's answers may change: solves are healed again
NONE = N_MOVES  # "no move" as the previous move (the start)
SPREAD = 0.03  # seconds added to each side of a heard move's frames (as ``reader`` does)
TRUST = 0.7  # confidence from which the healed moves are better than the heard ones
LOG6, LOG24 = math.log(6), math.log(24)
ANY = 3  # index of the "any" group of the move prior
BLANK_BEAM = 6  # times more states kept where nothing was seen
WIDE = 8  # most missed moves one gap may hold in an offered stage (``_align``): a dark one
GAP_WIDE = 4  # the same for other gaps
SEARCHED = 0.95  # share of ``heal``'s progress the search passes take; the rest: verifying


@dataclass
class Settings:
    """How the search weighs things. The reading model was set from drill clips the networks
    had not trained on and from the real solves' mistakes (``docs/design/healing-v2.md``); the
    rest on simulated solves and drills (``scripts/heal_solve.py``)."""

    prior: str = "cfop"  # "cfop", "algorithms" (which moves follow which, no stages), "none"
    # -- the reading model, fitted to the true moves of training drills (live traces)
    real_a: float = 0.30  # P(a slot that wrote a move is a move) = sigmoid(a + b * logit(peak))
    real_b: float = 0.94
    weak_a: float = -0.90  # the same for frames that were unsure but wrote nothing
    weak_b: float = 0.70
    weak: float = 0.06  # frames with at least this much non-blank form a weak slot
    temperature: float = 1.1  # the reading's probabilities to this power (live traces)
    video_temperature: float = 1.65  # the same for traces read again from video (softened)
    double: float = 0.18  # a double was read for a single turn of that layer (U2 for U)
    direction: float = 0.02  # the layer turned the other way (R for R')
    single: float = 0.015  # a single was read for a double
    twin: float = 0.01  # the wide turn on the other side, the same motion seen (Rw' for L')
    layers: float = 0.04  # other layers about the axis, the same way (R for Rw, U for y)
    other: float = 0.025  # anything else
    floor: float = 0.001  # share of a slot's belief spread over every move
    burst: float = 0.03  # P(a move left no trace) in a short gap inside a run of moves
    pause: float = 0.04  # the same in a pause (mostly whole-cube rotations)
    pause_gap: float = 0.3  # seconds: longer gaps are pauses
    second: float = 0.5  # P(a second missed move | one was missed in the gap)
    # seconds: a gap this long without a trace is dark (hands over the cube, a tilt, a turn
    # facing the solver): one move missed there, more were. An offered stage may put up to
    # ``WIDE`` moves in it, each further one missed with ``dark_second``
    dark: float = 0.5
    dark_second: float = 0.75
    # In a stretch with a dark gap, offer two pairs one after the other: from the first
    # ``chain_first`` inserts that fit the stretch best, every insert of the next pair
    chain: bool = True
    chain_first: int = 20
    moves_missed: float = 0.1  # P(a missed move) per gap when there is no trace, only moves
    # D and B turns, and whole-cube turns in a run of moves, are missed this many times more
    # often than the drills showed: from above the camera hardly sees them (19 real solves of
    # 19-20 December, healed: D heard right 2 times in 29, B 0 in 7, y 0 in 37). 4 lost a real
    # solve that 1 and 2 heal
    hidden: float = 2.0
    lm_weight: float = 0.3  # how much the move prior counts against the reading (drills)
    # -- checkpoints
    quiet: float = 0.15  # most non-blank near a sighting that still counts as still
    quiet_window: float = 0.07  # seconds each side of a sighting that must be still
    # healed only from the sightings where the reader heard nothing and little changed, those
    # read through the pose too
    calm: bool = False
    cluster_gap: float = 0.35  # seconds: sightings further apart are separate checkpoints
    hold_floor: float = 0.05
    # chance that a checkpoint's colours show its state, by sightings (6+, 3-5, 1-2): on the
    # training drills 1-2% of still moments seen 6+ times showed another state, 10-20% of those
    # seen once or twice (mid-move, mostly)
    trust: float = 0.99
    some_trust: float = 0.95
    lone_trust: float = 0.85
    lone_weight: float = 0.4  # what a checkpoint of one sighting counts for
    garbage: float = 4.0  # nats: states a misread checkpoint might show instead (about 50)
    colour_weight: float = 1.0  # what the checkpoints' colours count for in all
    # When no solved cube is in reach: once more with the colours counting this much and
    # misread checkpoints this likely (an answer to show; never verified). Off: on three real
    # solves that failed it found nothing either
    fallback: tuple[float, float] | None = None
    firm: float = 0.99  # calibrated chance from which a sticker read alike ...
    agree: int = 3  # ... by this many sightings must show that colour (else: a contradiction)
    # -- the search
    window: int = 3000  # readings listed per stretch at first
    widest: int = 20000  # most readings listed per stretch
    reach: float = 30.0  # nats: readings this much below a stretch's best are not listed
    beam: int = 4000  # states kept per checkpoint
    margin: float = 40.0  # nats: states this much less likely than the best are dropped
    split: int = 8  # without checkpoints: a stretch ends after this many slots
    algorithms: bool = True  # offer OLL and PLL algorithms as whole candidates
    learned: tuple[str, ...] = ()  # the solver's own last-layer algorithms (``learn_algorithms``)
    # Offer every near-shortest cross and every pair insert built from short triggers
    # (``cfop.cross_solutions``, ``cfop.pair_solutions``): the reader misses most of a fast cross
    stages: bool = True
    cross: str = "U"  # the solver's cross colour, as scanned (white), when nothing tells
    # Take the cross colour from the cube: the centre opposite the one on top most of the
    # solve (people who start their cross elsewhere than white still hold it at the bottom)
    cross_auto: bool = True
    cross_auto_certain: float = 0.8  # sightings at least this sure of the hold count
    cross_auto_share: float = 0.6  # the top centre must be this share of them
    cross_extra: int = 3  # turns more than the fewest a cross may take (fewer when too many)
    stage_states: int = 3  # best states per checkpoint whose next stage is offered
    stage_keep: int = 400  # offered sequences kept per checkpoint, best by their reading
    stage_seconds: float = 4.0  # how far ahead an offered stage may reach
    cross_temper: float = 0.5  # the reading's log-probabilities this much, first move to pause
    cross_miss: float = 0.3  # P(a move was missed in a gap) there at least
    shown_weight: float = 5.0  # how much the colours a stage ends in count when ranking offers
    pause_still: float = 0.25  # seconds of stillness that make a checkpoint a real pause
    # The cross is judged at the first real pause that a cross from the start state shows
    # (within ``cross_fit`` nats of the colours read) and that comes late enough for the
    # fewest turns at ``cross_tps``: people also stop mid-cross, to look
    cross_fit: float = 4.0
    cross_tps: float = 12.0
    cross_seconds: float = 8.0  # after the first move: no pause later is taken for the cross
    cross_facelets: int = 8  # stickers that pause must show (fewer tell crosses apart badly)
    # seconds still that pause needs: less than other pauses (``pause_still``), as the solver
    # looks for the first pair at once; stops mid-cross show no cross and are not taken
    cross_still: float = 0.15
    cross_most: int = 1_000_000  # crosses listed to find that pause (``cross_solutions`` limit)
    cross_keep: float = 3.0  # nats: cross states this close to the best there are offered
    cross_garbage: float = 12.0  # ``garbage`` of that pause: it counts for more than others
    # nats: an offered cross reads at worst this much below the best reading up to that pause
    # (people turn the whole cube mid-cross, and turns facing them are hidden from the camera)
    cross_read: float = 3.0
    no_cross: float = 6.0  # nats against a state without its cross at that pause and after
    tilt: float = 1.0  # seconds: the top seen changing and coming back this fast is a tilt
    tilt_real: float = 0.02  # P(a whole-cube turn heard in a tilt was made)
    # seconds: the top's stickers seen turned and then exactly as before this fast is a look
    # (the cube turned about the vertical to see a back slot, and back)
    look: float = 2.5
    passes: int = 3  # searches with longer lists where they were too short
    seconds: float = 240.0  # time after which no more passes start
    # -- verification
    # The search's scores are over-confident: readings err together. Explanations are compared
    # by calibrated log-odds (``Rival.odds``), fitted on training drills and simulated solves
    # (``scripts/heal_solve.py --calibrate``), with folds over clips and solves.
    trace_scale: float = 0.546  # what a nat of the reading and the move prior is worth
    colour_scale: float = 1.107  # what a nat of the checkpoints' colours is worth
    risk: float = 1e-3  # most calibrated chance that the cube went otherwise, to verify
    mend: bool = True  # start from the scramble done otherwise when inspection shows it
    mend_gap: float = 4.0  # nats the start state must miss the colours seen by, and the mend win by
    misread_readings: int = 20  # readings every state may take past a checkpoint it misses
    rival_window: float = 40.0  # nats of the search's score within which rivals are looked at
    cover: float = 6.0  # nats below the answer's reading each stretch's list must reach


# ---- what was heard --------------------------------------------------------------------------


@dataclass
class Slot:
    """A place in the solve where a move may have been made."""

    start: float
    end: float
    logp: np.ndarray  # (N_MOVES,) log P(which move | it was one)
    real: float  # log P(a move was made here)
    fake: float  # log P(no move was made here)
    heard: int | None  # the move as read, if the reader wrote one down


@dataclass
class Gap:
    """Time between slots where a move may have been made without leaving a trace."""

    start: float
    end: float
    logp: np.ndarray  # (N_MOVES,) log P(which move | one was missed here)
    miss: float  # log P(a move was missed here)
    dark: bool = False  # part of a long time the reader wrote nothing (``Settings.dark``)


def _token_moves(view: SolverView) -> np.ndarray:
    """Token index -> index into ``MOVES`` (-1 for blank)."""
    out = np.full(len(MOVES) + 1, -1)
    for t in range(1, len(MOVES) + 1):
        out[t] = MOVE_INDEX[move_of(t, view)]
    return out


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-min(max(x, -700.0), 700.0)))


@cache
def _relations(view: SolverView) -> np.ndarray:
    """(N_MOVES, N_MOVES) how move j read relates to move k made: 0 the same, 1 a double read
    for a single, 2 a single for a double, 3 the other way, 4 the twin (the same relative motion
    from the other side: Rw' and L'), 5 other layers about the axis the same way, 6 anything."""
    out = np.full((N_MOVES, N_MOVES), 6, np.int8)
    tok = [parts(token_of(m, view)) for m in MOVES]
    for j, (aj, lj, qj) in enumerate(tok):
        for k, (ak, lk, qk) in enumerate(tok):
            if j == k:
                out[j, k] = 0
            elif aj != ak:
                continue
            elif lj == lk:
                out[j, k] = 1 if qj == 2 else (2 if qk == 2 else 3)
            elif qj == qk:
                out[j, k] = 5
            elif qj == -qk and len(lj) + len(lk) == 3 and not set(lj) & set(lk):
                out[j, k] = 4
    return out


def _confusion(view: SolverView, s: Settings) -> np.ndarray:
    """(N_MOVES, N_MOVES) P(move k was made | move j was read); rows sum to one."""
    rel = _relations(view)
    share = np.array([0.0, s.double, s.single, s.direction, s.twin, s.layers, s.other])
    out = np.zeros((N_MOVES, N_MOVES))
    for r in range(1, 7):
        mask = rel == r
        count = mask.sum(1, keepdims=True)
        out += np.where(mask, share[r] / np.maximum(count, 1), 0.0)
    out[np.arange(N_MOVES), np.arange(N_MOVES)] = 1 - out.sum(1)
    return out


_ROTATIONS = np.array([m.is_rotation for m in MOVES])
_TURNS_HOLD = np.array([bool((NEXT_HOLD[i] != np.arange(24)).any()) for i in range(N_MOVES)]
                       + [False])  # fmt: skip


@cache
def _missed(pause: bool, hidden: float = 1.0) -> np.ndarray:
    """log P(which move | one was missed): in a run of moves the reader misses quick U and R
    turns inside triggers; in a pause, whole-cube rotations and turns of the top. ``hidden``:
    how much more often than that the layers the camera hardly sees are missed (D and B, and
    whole-cube turns in a run of moves: ``Settings.hidden``)."""
    out = np.zeros(N_MOVES)
    for i, m in enumerate(MOVES):
        if m.is_rotation:
            w = {"y": 5.0, "x": 3.0}.get(m.base, 0.8) if pause else 0.3 * hidden
        elif m.is_wide or m.is_slice:
            w = 0.6
        else:
            w = {"U": 6, "R": 6, "L": 3, "F": 2.5, "D": 1.5, "B": 0.6}[m.base]
            w *= 0.5 if pause and m.base != "U" else 1.0
            w *= hidden if m.base in "DB" else 1.0
        out[i] = w * (0.6 if m.turns == 2 else 1.0)
    return np.log(out / out.sum())


def _gap(start: float, end: float, full: float, s: Settings) -> Gap:
    """A gap from ``start`` to ``end``, part of ``full`` seconds between two slots."""
    pause = full >= s.pause_gap
    share = min(1.0, max(end - start, 0.0) / full) if full > 1e-6 else 1.0
    rate = (s.pause if pause else s.burst) * max(share, 0.05)
    return Gap(start, max(start, end), _missed(pause, s.hidden), math.log(rate), full >= s.dark)


def slots_from_trace(trace: SolveTrace, view: SolverView, s: Settings) -> list[Slot]:
    """Runs of frames that wrote a move (as the reader does), and runs that were unsure but
    wrote nothing (where missed moves hide)."""
    power = s.video_temperature if trace.source == "video" else s.temperature
    p = np.maximum(np.asarray(trace.probs, np.float64), 1e-12) ** power
    p /= p.sum(1, keepdims=True)
    tm = _token_moves(view)
    conf = _confusion(view, s)
    best, n = p.argmax(1), len(p)
    nonblank = 1 - p[:, BLANK]
    out, i = [], 0
    while i < n:
        j = i
        strong = best[i] != BLANK
        if strong:
            while j + 1 < n and best[j + 1] == best[i]:
                j += 1
        elif nonblank[i] >= s.weak:
            while j + 1 < n and best[j + 1] == BLANK and nonblank[j + 1] >= s.weak:
                j += 1
        else:
            i += 1
            continue
        q = p[i : j + 1, 1:].max(0)
        peak = float(q.max()) if strong else float(nonblank[i : j + 1].max())
        logit = math.log(max(peak, 1e-6) / max(1 - peak, 1e-6))
        a, b = (s.real_a, s.real_b) if strong else (s.weak_a, s.weak_b)
        real = min(max(_sigmoid(a + b * logit), 1e-4), 1 - 1e-4)
        read = np.zeros(N_MOVES)
        read[tm[1:]] = np.maximum(q, 1e-9)
        made = read / read.sum() @ conf
        made = (1 - s.floor) * made + s.floor / N_MOVES
        heard = int(tm[best[i]]) if strong else None
        t0, t1 = float(trace.times[i]), float(trace.times[j])
        out.append(Slot(t0 - SPREAD, t1 + SPREAD, np.log(made), math.log(real),
                        math.log(1 - real), heard))  # fmt: skip
        i = j + 1
    return out


def slots_from_moves(moves: list[TimedMove], view: SolverView, s: Settings) -> list[Slot]:
    """No trace: each heard move is probably right, else one of the reader's usual mistakes."""
    conf = _confusion(view, s)
    out = []
    for m in moves:
        heard = MOVE_INDEX[m.move]
        made = 0.8 * conf[heard] + 0.2 / N_MOVES
        out.append(Slot(m.start, m.end, np.log(made / made.sum()), math.log(0.95),
                        math.log(0.05), heard))  # fmt: skip
    return out


# ---- checkpoints -----------------------------------------------------------------------------

_UP = np.array([h.up for h in HOLDS])
# Facelets (as held) whose colours are used: the top face and the side towards the camera (B as
# held, from above). Other sides' readings were wrong more often than right on drills, until the
# cube's pose was used (``moves.stickers``): from such traces every sticker counts.
READ = np.r_[0:9, 45:54]
_GROUP = np.where(np.arange(54) < 9, 0, 1)  # 0: top, 1: side
# How often a checkpoint's sticker shows the colour read, fitted on the training drills' still
# moments (known stickers, no move near; ``scripts/heal_solve.py --calibrate`` gives it within a
# few points): by trace source, top or side, how many sightings read that colour (1, 2, 3-5, 6+)
# and their combined probability (the normalised geometric mean; bins from 0, .5, .8, .9, .95,
# .98). Made monotone in both. A single sighting read at 99% is right 85-97% of the time; six
# that agree, 99.6-99.8%.
AGREE_BINS = (1, 2, 3, 6)
SURE_BINS = (0.0, 0.5, 0.8, 0.9, 0.95, 0.98)
STICKERS = {
    ("video", 0): ((0.25, 0.4, 0.4, 0.5782, 0.5836, 0.8537),
                   (0.4348, 0.5227, 0.5455, 0.5782, 0.5836, 0.875),
                   (0.4348, 0.5227, 0.625, 0.625, 0.8333, 0.9647),
                   (0.4348, 0.6, 0.7143, 0.8, 0.9667, 0.9962)),
    ("video", 1): ((0.4, 0.4, 0.5, 0.5, 0.5, 0.5),
                   (0.4667, 0.5, 0.5, 0.6, 0.6, 0.6),
                   (0.4667, 0.5333, 0.725, 0.8, 0.8421, 0.8421),
                   (0.4667, 0.5333, 0.725, 0.8947, 0.9605, 0.9605)),
    ("live", 0): ((0.2222, 0.5385, 0.5385, 0.6667, 0.88, 0.973),
                  (0.4286, 0.6109, 0.7273, 0.7273, 0.88, 0.9787),
                  (0.4286, 0.6109, 0.7429, 0.8182, 0.88, 0.9911),
                  (0.6, 0.6109, 0.7429, 0.8182, 0.9167, 0.9959)),
    ("live", 1): ((0.0405, 0.4468, 0.5333, 0.8045, 0.8198, 0.8198),
                  (0.172, 0.4468, 0.7273, 0.8045, 0.8198, 0.8198),
                  (0.172, 0.6667, 0.84, 0.84, 0.9167, 0.9167),
                  (0.172, 0.7778, 0.9, 0.9091, 0.92, 0.92)),
}  # fmt: skip


@dataclass
class Checkpoint:
    """A still moment whose colours were read: what the state there must show."""

    time: float
    start: float  # first and last sighting
    end: float
    facelets: np.ndarray  # (V,) facelets of the cube as held (Kociemba order) that were seen
    logl: np.ndarray  # (V, 7) log P(reading | colour) + log 6, per facelet and colour (+unknown)
    hold: np.ndarray  # (24,) log P(reading | hold) + log 24
    sightings: int
    clear: bool  # has firm stickers: counts for verification
    trust: float = 1.0  # chance that the colours are right
    weight: float = 1.0  # what they count for: a lone sighting may show the state a move off
    firm: np.ndarray | None = None  # (V,) stickers read alike so often that they must be so
    garbage: float = math.inf  # nats: how many states a misread checkpoint might show (``fit``)
    agree: np.ndarray | None = None  # (V,) sightings that read each sticker's likeliest colour
    combined: np.ndarray | None = None  # (V,) their combined chance of it (geometric mean)

    def fit(self, colours: np.ndarray, holds: np.ndarray) -> np.ndarray:
        """(..., V) colours at ``facelets`` and (...) holds -> log-likelihood ratio. With chance
        1 - ``trust`` the checkpoint shows another state than the cube's (mostly one a move away,
        caught mid-move): then what was read is as likely as from a state that shows it, divided
        by the states it could have been (``garbage`` nats). So no checkpoint moves a path by
        more than about ``garbage - log(1 - trust)``, however surely it was read."""
        if not len(self.facelets):
            return np.zeros(np.broadcast_shapes(colours.shape[:-1], np.shape(holds)))
        v = np.arange(len(self.facelets))
        total = self.weight * (self.logl[v, colours].sum(-1) + self.hold[holds])
        return np.logaddexp(math.log(self.trust) + total, math.log(1 - self.trust) + self.other)

    def fast(self, rust):
        """What ``fit`` works from, for the Rust part."""
        return rust.Seen(np.ascontiguousarray(self.logl, np.float64),
                         np.ascontiguousarray(self.hold, np.float64), float(self.weight),
                         math.log(self.trust), math.log(1 - self.trust) + self.other)  # fmt: skip

    @property
    def other(self) -> float:
        """log P(reading | the checkpoint shows another state) (``fit``)."""
        if math.isinf(self.garbage):
            return 0.0  # as if the colours read were anything at all
        top = self.weight * (self.logl.max(1).sum() + self.hold.max())
        return max(float(top) - self.garbage, 0.0)

    def best_fit(self) -> float:
        """The fit of a state showing exactly what was read."""
        if not len(self.facelets):
            return 0.0
        total = self.weight * (self.logl.max(1).sum() + self.hold.max())
        return float(np.logaddexp(math.log(self.trust) + total,
                                  math.log(1 - self.trust) + self.other))  # fmt: skip

    def contradictions(self, colours: np.ndarray, hold: int | None = None) -> int:
        """Firm stickers that show another colour (unknown colours never contradict)."""
        if not len(self.facelets) or self.firm is None:
            return 0
        read = self.logl[:, :6].argmax(1)
        return int((self.firm & (read != colours) & (colours != cfop.UNKNOWN)).sum())

    @property
    def sure(self) -> np.ndarray:
        """(V,) chance that each sticker shows the colour read most likely."""
        return np.exp(self.logl[:, :6].max(1) - LOG6)


def _robust(logp: np.ndarray, floor: float) -> np.ndarray:
    p = np.exp(logp - logp.max(-1, keepdims=True))
    p /= p.sum(-1, keepdims=True)
    return np.log((1 - floor) * p + floor / p.shape[-1]) + math.log(p.shape[-1])


def _quiet(trace: SolveTrace, s: Settings) -> np.ndarray:
    """(sightings,) whether nothing turned near each sighting: the reader saw no move, and the
    picture barely changed when the trace says how much it changed."""
    t = np.asarray(trace.times, float)
    nonblank = 1 - np.asarray(trace.probs, float)[:, BLANK]
    motion = None if trace.motion is None else np.asarray(trace.motion, float)
    level = np.inf
    if motion is not None and len(motion) == len(t) and np.isfinite(motion).any():
        level = 2.0 * float(np.nanpercentile(motion, 50))  # well under the solve's usual
    else:
        motion = None
    out = np.zeros(len(trace.sightings), bool)
    for i, x in enumerate(trace.sightings):
        lo, hi = np.searchsorted(t, [x.time - s.quiet_window, x.time + s.quiet_window])
        if hi <= lo:
            continue
        ok = bool(nonblank[lo:hi].max() < s.quiet)
        if motion is not None:
            ok = ok and bool(np.nanmax(motion[lo:hi]) <= level)
        out[i] = ok
    return out


def _reading(x: Sighting, use: np.ndarray = READ) -> tuple[np.ndarray, np.ndarray] | None:
    """(facelets seen, (V, 6) log-probabilities) of one sighting: the facelets of ``use``
    that were read (not left uniform as maybe on the move)."""
    if x.facelets is not None:
        lp = np.asarray(x.facelets, float)
        rows = use[np.isfinite(lp[use]).all(1)]
    elif x.up_logp is not None:
        lp, rows = np.asarray(x.up_logp, float), np.arange(9)
    else:
        return None
    rows = rows[np.ptp(lp[rows], axis=1) > 1e-6]
    return (rows, lp[rows]) if len(rows) else None


def sticker_odds(source: str, group: np.ndarray, agree: np.ndarray,
                 sure: np.ndarray) -> np.ndarray:  # fmt: skip
    """Calibrated chance that stickers show the colour read (``STICKERS``)."""
    src = source if source in ("video", "live") else "live"
    a = np.searchsorted(AGREE_BINS, agree, "right") - 1
    b = np.searchsorted(SURE_BINS, np.asarray(sure) + 1e-3, "right") - 1  # float16 traces
    table = np.array([STICKERS[(src, 0)], STICKERS[(src, 1)]])
    return np.maximum(table[group, np.maximum(a, 0), np.clip(b, 0, len(SURE_BINS) - 1)], 1 / 6)


def checkpoints(trace: SolveTrace, slots: list[Slot], s: Settings) -> list[Checkpoint]:
    """Still sightings grouped: consecutive ones with no slot between them that read the top
    face alike. Each sticker's reading is calibrated (``sticker_odds``): how many sightings
    agree, and how sure they were. A checkpoint with firm stickers is clear."""
    # The video's colours, whichever way the moves were read. Those stickers were still already
    # (``moves.stickers``): whatever the reader made of the moves around them, they stand.
    posed = trace.stickers == "pose"
    quiet = np.ones(len(trace.sightings), bool) if posed else _quiet(trace, s)
    use, source = (np.arange(54), "video") if posed else (READ, trace.source)
    marks = np.array([(sl.start, sl.end) for sl in slots]).reshape(-1, 2)
    groups: list[list] = []
    last = None
    for x, ok in zip(trace.sightings, quiet, strict=True):
        r = _reading(x, use) if ok else None
        if r is None:
            continue
        on_top = r[0] < 9
        top = np.argmax(r[1][on_top], 1) if on_top.sum() == 9 else None
        if last is not None:
            lt, ltop = last
            between = bool(((marks[:, 1] > lt) & (marks[:, 0] < x.time)).any())
            same = top is None or ltop is None or (top == ltop).mean() >= 0.85
            if x.time - lt <= s.cluster_gap and not between and same:
                groups[-1].append((x, *r))
                last = (x.time, top)
                continue
        groups.append([(x, *r)])
        last = (x.time, top)
    out = []
    for g in groups:
        rows = np.unique(np.concatenate([r for _, r, _ in g]))
        total, count = np.zeros((len(rows), 6)), np.zeros(len(rows))
        votes = np.zeros((len(rows), 6))
        for _, r, lp in g:
            at = np.searchsorted(rows, r)
            norm = lp - lp.max(1, keepdims=True)
            total[at] += norm - np.log(np.exp(norm).sum(1, keepdims=True))
            count[at] += 1
            votes[at, lp.argmax(1)] += 1
        mean = total / count[:, None]
        p = np.exp(mean - mean.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        best = p.argmax(1)
        agree = votes[np.arange(len(rows)), best]
        q = sticker_odds(source, _GROUP[rows], agree, p.max(1))
        logl = np.repeat(np.log((1 - q) / 5)[:, None], 7, 1)
        logl[np.arange(len(rows)), best] = np.log(q)
        logl += LOG6
        logl[:, cfop.UNKNOWN] = 0.0  # a colour nobody knows: no evidence either way
        firm = (q >= s.firm) & (agree >= s.agree)
        hold = np.mean([x.hold_logp for x, _, _ in g], 0)
        times = [x.time for x, _, _ in g]
        n = len(g)
        trust = s.trust if n >= 6 else (s.some_trust if n >= 3 else s.lone_trust)
        out.append(Checkpoint(float(np.mean(times)), times[0], times[-1], rows, logl,
                              _robust(hold, s.hold_floor), n, bool(firm.any()), trust,
                              s.colour_weight * (1.0 if n >= 2 else s.lone_weight), firm,
                              s.garbage, agree,
                              p.max(1)))  # fmt: skip
    return out


_UP_OF = np.array([FACES.index(h.up) for h in HOLDS])
_TIPS = {"x", "z"}  # whole-cube turns that change the top: what a tilt looks like
_LOOKS = {"x", "z", "y", "U", "Uw", "Dw"}  # what a look may be heard as
_QUARTER = np.array([6, 3, 0, 7, 4, 1, 8, 5, 2])  # the top's facelets turned


def tilts(trace: SolveTrace, slots: list[Slot], s: Settings) -> list[tuple[float, float]]:
    """(start, end) of moments the cube was tipped and set back, as people do to look at a back
    slot: the colour seen on top changes and comes back within ``s.tilt`` seconds, with two turns
    of layers heard in between at most (the tilt, misread); or the cube was turned about the
    vertical and back (a look):
    the top's stickers are seen turned, then exactly as before, within ``s.look`` seconds, with
    nothing but turns of the top or the whole cube heard. Nothing happened to the cube then:
    what was seen is another face or the top turned, and the turns heard there are the tilt or
    the look itself (``_prepare``)."""
    ups = []
    for x in trace.sightings:
        p = np.exp(np.asarray(x.hold_logp, float) - np.max(x.hold_logp))
        q = np.bincount(_UP_OF, p / p.sum(), minlength=6)
        if q.max() >= 0.8:
            ups.append((x.time, int(q.argmax())))
    runs: list[list] = []  # [colour, first time, last time, sightings]
    for t, c in ups:
        if runs and runs[-1][0] == c:
            runs[-1][2] = t
            runs[-1][3] += 1
        else:
            runs.append([c, t, t, 1])
    turns = [sl for sl in slots if sl.heard is not None and MOVES[sl.heard].base not in _TIPS]

    def still(a: float, b: float, most: int = 0) -> bool:
        heard = [sl for sl in turns if sl.end > a and sl.start < b]
        # slices and wide turns move the centres: the top changed for real
        moved = any(MOVES[sl.heard].is_slice or MOVES[sl.heard].is_wide for sl in heard)
        return not heard or (len(heard) <= most and not moved)

    out = []
    for i, (c, _, a, _) in enumerate(runs):  # the top changes, maybe more than once, and back
        j = next((j for j in range(i + 1, len(runs)) if runs[j][0] == c), None)
        if j is None or j == i + 1 or runs[j][1] - a > s.tilt:
            continue
        # turns of layers heard in it (two at most): the tilt itself, misread, when another top
        # was seen for a while (a moment's other top in a quick run of moves is a misread hold)
        mid = runs[i + 1 : j]
        held = sum(r[3] for r in mid) >= 3 and mid[-1][2] - mid[0][1] >= 0.25
        if still(a, runs[j][1], 2 if held else 0):
            out.append((a, runs[j][1]))
    times = np.array([t for t, _ in ups])
    for sl in slots:  # a whole-cube turn heard, and the same top seen before and after it
        if sl.heard is None or MOVES[sl.heard].base not in _TIPS or not len(times):
            continue
        k0 = int(np.searchsorted(times, sl.start)) - 1
        k1 = int(np.searchsorted(times, sl.end))
        if k0 < 0 or k1 >= len(times):
            continue
        a, b = times[k0], times[k1]
        if ups[k0][1] == ups[k1][1] and b - a <= 1.5 * s.tilt and still(a, b):
            out.append((float(a), float(b)))
    out += _looks(trace, slots, s)
    merged: list[tuple[float, float]] = []
    for a, b in sorted(out):
        if merged and a <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((float(a), float(b)))
    return merged


_OPPOSITE = {"U": "D", "D": "U", "R": "L", "L": "R", "F": "B", "B": "F"}


def cross_colour(trace: SolveTrace, slots: list[Slot], s: Settings) -> str:
    """The solver's cross colour, as scanned: the centre opposite the one seen on top through the
    middle of the solve (after the first sixth of its moves, before the last sixth), when one
    centre is on top in at least ``cross_auto_share`` of the sure sightings; else ``s.cross``."""
    if not s.cross_auto or not slots:
        return s.cross
    a, b = slots[0].start, slots[-1].end
    a, b = a + (b - a) / 6, b - (b - a) / 6
    ups = [g.hold.up for g in trace.sightings
           if a <= g.time <= b and g.certainty >= s.cross_auto_certain]  # fmt: skip
    if not ups:
        return s.cross
    up = max(set(ups), key=ups.count)
    return _OPPOSITE[up] if ups.count(up) >= s.cross_auto_share * len(ups) else s.cross


def _looks(trace: SolveTrace, slots: list[Slot], s: Settings) -> list[tuple[float, float]]:
    """(start, end) of looks (``tilts``): the top's nine stickers read surely, then turned a
    quarter or half or another face on top (at least once), then exactly as before within
    ``s.look`` seconds; within 1.5 ``s.tilt`` whatever was heard in between."""
    if s.look <= 0:
        return []
    turns = [sl for sl in slots if sl.heard is not None and MOVES[sl.heard].base not in _LOOKS]
    runs: list[list] = []  # [stickers, first time, last time]
    for x in trace.sightings:
        if x.up_logp is None:
            continue
        q = np.exp(np.asarray(x.up_logp, float))
        if not np.isfinite(q).all() or (q.max(1) < 0.8).any():
            continue
        c = tuple(int(k) for k in q.argmax(1))
        if runs and runs[-1][0] == c:
            runs[-1][2] = x.time
        else:
            runs.append([c, x.time, x.time])
    out = []
    for i, (c, _, a) in enumerate(runs):
        turned, k = [], np.array(c)
        for _ in range(3):
            k = k[_QUARTER]
            turned.append(tuple(int(v) for v in k))
        j = next((j for j in range(i + 1, len(runs)) if runs[j][0] == c), None)
        if j is None or j == i + 1 or runs[j][1] - a > s.look:
            continue
        b = runs[j][1]
        # in between: the top turned, or another face on top (a tilt)
        if not any(r[0] in turned or r[0][4] != c[4] for r in runs[i + 1 : j]):
            continue
        # turns of layers heard: the tilt or the look itself, misread, when it was quick (a
        # layer really turned would have left the top otherwise)
        if any(sl.end > a and sl.start < b for sl in turns) and b - a > 1.5 * s.tilt:
            continue
        out.append((float(a), float(b)))
    return out


def _untilted(trace: SolveTrace, slots: list[Slot], s: Settings):
    """The trace without the sightings of tilts, and the slots with the turns heard in them as
    most likely nothing (``tilts``)."""
    spans = tilts(trace, slots, s) if s.tilt > 0 else []
    if not spans:
        return trace, slots

    def inside(a: float, b: float) -> bool:
        return any(b > lo and a < hi for lo, hi in spans)

    sightings = [x for x in trace.sightings if not inside(x.time, x.time)]
    real, fake = math.log(s.tilt_real), math.log1p(-s.tilt_real)
    slots = [replace(sl, real=real, fake=fake)
             if sl.heard is not None and inside(sl.start, sl.end)
             else sl for sl in slots]  # fmt: skip
    return replace(trace, sightings=sightings), slots


def _edits(text: str, deep: bool = False):
    """(how, scramble) with one move done otherwise: left out, turned another amount, another
    move instead, or one more; with ``deep``, two moves left out or turned another amount."""
    moves = parse_sequence(text)
    faces = [m for m in MOVES if m.base in "URFDLB"]
    out = []
    for i, m in enumerate(moves):
        out.append((f"without {m} (move {i + 1})", moves[:i] + moves[i + 1 :]))
        for o in faces:
            if o != m:
                out.append((f"{o} for {m} (move {i + 1})", moves[:i] + [o] + moves[i + 1 :]))
    for i in range(len(moves) + 1):
        for o in faces:
            out.append((f"{o} more (before move {i + 1})", moves[:i] + [o] + moves[i:]))
    if deep:
        for i in range(len(moves)):
            for j in range(i + 1, len(moves)):
                for a in (None, *[Move(moves[i].base, t) for t in (1, 2, 3)]):
                    for b in (None, *[Move(moves[j].base, t) for t in (1, 2, 3)]):
                        if a == moves[i] or b == moves[j]:
                            continue
                        seq = list(moves)
                        seq[i], seq[j] = a, b
                        how = f"moves {i + 1} and {j + 1} done otherwise"
                        out.append((how, [x for x in seq if x is not None]))
    return [(how, " ".join(str(x) for x in seq)) for how, seq in out]


def mended_start(record: SolveRecord, points: list[Checkpoint], first: float,
                 s: Settings) -> tuple[str, str] | None:  # fmt: skip
    """(start state, what was done otherwise) when the colours seen before the first move
    contradict the scrambled state: the scramble with one or two moves done otherwise that
    shows them (the timer's start check says when the top did not match; started anyway). None
    when the start state fits, or nothing fits clearly better."""
    if not record.scramble or record.start_state is None:
        return None
    before = [p for p in points if p.end < first and len(p.facelets) and p.sightings >= 6]
    if not before:
        return None
    p = max(before, key=lambda x: x.sightings)
    holds = np.arange(24)

    def fit(states: list[str]) -> np.ndarray:
        cols = cfop.colours(np.stack([from_facelets(x) for x in states]))
        best = np.full(len(states), -np.inf)
        for h in holds:
            best = np.maximum(best, p.fit(cols[:, HELD_AT[h][p.facelets]], np.full(len(states), h)))
        return best

    now = float(fit([record.start_state])[0])
    if p.best_fit() - now < s.mend_gap:
        return None
    for deep in (False, True):
        cands = _edits(record.scramble, deep)
        states = [apply_sequence(SOLVED, text) for _, text in cands]
        got = fit(states)
        k = int(np.argmax(got))
        if got[k] >= p.best_fit() - 1.0 and got[k] - now >= s.mend_gap:
            return states[k], cands[k][0]
    return None


_TOP = (MOVE_INDEX[Move("U", 1)], MOVE_INDEX[Move("U", 2)], MOVE_INDEX[Move("U", 3)])


def _top_turned(states: np.ndarray, holds: np.ndarray) -> list[np.ndarray]:
    """``states`` after each turn of the top as held (``_TOP``)."""
    at = states.astype(np.int64)
    return [np.take_along_axis(PERMS[_PERM_OF[u, holds]], at, 1).astype(np.uint8) for u in _TOP]


def _rows(states: np.ndarray) -> np.ndarray:
    """(N, 20) cubes -> (N,) one value each, to compare and look up whole."""
    x = np.ascontiguousarray(states, np.uint8)
    return x.view(np.dtype((np.void, x.shape[1]))).ravel()


def _blank_point(t: float) -> Checkpoint:
    """A stretch end with nothing seen: it only keeps lists short."""
    return Checkpoint(
        t,
        t,
        t,
        np.zeros(0, np.int64),
        np.zeros((0, 7)),
        np.zeros(24),
        0,
        False,
        firm=np.zeros(0, bool),
    )


# ---- how people turn -------------------------------------------------------------------------


def _same_axis(a: Move, b: Move) -> bool:
    na, nb = np.array(_MOVE_AXES[a.base][0]), np.array(_MOVE_AXES[b.base][0])
    return abs(int(na @ nb)) == 1


_GROUPS = ("cross", "pairs", "last layer", "any")


def _corpus(learned: tuple[str, ...] = ()) -> dict[str, list[str]]:
    f2l = [*cfop.F2L, *(cfop.mirrored(a) for a in cfop.F2L)]
    f2l += [f"y {a}" for a in cfop.F2L[::3]] + [f"y' {cfop.mirrored(a)}" for a in cfop.F2L[1::3]]
    last = [a for algs in (*cfop.OLL.values(), *cfop.PLL.values()) for a in algs]
    last += [a for a in learned for _ in range(3)]  # the solver's own: they count more
    aufs = (("U", ""), ("", "U'"), ("U2", ""), ("", ""))  # turns of the top before and after
    last = [f"{aufs[i % 4][0]} {a} {aufs[i % 4][1]}".strip() for i, a in enumerate(last)]
    return {
        "pairs": f2l,
        "last layer": last,
        "any": f2l + last + list(ALGORITHMS.values()),
    }


@cache
def _language_models(prior: str, learned: tuple[str, ...] = ()) -> np.ndarray:
    """(4 groups, NONE + 1 previous moves, N_MOVES) log P(move | previous move). ``learned``:
    the solver's own last-layer algorithms (``learn_algorithms``)."""
    unigram = np.full(N_MOVES, 1.0)
    for i, m in enumerate(MOVES):
        unigram[i] = {"U": 6, "R": 6, "L": 3, "F": 2.5, "D": 2, "B": 0.8}.get(m.base, 0.0) or (
            0.4 if m.is_rotation and m.base == "y" else 0.2
        )
        if m.turns == 2:
            unigram[i] *= 0.6
    out = np.zeros((len(_GROUPS), NONE + 1, N_MOVES))
    if prior == "none":
        return out - math.log(N_MOVES)
    corpus = _corpus(learned)
    for g, name in enumerate(_GROUPS):
        counts = np.full((NONE + 1, N_MOVES), 0.0)
        if name == "cross":
            uni = np.array([3.0 if not (m.is_wide or m.is_slice or m.is_rotation) else 0.1
                            for m in MOVES])  # fmt: skip
        else:
            uni = np.zeros(N_MOVES)
            for alg in corpus[name]:
                prev = NONE
                for m in parse_sequence(alg):
                    k = MOVE_INDEX[m]
                    counts[prev, k] += 1
                    uni[k] += 1
                    prev = k
            uni = uni / uni.sum() * 0.9 + 0.1 * unigram / unigram.sum()
        uni = uni / uni.sum()
        rows = counts.sum(1, keepdims=True)
        lm = (counts + 3 * uni) / (rows + 3)  # bigram, backed off to the move counts
        if name == "cross":
            lm = np.tile(uni, (NONE + 1, 1))
        for a in range(N_MOVES):  # a layer turned and then turned again: no one does that,
            for b in range(N_MOVES):  # but a double is often two flicks (``sequence.JOIN``)
                if MOVES[a].base == MOVES[b].base:
                    lm[a, b] *= 0.25 if a == b and MOVES[a].turns != 2 else 0.004
        out[g] = np.log(lm / lm.sum(1, keepdims=True))
    if prior == "algorithms":
        out[:] = out[ANY]
    return out


@cache
def _again() -> np.ndarray:
    """(NONE + 1, N_MOVES) log factor for turning the layer just turned: nobody turns a layer
    and turns it straight back, and a quarter turn twice is usually one double. Unlike the rest
    of the prior this one counts against the move being there at all: the reader invents a layer
    turned back and forth."""
    out = np.zeros((NONE + 1, N_MOVES))
    for a in range(N_MOVES):
        for b in range(N_MOVES):
            if MOVES[a].base == MOVES[b].base:
                out[a, b] = math.log(0.25 if a == b and MOVES[a].turns != 2 else 0.004)
    return out


def _group_of(stage: np.ndarray, prior: str) -> np.ndarray:
    if prior != "cfop":
        return np.full(len(stage), ANY)
    return np.where(stage == 0, 0, np.where(stage <= cfop.PAIRS[-1], 1, 2))


@cache
def _last_layer(learned: tuple[str, ...] = ()) -> tuple[tuple[tuple[int, ...], ...], np.ndarray,
                                                        np.ndarray]:  # fmt: skip
    """Every OLL and PLL algorithm in each version, and the solver's own (``learned``), with the
    turns of the top people add before it (and after it): index sequences into ``MOVES``, and for
    each hold the facelet permutations and holds after them."""
    out: set[tuple[int, ...]] = set()
    aufs = ("", "U", "U'", "U2")
    own = {"learned": tuple(learned)}
    for table, after in ((cfop.OLL, ("",)), (cfop.PLL, aufs), (own, aufs)):
        for algs in table.values():
            for alg in algs:
                for a in aufs:
                    for b in after:
                        text = cfop._tidy(f"{a} {alg} {b}")  # noqa: SLF001
                        out.add(tuple(MOVE_INDEX[m] for m in parse_sequence(text)))
    algs = tuple(sorted(out))
    padded = _padded(algs)
    perms = np.zeros((24, len(algs), 54), np.uint8)
    holds = np.zeros((24, len(algs)), np.int64)
    for h in range(24):
        perms[h], holds[h] = _compose(padded, h)
    return algs, perms, holds


def _padded(seqs) -> np.ndarray:
    out = np.full((len(seqs), max([len(x) for x in seqs], default=1) or 1), NO_MOVE, np.int64)
    for i, x in enumerate(seqs):
        out[i, : len(x)] = x
    return out


# ---- listing the readings of a stretch -------------------------------------------------------


@dataclass
class Candidates:
    """Readings of one stretch between checkpoints, best first."""

    moves: np.ndarray  # (K, L) indices into MOVES, padded with NO_MOVE
    read: np.ndarray  # (K,) log-probability of the reading (slots and gaps)
    rank: np.ndarray  # (K,) the same with the move prior ('any' group): the listing order
    acts: np.ndarray  # (K, positions, 2) what each position did: move indices, -1 none
    lm: np.ndarray  # (K, groups) the move prior of the moves after the first (``_prior_of``)
    first: np.ndarray  # (K,) first move (NO_MOVE: none)
    last: np.ndarray  # (K,) last move (NO_MOVE: none)
    cutoff: float  # rank below which readings may be missing (-inf: none are)
    at: np.ndarray  # (K,) position of the first move (0 when none)
    z: np.ndarray  # (positions, groups, NONE + 1) the prior's normaliser (``_normaliser``)

    def __len__(self) -> int:
        return len(self.read)


_H1 = np.uint64(0x9E3779B97F4A7C15)
_H2 = np.uint64(0xBF58476D1CE4E5B9)
_BASE = np.array([hash(m.base) for m in MOVES])


def _options(pos: Slot | Gap, s: Settings) -> tuple[np.ndarray, np.ndarray]:
    """((n, 2) moves, -1 for none; (n,) log score) of what a position can do."""
    if isinstance(pos, Slot):
        order = np.argsort(-pos.logp)[:20]
        moves = np.full((len(order) + 1, 2), -1)
        moves[1:, 0] = order
        return moves, np.r_[pos.fake, pos.real + pos.logp[order]]
    one = pos.miss + pos.logp
    order = np.argsort(-one)[:24]
    a, b = (x.ravel() for x in np.meshgrid(order[:8], order[:8], indexing="ij"))
    keep = _BASE[a] != _BASE[b]
    a, b = a[keep], b[keep]
    moves = np.full((1 + len(order) + len(a), 2), -1)
    moves[1 : 1 + len(order), 0] = order
    moves[1 + len(order) :, 0], moves[1 + len(order) :, 1] = a, b
    stay = math.log1p(-math.exp(pos.miss))
    second = s.dark_second if pos.dark else s.second
    score = np.r_[stay, one[order] + math.log1p(-second),
                  one[a] + math.log(second) + pos.logp[b]]  # fmt: skip
    return moves, score


def _normaliser(positions: list, lms: np.ndarray, w: float) -> np.ndarray:
    """(positions, groups, NONE + 1): log of what the move prior and the reading of a place
    give together over every move, after each previous move. The prior only chooses among the
    moves a place may hold, P(k) ~ P(k read) * P(k | before) ** w: it does not make it less
    likely that a move was made there at all."""
    out = np.zeros((len(positions), lms.shape[0], NONE + 1))
    for p, pos in enumerate(positions):
        x = pos.logp[None, None] + w * lms
        top = x.max(2, keepdims=True)
        out[p] = (top + np.log(np.exp(x - top).sum(2, keepdims=True)))[..., 0]
    return out


def _prior_of(acts: np.ndarray, z: np.ndarray, lms: np.ndarray, w: float):
    """For readings (K, positions, 2): the normalised move prior of every move after the first,
    per group; the first move and its position (whose prior needs the move before)."""
    k, g = len(acts), lms.shape[0]
    out = np.zeros((k, g))
    prev = np.full(k, NONE)
    first = np.full(k, NO_MOVE)
    at = np.zeros(k, np.int64)
    rows = np.arange(k)
    for p in range(acts.shape[1]):
        for c in range(acts.shape[2]):
            m = acts[:, p, c].astype(np.int64)
            has = m >= 0
            later = has & (prev < NONE)
            if later.any():
                r = rows[later]
                out[r] += (w * lms[:, prev[r], m[r]] - z[p][:, prev[r]]).T
                out[r] += w * _again()[prev[r], m[r]][:, None]
            new = has & (prev == NONE)
            first[new], at[new] = m[new], p
            prev = np.where(has, m, prev)
    return out, first, at


def _enumerate(positions: list, s: Settings, k: int, lms: np.ndarray) -> Candidates:
    """The ``k`` best readings of a stretch (within ``s.reach`` of the best), each position
    kept, changed, dropped or given missed moves. Ranked with the move prior at its most
    generous (the best of its groups, after any move), which is left out of ``read``: no
    reading scores better in the search than its rank. Equal move sequences are one reading:
    their probabilities add up."""
    w = s.lm_weight
    lm = lms[ANY]
    z = _normaliser(positions, lms, w)
    n_pos = len(positions)
    read, rank = np.zeros(1), np.zeros(1)
    last = np.array([NONE])
    key = np.zeros(1, np.uint64)
    acts = np.full((1, n_pos, 2), -1, np.int16)
    cut = -np.inf
    for p, pos in enumerate(positions):
        om, osc = _options(pos, s)
        m0, m1 = om[:, 0], om[:, 1]
        zp, again = z[p, ANY], _again()
        a0, a1 = np.maximum(m0, 0), np.maximum(m1, 0)
        inner = np.where(m1 >= 0, w * (lm[a0, a1] + again[a0, a1]) - zp[a0], 0.0)
        add = osc[None] + inner[None]
        add = add + np.where(m0[None] >= 0, w * (lm[last[:, None], a0[None]]
                                                 + again[last[:, None], a0[None]])
                             - zp[last][:, None], 0.0)  # fmt: skip
        r = (rank[:, None] + add).ravel()
        ok = np.flatnonzero(r >= r.max() - s.reach)
        if len(ok) > 4 * k:
            ok = ok[np.argpartition(-r[ok], 4 * k)[: 4 * k]]
        parent, opt = ok // len(om), ok % len(om)
        newkey = key[parent].copy()
        with np.errstate(over="ignore"):
            for mv in (m0[opt], m1[opt]):
                hit = mv >= 0
                newkey[hit] = ((newkey[hit] * _H1) ^ (mv[hit].astype(np.uint64) + 1)) * _H2
        nr, nread = r[ok], read[parent] + osc[opt]
        order = np.lexsort((-nr, newkey))
        ks = newkey[order]
        heads = np.flatnonzero(np.r_[True, ks[1:] != ks[:-1]])
        top_r, top_read = nr[order][heads], nread[order][heads]
        sizes = np.diff(np.r_[heads, len(ks)])
        if (sizes > 1).any():
            top_r = top_r + np.log(np.add.reduceat(np.exp(nr[order] - np.repeat(top_r, sizes)),
                                                   heads))  # fmt: skip
            top_read = top_read + np.log(
                np.add.reduceat(np.exp(nread[order] - np.repeat(top_read, sizes)), heads)
            )
        rows = order[heads]
        sel = np.argsort(-top_r)
        if len(sel) > k:
            cut = max(cut, float(top_r[sel[k]]))
            sel = sel[:k]
        rows = rows[sel]
        rank, read, key = top_r[sel], top_read[sel], newkey[rows]
        acts = acts[parent[rows]]
        acts[:, p] = om[opt[rows]]
        lastmv = np.where(m1[opt[rows]] >= 0, m1[opt[rows]], m0[opt[rows]])
        last = np.where(lastmv >= 0, lastmv, last[parent[rows]])
    flat = acts.reshape(len(acts), -1).astype(np.int64)
    length = (flat >= 0).sum(1)
    width = max(int(length.max()), 1)
    order = np.argsort(flat < 0, axis=1, kind="stable")
    got = np.take_along_axis(flat, order, 1)[:, :width]
    moves = np.where(got >= 0, got, NO_MOVE)
    last = moves[np.arange(len(moves)), np.maximum(length - 1, 0)]
    prior, first, at = _prior_of(acts, z, lms, w)
    order = np.argsort(-rank)
    return Candidates(moves[order], read[order], rank[order], acts[order], prior[order],
                      first[order], last[order], cut, at[order], z)  # fmt: skip


def _missing(k: int, s: Settings, dark: bool = False) -> float:
    """log P(exactly ``k`` >= 1 moves left no trace in a gap | some did), as listed: one, or
    each further one with ``s.second`` (``s.dark_second`` in a dark gap)."""
    second = s.dark_second if dark else s.second
    return math.log1p(-second) if k == 1 else (k - 1) * math.log(second)


def _align_many(mv: np.ndarray, positions: list, s: Settings) -> tuple[np.ndarray, np.ndarray]:
    """How (B, L) move sequences of one length fit a stretch's positions, all at once: (B, P+1,
    L+1) the best reading score with i moves made after p positions, and how many moves the
    p-th position took on that best way (``_backtrack``). A gap may hold up to ``GAP_WIDE``
    missed moves here, a dark one ``WIDE`` (the listing tries two): offered stages are often done
    faster than the reader follows."""
    b, n = mv.shape
    p_n = len(positions)
    best = np.full((b, p_n + 1, n + 1), -np.inf)
    how = np.zeros((b, p_n + 1, n + 1), np.int8)
    best[:, 0, 0] = 0.0
    for p, pos in enumerate(positions):
        cur, nxt = best[:, p], best[:, p + 1]
        if isinstance(pos, Slot):
            nxt[:] = cur + pos.fake
            if n:
                one = cur[:, :-1] + pos.real + pos.logp[mv]
                better = one > nxt[:, 1:]
                nxt[:, 1:][better] = one[better]
                how[:, p + 1, 1:][better] = 1
        else:
            nxt[:] = cur + math.log1p(-math.exp(pos.miss))
            logp = pos.logp[mv]
            run = logp
            for k in range(1, min(WIDE if pos.dark else GAP_WIDE, n) + 1):
                if k > 1:
                    run = run[:, :-1] + logp[:, k - 1 :]  # [i]: moves i..i+k-1
                got = cur[:, : n + 1 - k] + pos.miss + _missing(k, s, pos.dark) + run
                better = got > nxt[:, k:]
                nxt[:, k:][better] = got[better]
                how[:, p + 1, k:][better] = k
    return best, how


def _backtrack(how: np.ndarray, mv: np.ndarray, until: int) -> np.ndarray:
    """(until, WIDE) acts as ``Candidates.acts`` of one sequence's best way (``_align_many``)
    to fit all its moves into the first ``until`` positions."""
    acts = np.full((until, WIDE), -1, np.int16)
    i = len(mv)
    for p in range(until, 0, -1):
        k = int(how[p, i])
        if k:
            acts[p - 1, :k] = mv[i - k : i]
        i -= k
    return acts


def _align(moves, positions: list, s: Settings) -> tuple[float, np.ndarray]:
    """The best way a given move sequence fits a stretch's positions: (reading score, (P, WIDE)
    acts as ``Candidates.acts``). -inf when it cannot (more moves than places for them)."""
    mv = np.asarray(moves, np.int64).reshape(1, -1)
    best, how = _align_many(mv, positions, s)
    score = float(best[0, -1, -1])
    if not np.isfinite(score):
        return -np.inf, np.full((len(positions), WIDE), -1, np.int16)
    return score, _backtrack(how[0], mv[0], len(positions))


def _fast_positions(rust, positions: list, s: Settings):
    """A stretch's positions, for the Rust part."""
    rows = [
        (True, np.ascontiguousarray(p.logp, np.float64), float(p.real), float(p.fake), False)
        if isinstance(p, Slot)
        else (False, np.ascontiguousarray(p.logp, np.float64), float(p.miss),
              math.log1p(-math.exp(p.miss)), bool(p.dark))
        for p in positions
    ]  # fmt: skip
    missing = [[0.0, *(_missing(k, s, dark) for k in range(1, WIDE + 1))] for dark in (False, True)]
    return rust.Positions(rows, WIDE, GAP_WIDE, missing)


# ---- composing readings into cube states -----------------------------------------------------


def _compose(moves: np.ndarray, hold: int) -> tuple[np.ndarray, np.ndarray]:
    """(K, L) move sequences from one hold -> (K, 54) facelet permutations, (K,) new holds."""
    if (rust := fast.heal()) is not None:
        return rust.compose(np.ascontiguousarray(moves, np.int64), int(hold))
    k = len(moves)
    perm = np.tile(np.arange(54, dtype=np.int64), (k, 1))
    holds = np.full(k, hold, np.int64)
    for i in range(moves.shape[1]):
        m = moves[:, i]
        step = PERMS[_PERM_OF[m, holds]].astype(np.int64)
        perm = np.take_along_axis(step, perm, 1)
        holds = NEXT_HOLD[m, holds]
    return perm.astype(np.uint8), holds


def _inverse(perm: np.ndarray) -> np.ndarray:
    out = np.empty_like(perm)
    np.put_along_axis(out, perm.astype(np.int64), np.arange(54, dtype=perm.dtype)[None], 1)
    return out


# ---- the search ------------------------------------------------------------------------------

_RNG = np.random.default_rng(12345)
_Z = _RNG.integers(0, 2**63, (20, 54), dtype=np.int64)
_ZH = _RNG.integers(0, 2**63, 24, dtype=np.int64)
_COLS = np.arange(20)


def _cube_key(states: np.ndarray, holds: np.ndarray) -> np.ndarray:
    return np.bitwise_xor.reduce(_Z[_COLS, states], axis=1) ^ _ZH[holds]


@dataclass
class _Layer:
    """States at one checkpoint, and the edges into them from the states at the one before."""

    states: np.ndarray  # (k, 20)
    holds: np.ndarray
    ctx: np.ndarray  # the last move made (NONE: none yet)
    stage: np.ndarray
    alpha: np.ndarray  # score of the best path here
    back: np.ndarray  # its last edge
    parent: np.ndarray  # (e,) edges: state at the checkpoint before
    child: np.ndarray
    cand: np.ndarray  # reading of the stretch (index into ``_Window.used``)
    weight: np.ndarray
    cut: float = -np.inf  # score below which states were dropped for room (not for margin)
    fit: float = 0.0  # the best state's checkpoint fit
    best_fit: float = 0.0  # the fit of a state showing exactly what was read
    ahead: np.ndarray | None = None  # (k,) how well the rest of the solve fits from each state
    unknown: np.ndarray | None = None  # (20, 3) stickers whose colours nobody knows
    _cols: np.ndarray | None = None

    @property
    def cols(self) -> np.ndarray:
        """(k, 54) colour at each of the scan's facelets, per state (``cfop.UNKNOWN``: nobody
        knows it)."""
        if self._cols is None:
            self._cols = cfop.colours(self.states, self.unknown)
        return self._cols


@dataclass
class _Window:
    positions: list
    end: Checkpoint | None  # None: the end of the solve
    width: int = 0
    cands: Candidates | None = None  # the listing
    extra: dict = field(default_factory=dict)  # move tuple -> (read, acts): algorithm parts
    used: Candidates | None = None  # the listing and the extra readings, as searched

    @property
    def slots(self) -> int:
        return sum(isinstance(p, Slot) for p in self.positions)


def _windows(slots: list[Slot], points: list[Checkpoint], times: tuple[float, float],
             s: Settings) -> list[_Window]:  # fmt: skip
    """The solve cut at its checkpoints: per stretch a gap, a slot, a gap, ..., a gap. A long
    stretch is cut once more in its middle, where nothing was seen: each half is listed on its
    own, and the halves meet at the checkpoint (``_Search._pairs``)."""
    out, positions = [], []
    prev_end = cursor = times[0]
    k = 0
    for sl in [*slots, None]:
        nxt = sl.start if sl is not None else max(times[1], cursor)
        full = max(nxt - prev_end, 0.0)
        while k < len(points) and (sl is None or points[k].time <= nxt):
            t = max(points[k].time, cursor)
            positions.append(_gap(cursor, t, full, s))
            out.append(_Window(positions, points[k]))
            positions, cursor, k = [], t, k + 1
        if sl is None:
            positions.append(_gap(cursor, max(nxt, cursor), full or 1.0, s))
            break
        if not points and sum(isinstance(p, Slot) for p in positions) >= s.split:
            t = (cursor + nxt) / 2  # nothing seen at all: cut every few slots anyway
            positions.append(_gap(cursor, t, full, s))
            out.append(_Window(positions, _blank_point(t)))
            positions, cursor = [], t
        positions.append(_gap(cursor, nxt, full, s))
        positions.append(sl)
        prev_end = cursor = max(sl.end, cursor)
    out.append(_Window(positions, None))
    for gap in (out[0].positions[0], out[-1].positions[-1]):  # the start hold and "solved in
        gap.logp = np.where(_ROTATIONS, gap.logp + math.log(0.01), gap.logp)  # any hold" say it
        gap.logp -= np.log(np.exp(gap.logp).sum())
    return [half for w in out for half in _halves(w, s)]


def _halves(w: _Window, s: Settings) -> list[_Window]:
    """A stretch of more than ``s.split`` slots as two, cut in the gap nearest its middle."""
    at = [i for i, p in enumerate(w.positions) if isinstance(p, Slot)]
    if len(at) <= s.split:
        return [w]
    cut = at[len(at) // 2] - 1  # the gap before the middle slot
    gap = w.positions[cut]
    mid = (gap.start + gap.end) / 2
    rate = math.exp(gap.miss) / 2
    first = Gap(gap.start, mid, gap.logp, math.log(rate), gap.dark)
    second = Gap(mid, gap.end, gap.logp, math.log(rate), gap.dark)
    return [_Window([*w.positions[:cut], first], _blank_point(mid)),
            _Window([second, *w.positions[cut + 1 :]], w.end)]  # fmt: skip


def _best_of(parts: list[tuple], k: int, floor: float, by: int = 2) -> tuple:
    """Parts of a listing (tuples of arrays alike, field ``by`` the score) as one, with only
    the ``k`` best scores at or above ``floor``: the top k of a union is the top k of the
    parts' top k, so pruning as it goes keeps what pruning at the end would."""
    joined = tuple(np.concatenate(x) for x in zip(*parts, strict=True))
    sc = joined[by]
    ok = np.flatnonzero(sc >= floor)
    if len(ok) > k:
        ok = ok[np.argpartition(-sc[ok], k)[:k]]
    return tuple(x[ok] for x in joined)


def _top_either(a: np.ndarray, b: np.ndarray, k: int) -> np.ndarray:
    """Where the ``k`` best of ``a`` and the ``k`` best of ``b`` are, in order."""
    rust = fast.heal()
    got = rust.top_either(a, b, k) if rust is not None else None
    if got is None:  # without the Rust part, or equal scores at the cut
        got = np.unique(np.r_[np.argpartition(-a, k)[:k], np.argpartition(-b, k)[:k]])
    return got


def _sorted_keys(states: np.ndarray, holds: np.ndarray, score: np.ndarray):
    key = _cube_key(states, holds)
    order = np.argsort(key)
    return key[order], score[order]


def _part_score(positions: list, acts: np.ndarray, s: Settings) -> float:
    """Reading score of given acts (as ``Candidates.acts``) over positions."""
    total = 0.0
    for pos, act in zip(positions, acts, strict=True):
        got = [int(a) for a in act if a >= 0]
        if isinstance(pos, Slot):
            total += pos.real + pos.logp[got[0]] if got else pos.fake
        elif not got:
            total += math.log1p(-math.exp(pos.miss))
        else:
            total += pos.miss + sum(pos.logp[m] for m in got) + _missing(len(got), s, pos.dark)
    return total


def _with_extra(c: Candidates, extra: dict, lms: np.ndarray, s: Settings) -> Candidates:
    """The listing with readings added from outside it (parts of algorithms)."""
    if not extra:
        return c
    have = {tuple(int(m) for m in row if m != NO_MOVE) for row in c.moves}
    new = [(k, v) for k, v in extra.items() if k not in have and k]
    if not new:
        return c
    seqs = [k for k, _ in new]
    moves = _padded(seqs)
    width = max(c.moves.shape[1], moves.shape[1])
    pad = lambda a: np.pad(a, ((0, 0), (0, width - a.shape[1])), constant_values=NO_MOVE)  # noqa: E731
    read = np.array([v[0] for _, v in new])
    acts = np.stack([v[1] for _, v in new]).astype(np.int16)
    prior, first, at = _prior_of(acts, c.z, lms, s.lm_weight)
    rank = read + prior[:, ANY]
    wide = max(acts.shape[2], c.acts.shape[2])  # offered parts may hold more moves per gap
    spread = lambda a: np.pad(a, ((0, 0), (0, 0), (0, wide - a.shape[2])), constant_values=-1)  # noqa: E731
    acts = np.r_[spread(c.acts), spread(acts)]
    return Candidates(np.r_[pad(c.moves), pad(moves)], np.r_[c.read, read], np.r_[c.rank, rank],
                      acts, np.r_[c.lm, prior], np.r_[c.first, first],
                      np.r_[c.last, [q[-1] for q in seqs]], c.cutoff, np.r_[c.at, at],
                      c.z)  # fmt: skip


def _bits(cols: np.ndarray) -> np.ndarray:
    """(n, 54) colours -> (54, 6, words) bitsets: which rows show colour c at facelet f (or a
    colour nobody knows)."""
    n = len(cols)
    pad = -n % 64
    hot = np.zeros((n + pad, 54, 7), bool)
    hot[np.arange(n)[:, None], np.arange(54)[None], cols] = True
    hot = hot[..., :6] | hot[..., 6:]  # a colour nobody knows matches any reading
    packed = np.packbits(hot, axis=0, bitorder="little")  # (words * 8, 54, 6)
    return np.ascontiguousarray(packed.transpose(1, 2, 0)).view(np.uint64)


def _match_step(n: int, v: int, most: int = 4_000_000) -> int:
    """Readings ``_match_chunks`` looks at together, for ``n`` states and ``v`` firm stickers."""
    words = (n + 63) // 64
    return max(1, min(int(2e7 // max(v * words * 8, 1)), most // max(n, 1)))


def _match_chunks(cols: np.ndarray, at: np.ndarray, seen: np.ndarray, most: int = 4_000_000):
    """Pairs (row, candidate) whose state shows the colours ``seen`` at facelets ``at`` (K, V)
    of the row's state, but for at most one, a few million at a time (with few firm stickers
    nearly every pair matches)."""
    table = _bits(cols)
    n = len(cols)
    step = _match_step(n, at.shape[1], most)
    for lo in range(0, len(at), step):
        g = table[at[lo : lo + step], seen[None]]  # (c, V, words)
        pre = np.bitwise_and.accumulate(g, axis=1)
        suf = np.bitwise_and.accumulate(g[:, ::-1], axis=1)[:, ::-1]
        ones = np.full_like(g[:, :1], np.uint64(0xFFFFFFFFFFFFFFFF))
        left = np.concatenate([ones, pre[:, :-1]], 1)
        right = np.concatenate([suf[:, 1:], ones], 1)
        any_ = np.bitwise_or.reduce(left & right, axis=1)  # (c, words)
        hit = np.unpackbits(any_.view(np.uint8), axis=1, bitorder="little")[:, :n]
        c, r = np.nonzero(hit)
        yield r, c + lo


def _matches(cols: np.ndarray, at: np.ndarray, seen: np.ndarray) -> tuple[np.ndarray, ...]:
    """All of ``_match_chunks`` at once."""
    got = list(_match_chunks(cols, at, seen))
    if not got:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    return np.concatenate([r for r, _ in got]), np.concatenate([c for _, c in got])


class _Search:
    """Checkpoint to checkpoint from the start state, then back from the solved end."""

    BRUTE = 400_000  # pairs of states and readings all tried; above, found by index
    mended: str | None = None  # how the scramble was done otherwise (``mended_start``)
    # told how far a beam has got: ("back" or "forward", stretches done, of how many)
    progress: Callable[[str, int, int], None] | None = None

    def __init__(self, record: SolveRecord, slots: list[Slot], points: list[Checkpoint],
                 times: tuple[float, float], s: Settings, end: np.ndarray = HOME,
                 unknown: np.ndarray | None = None):  # fmt: skip
        self.s, self.slots, self.points, self.end = s, slots, points, end
        self.unknown = unknown
        self.lm = _language_models(s.prior, tuple(s.learned))
        self._started = slots[0].start + 0.3 if slots else math.inf  # the solve is under way
        self.start = from_facelets(record.start_state)
        self._crosses: dict[tuple[bytes, int], list[tuple[int, ...]]] = {}
        self._cross_states = np.zeros(0, np.dtype((np.void, 20)))  # what the cross pause shows
        hold = HOLD_INDEX[record.hold] if record.hold else 0
        self.cross_at = self._cross_pause(points, hold)  # when the cross is judged, if ever
        if self.cross_at is not None:  # mid-cross colours: the reader missed what led there
            points = [p for p in points if not self._started - 0.3 < p.time < self.cross_at]
            points = [
                replace(p, garbage=max(p.garbage, s.cross_garbage))  # read right: a
                if p.start == self.cross_at
                else p
                for p in points
            ]  # cross shows it
        self.windows = self._crossing(self._whole_cross(_windows(slots, points, times, s)), points)
        prior = np.full(24, math.log(0.1 / 23) if record.hold else -LOG24)
        if record.hold:
            prior[HOLD_INDEX[record.hold]] = math.log(0.9)
        self.hold_prior = prior
        self.layers: list[_Layer] = []
        self.beam = s.beam
        self._offered: set[int] = set()  # cube keys whose next stage was offered
        self._rest: dict[int, set[tuple[int, ...]]] = {}  # cube key -> rest of an offered sequence

    def _cross_list(self, state: np.ndarray, hold: int) -> list[tuple[int, ...]]:
        key = (np.asarray(state, np.uint8).tobytes(), hold)
        if key not in self._crosses:
            self._crosses[key] = cfop.cross_solutions(
                state, hold, FACES.index(self.s.cross), self.s.cross_extra
            )
        return self._crosses[key]

    def _many_crosses(self, state: np.ndarray, hold: int) -> np.ndarray:
        """(n, L) every cross of at least one move, padded with ``NO_MOVE``."""
        s = self.s
        got = cfop.cross_array(state, hold, FACES.index(s.cross), s.cross_extra,
                               limit=s.cross_most)  # fmt: skip
        return got[got[:, 0] != NO_MOVE]

    def _cross_ends(self, state: np.ndarray, hold: int, seqs: np.ndarray) -> tuple[np.ndarray, ...]:
        """(len(seqs), 20) the cube after each sequence (padded) from ``state`` held ``hold``,
        and (len(seqs),) how it is held then."""
        out = np.empty((len(seqs), len(state)), np.uint8)
        holds = np.empty(len(seqs), np.int64)
        start = np.asarray(state, np.int64)
        for lo in range(0, len(seqs), 50_000):
            perm, nh = _compose(seqs[lo : lo + 50_000], hold)
            out[lo : lo + len(perm)] = np.take_along_axis(
                perm.astype(np.int64), np.tile(start, (len(perm), 1)), 1
            )
            holds[lo : lo + len(perm)] = nh
        return out, holds

    def _cross_pause(self, points: list[Checkpoint], hold: int) -> float | None:
        """When the cross is done: the start of the first real pause whose colours a cross
        from the start state shows (or a cross and a turn of the top, as people make while
        they look for a pair), and late enough for one. None when no pause shows one: then
        nothing is assumed about when the cross ends. Its colours tell the few cube states a
        cross may have left (``_cross_offers``)."""
        s = self.s
        if not (s.stages and s.algorithms) or s.prior != "cfop" or s.cross_fit <= 0:
            return None
        first = self._started - 0.3
        pauses = [p for p in points if len(p.facelets) >= s.cross_facelets
                  and p.end - p.start >= s.cross_still and p.start > self._started
                  and p.start - first <= s.cross_seconds]  # fmt: skip
        if not pauses:
            return None
        seqs = self._many_crosses(self.start, hold)
        if not len(seqs):
            return None
        fewest = int(np.isin(seqs, cfop.FACE_TURNS).sum(1).min())
        ends, nh = self._cross_ends(self.start, hold, seqs)
        del seqs
        ends = np.unique(np.concatenate([ends, *_top_turned(ends, nh)]), axis=0)
        cols = cfop.colours(ends, self.unknown)
        for p in pauses:
            if p.start - first < fewest / s.cross_tps:
                continue
            if (rust := fast.heal()) is not None:
                seen = p.fast(rust)
                fits = [seen.fit(cols, HELD_AT[h][p.facelets].tolist(), h) for h in range(24)]
            else:
                fits = [p.fit(cols[:, HELD_AT[h][p.facelets]], np.full(len(ends), h))
                        for h in range(24)]  # fmt: skip
            fit = np.max(fits, axis=0)
            if p.best_fit() - fit.max() <= s.cross_fit:
                self._cross_states = np.sort(_rows(ends[fit >= fit.max() - s.cross_keep]))
                return p.start
        return None

    def _cross_offers(self, state: np.ndarray, hold: int) -> list[tuple[int, ...]]:
        """The crosses offered from a state: from the start state, every cross (of many) that
        leaves a cube the cross pause shows, with the turn of the top after it if one was made;
        else the near-shortest ones."""
        if len(self._cross_states) and np.array_equal(state, self.start):
            key = (np.asarray(state, np.uint8).tobytes(), -1 - hold)
            if key not in self._crosses:
                seqs = self._many_crosses(state, hold)
                got: list[tuple[int, ...]] = []
                if len(seqs):
                    ends, nh = self._cross_ends(state, hold, seqs)
                    for u, x in zip((None, *_TOP), (ends, *_top_turned(ends, nh)), strict=True):
                        ok = np.isin(_rows(x), self._cross_states)
                        got += [
                            tuple(m for m in q if m != NO_MOVE) + ((u,) if u is not None else ())
                            for q in seqs[ok].tolist()
                        ]
                self._crosses[key] = got
            if self._crosses[key]:
                return self._crosses[key]
        return self._cross_list(state, hold)

    def _whole_cross(self, windows: list[_Window]) -> list[_Window]:
        """The stretch from the first move to the cross pause as one, not cut where nothing
        was seen (``_halves``): each cross offered is then one reading from the start state to
        a cube the pause shows, kept for its colours however little of it was heard. (People
        turn the whole cube during the cross, so what was heard is named from other holds.)"""
        if self.cross_at is None:
            return windows
        lo = self._started - 0.6
        out: list[_Window] = []
        for w in windows:
            last = out[-1].end if out else None
            if last is not None and not len(last.facelets) and lo <= last.time < self.cross_at:
                w = _Window([*out.pop().positions, *w.positions], w.end)
            out.append(w)
        return out

    def _judged(self, point: Checkpoint | None) -> bool:
        """Whether a checkpoint is a real pause at or after the one the cross is judged at."""
        return bool(
            self.cross_at is not None and point is not None and point.start >= self.cross_at
            and (self._paused(point) or point.start == self.cross_at)
        )  # fmt: skip

    def _crossing(self, windows: list[_Window], points: list[Checkpoint]) -> list[_Window]:
        """The reading trusted less from the first move to the first real pause: people do the
        cross so fast that the reader misses most of it (it hears a third of a real cross, a
        fifth of a drill's moves go unheard). There moves are more often missed and the moves
        heard are less sure, so the colours after the cross choose it."""
        s = self.s
        if not s.stages or s.prior != "cfop" or s.cross_temper >= 1:
            return windows
        first = self._started - 0.3
        if self.cross_at is None:
            return windows
        lo, hi = first - 0.3, self.cross_at
        t = s.cross_temper

        def temper(logp: np.ndarray) -> np.ndarray:
            x = t * logp
            return x - np.logaddexp.reduce(x)

        def soften(pos):
            if pos.end < lo or pos.start > hi:
                return pos
            if isinstance(pos, Slot):
                real, fake = temper(np.array([pos.real, pos.fake]))
                return replace(pos, logp=temper(pos.logp), real=float(real), fake=float(fake))
            return replace(pos, logp=temper(pos.logp), miss=max(pos.miss, math.log(s.cross_miss)))

        for w in windows:
            w.positions = [soften(p) for p in w.positions]
        return windows

    def _paused(self, point: Checkpoint | None) -> bool:
        """Whether a checkpoint is a real pause in the solve (still for ``s.pause_still``
        seconds, after the first moves): people have their cross by then."""
        s = self.s
        return bool(
            s.stages and point is not None and len(point.facelets)
            and point.end - point.start >= s.pause_still and point.start > self._started
        )  # fmt: skip

    def run(self) -> None:
        k = 24
        states = np.tile(self.start, (k, 1))
        holds = np.arange(k)
        stage = stage_of(states, holds) if self.s.prior == "cfop" else np.zeros(k, np.int8)
        none = np.zeros(0, np.int64)
        layer = _Layer(states, holds, np.full(k, NONE), stage.astype(np.int8),
                       self.hold_prior.copy(), np.full(k, -1), none, none,
                       none, np.zeros(0), unknown=self.unknown)  # fmt: skip
        self.layers = [layer]
        for w in self.windows:
            if w.cands is None or w.width < self.s.window:
                self.relist(w, max(w.width, self.s.window))
        self.ahead = self._look_back()
        for j, w in enumerate(self.windows):
            self._continue(layer, j)
            self._offer(layer, j)
            self._offer_stages(layer, j)
            w.used = _with_extra(w.cands, w.extra, self.lm, self.s)
            layer = self._step(layer, w, self.ahead[j + 1])
            self.layers.append(layer)
            if self.progress is not None:
                self.progress("forward", j + 1, len(self.windows))
            if not len(layer.alpha):
                break

    def _look_back(self) -> list[tuple[np.ndarray, np.ndarray] | None]:
        """A beam from the end back towards the start over the same stretches (listings only):
        per checkpoint, the states from which the rest of the solve fits, and how well (sorted
        keys, scores). The forward search keeps those, however it got there: what lies beyond a
        stretch without colours is only known from the other side."""
        states = np.tile(self.end, (24, 1))
        holds, beta, nxt = np.arange(24), np.zeros(24), np.full(24, NONE)
        out: list = [None] * (len(self.windows) + 1)
        out[-1] = _sorted_keys(states, holds, beta)
        for i in range(len(self.windows) - 1, 0, -1):
            w, point = self.windows[i], self.windows[i - 1].end
            states, holds, beta, nxt = self._back_step(states, holds, beta, nxt, w.cands, point)
            if not len(beta):
                break
            out[i] = _sorted_keys(states, holds, beta)
            if self.progress is not None:
                self.progress("back", len(self.windows) - i, len(self.windows) - 1)
        return out

    def _back_step(self, states, holds, beta, nxt, c: Candidates,
                   point: Checkpoint) -> tuple[np.ndarray, ...]:  # fmt: skip
        """States before a stretch, from states after it (``nxt``: the move made next)."""
        s, lm = self.s, self.lm[ANY]
        blank = not len(point.facelets)
        beam = self.beam * (BLANK_BEAM if blank else 1)
        cols = cfop.colours(states, self.unknown) if not blank else None
        present = np.unique(holds)
        turning = np.flatnonzero(_TURNS_HOLD[c.moves].any(1))  # readings that change the hold
        still = np.setdiff1d(np.arange(len(c)), turning)
        made = {int(h): _compose(c.moves[still], int(h)) for h in present}
        spun = [_compose(c.moves[turning], h1) for h1 in range(24)] if len(turning) else []
        found, floor = [], -np.inf
        rust = fast.heal()
        if rust is not None:
            whole = lambda x, t: np.ascontiguousarray(x, t)  # noqa: E731
            back = rust.Back(whole(beta, np.float64), whole(nxt, np.int64), cols,
                             whole(c.read, np.float64), whole(c.lm[:, ANY], np.float64),
                             whole(c.last, np.int64), whole(lm, np.float64), _again(),
                             s.lm_weight)  # fmt: skip
            sight = None if blank else point.fast(rust)
        for h2 in present:
            # (reading, hold before it) pairs that end in hold h2, and their permutations
            ks, h1s, perms = [still], [np.full(len(still), h2)], [made[int(h2)][0]]
            for h1, (perm, nh) in enumerate(spun):
                hit = nh == h2
                ks.append(turning[hit])
                h1s.append(np.full(int(hit.sum()), h1))
                perms.append(perm[hit])
            ks, h1s, perms = np.concatenate(ks), np.concatenate(h1s), np.concatenate(perms)
            every = np.flatnonzero(holds == h2)
            if not len(ks) or not len(every):
                continue
            mine: list[tuple] = []  # this hold's best pairs so far: (rows, kk, score)
            if rust is not None:
                floor = self._fast_back(rust, back, sight, point, cols, beta, every, ks, h1s,
                                        perms, c.rank, floor, beam, mine)  # fmt: skip
                if mine:
                    rows, kk, sc = _best_of(mine, 4 * beam, floor)
                    found.append((rows, ks[kk], h1s[kk], sc, perms[kk]))
                if sum(len(f[3]) for f in found) > 8 * beam:
                    found = [_best_of(found, 4 * beam, floor, by=3)]
                continue
            at = None
            if not blank:
                at = np.take_along_axis(perms, HELD_AT[h1s][:, point.facelets], 1).astype(np.int64)

            if at is not None and len(every) * len(ks) > self.BRUTE:
                firm = np.flatnonzero(point.sure >= 0.8)
                read = point.logl[firm, :6].argmax(1)
                top_r = np.argsort(-beta[every])[:200]
                top_k = np.argsort(-c.rank[ks])[:200]
                cheap = np.argsort(-c.rank[ks])[: s.misread_readings]
                pairs = itertools.chain(
                    ((every[mr], mk) for mr, mk in _match_chunks(cols[every], at[:, firm], read)),
                    [(every[np.repeat(top_r, len(top_k))], np.tile(top_k, len(top_r)))],
                    [(np.repeat(every, len(cheap)), np.tile(cheap, len(every)))],
                )
            else:
                step = max(1, int(2e6 // (len(ks) * (1 if blank else len(point.facelets)))))
                pairs = ((np.repeat(every[lo : lo + step], len(ks)),
                          np.tile(np.arange(len(ks)), len(every[lo : lo + step])))
                         for lo in range(0, len(every), step))  # fmt: skip
            for rows, kk in pairs:
                if not len(rows):
                    continue
                r = ks[kk]
                nx = np.minimum(nxt[rows], N_MOVES - 1)  # the next move's prior, given ours
                lr = np.minimum(c.last[r], N_MOVES - 1)
                after = lm[lr, nx] - lm[NONE, nx] + _again()[lr, nx]
                link = np.where((c.last[r] < NO_MOVE) & (nxt[rows] < NONE), after, 0.0)
                sc = beta[rows] + c.read[r] + c.lm[r, ANY] + s.lm_weight * link
                if at is not None:
                    seen = np.take_along_axis(cols[rows], at[kk], 1)
                    sc = sc + point.fit(seen, h1s[kk])
                floor = max(floor, float(sc.max()) - s.margin)
                ok = np.flatnonzero(sc >= floor)
                mine.append((rows[ok], kk[ok], sc[ok]))
                if sum(len(m[2]) for m in mine) > 8 * beam:  # only the best 4 beams can be kept
                    mine = [_best_of(mine, 4 * beam, floor)]
            if mine:
                rows, kk, sc = _best_of(mine, 4 * beam, floor)
                found.append((rows, ks[kk], h1s[kk], sc, perms[kk]))
            if sum(len(f[3]) for f in found) > 8 * beam:
                found = [_best_of(found, 4 * beam, floor, by=3)]
        if not found:
            return states[:0], holds[:0], beta[:0], nxt[:0]
        rows, kk, h1s, sc, perms = (np.concatenate(x) for x in zip(*found, strict=True))
        keep = np.flatnonzero(sc >= sc.max() - s.margin)
        if len(keep) > 4 * beam:
            keep = keep[np.argpartition(-sc[keep], 4 * beam)[: 4 * beam]]
        rows, kk, h1s, sc = rows[keep], kk[keep], h1s[keep], sc[keep]
        inv = _inverse(perms[keep]).astype(np.int64)
        pre = np.take_along_axis(inv, states[rows].astype(np.int64), 1).astype(np.uint8)
        first = np.where(c.first[kk] < NO_MOVE, c.first[kk], nxt[rows])
        key = _cube_key(pre, h1s)
        order = np.lexsort((-sc, key))
        heads = order[np.r_[True, key[order][1:] != key[order][:-1]]]
        heads = heads[np.argsort(-sc[heads])][:beam]
        return pre[heads], h1s[heads], sc[heads], first[heads]

    def _fast_back(self, rust, back, sight, point: Checkpoint, cols, beta, every, ks, h1s,
                   perms, rank, floor: float, beam: int, mine: list) -> float:  # fmt: skip
        """``_back_step``'s pairs of the states ``every`` and readings ``ks``, scored by the Rust
        part into ``mine`` in the same chunks; returns the floor reached."""
        reach = self.s.margin
        places = None
        if sight is not None:
            places = rust.Places(perms, h1s.astype(np.int64), point.facelets.tolist(), False)

        def add(got) -> None:
            nonlocal floor
            rows, kk, sc, best, looked = got
            if not looked:
                return
            floor = max(floor, best - reach)
            mine.append((rows, kk, sc))
            if sum(len(m[2]) for m in mine) > 8 * beam:  # only the best 4 beams can be kept
                mine[:] = [_best_of(mine, 4 * beam, floor)]

        if places is not None and len(every) * len(ks) > self.BRUTE:
            firm = np.flatnonzero(point.sure >= 0.8)
            read = point.logl[firm, :6].argmax(1)
            matcher = rust.Matcher(cols[every], firm.tolist(), read.tolist())
            step = _match_step(len(every), len(firm))
            for lo in range(0, len(ks), step):
                add(back.matches(every, ks, matcher, sight, places, lo, min(lo + step, len(ks)),
                                 floor, reach))  # fmt: skip
            top_r = np.argsort(-beta[every])[:200]
            top_k = np.argsort(-rank[ks])[:200]
            cheap = np.argsort(-rank[ks])[: self.s.misread_readings]
            for rows, kk in (
                (every[np.repeat(top_r, len(top_k))], np.tile(top_k, len(top_r))),
                (np.repeat(every, len(cheap)), np.tile(cheap, len(every))),
            ):
                add(back.pairs(rows, kk, ks, sight, places, floor, reach))
            return floor
        step = max(1, int(2e6 // (len(ks) * (1 if places is None else len(point.facelets)))))
        for lo in range(0, len(every), step):
            add(back.pairs(every[lo : lo + step], None, ks, sight, places, floor, reach))
        return floor

    def relist(self, w: _Window, width: int) -> None:
        w.cands = _enumerate(w.positions, self.s, width, self.lm)
        w.width = width

    def _offer(self, layer: _Layer, j: int) -> None:
        """OLL and PLL algorithms for the states about to start one, aligned whole to this
        stretch and the next few: each stretch's part becomes a reading of that stretch."""
        s = self.s
        if not s.algorithms or s.prior != "cfop":
            return
        ready = (layer.stage == cfop.PAIRS[-1]) | (layer.stage == cfop.OLL_DONE)
        at = np.flatnonzero(ready & (layer.alpha >= layer.alpha.max() - s.margin))
        if not len(at):
            return
        at = at[np.argsort(-layer.alpha[at])[:100]]
        algs, perms, holds = _last_layer(tuple(s.learned))
        found: set[int] = set()
        sources: dict[tuple[int, ...], tuple[np.ndarray, int]] = {}
        for r in at:
            h = int(layer.holds[r])
            goal = cfop.OLL_DONE if layer.stage[r] == cfop.PAIRS[-1] else cfop.DONE
            mine = np.flatnonzero(stage_of(perms[h][:, layer.states[r]], holds[h]) >= goal)
            for a in mine.tolist():
                sources.setdefault(tuple(int(m) for m in algs[a]), (layer.states[r], h))
            found |= set(mine.tolist())
        kept = self._place([algs[a] for a in found], self._spans(j, 4.0))
        self._remember(kept, sources)

    def _offer_stages(self, layer: _Layer, j: int) -> None:
        """The next stage of the best states that have no cross yet or pairs still to build:
        every near-shortest cross (``cfop.cross_solutions``) or every pair insert made of short
        triggers (``cfop.pair_solutions``). They come from the cube, not from what was heard,
        so they hold the true moves where the reader missed most of them; the best by their
        reading are offered whole, like the algorithms of the last layer."""
        s = self.s
        if not (s.stages and s.algorithms) or s.prior != "cfop":
            return
        live = (layer.stage < cfop.PAIRS[-1]) & (layer.alpha >= layer.alpha.max() - s.margin)
        at = np.flatnonzero(live)
        if not len(at):
            return
        at = at[np.argsort(-layer.alpha[at])[: s.stage_states]]
        keys = _cube_key(layer.states[at], layer.holds[at])
        source: dict[tuple[int, ...], tuple[np.ndarray, int]] = {}  # sequence -> from where
        crossing = False
        for r, key in zip(at, keys.tolist(), strict=True):
            if key in self._offered:
                continue
            self._offered.add(key)
            state, h = layer.states[r], int(layer.holds[r])
            if layer.stage[r] == 0:
                got = self._cross_offers(state, h)
                crossing = True
            else:
                got = cfop.pair_solutions(state, h)
                if s.chain and layer.stage[r] <= cfop.PAIRS[-3] and self._dark(j):
                    got = got + self._chained(state, h, got, j)
            for q in got:
                if q:
                    source.setdefault(q, (state, h))
        if source:
            seqs = sorted(source)
            seconds, after = s.stage_seconds, self._started - 0.3  # colours after the stage
            if crossing and self.cross_at is not None:  # a cross ends at its pause
                seconds = max(seconds, self.cross_at - after + 0.5)
                after = self.cross_at
            spans = self._spans(j, seconds)
            shown = self._shown(seqs, source, spans, after)
            floor = (self.cross_at, s.cross_read) if crossing and self.cross_at else None
            kept = self._place(seqs, spans, s.stage_keep, shown, floor)
            self._remember(kept, source)

    def _dark(self, j: int) -> bool:
        """Whether stretch ``j`` holds a dark gap (``Settings.dark``)."""
        return any(isinstance(p, Gap) and p.dark for p in self.windows[j].positions)

    def _chained(self, state: np.ndarray, hold: int, firsts: list, j: int) -> list:
        """Two pairs one after the other from a state: the ``chain_first`` inserts that fit
        stretch ``j`` best (aligned anywhere in it), each followed by every insert of the next
        pair (``cfop.pair_solutions``). Where the reader saw nothing for long, two pairs can
        fall between checkpoints."""
        s, rust = self.s, fast.heal()
        firsts = [q for q in firsts if q]
        if len(firsts) > s.chain_first:
            positions = self.windows[j].positions
            fit = np.full(len(firsts), -np.inf)
            if rust is not None:
                fit = _fast_positions(rust, positions, s).best(_padded(firsts))
            by_length: dict[int, list[int]] = {}
            for k, q in enumerate(firsts if rust is None else ()):
                by_length.setdefault(len(q), []).append(k)
            for n, ks in by_length.items():
                mv = np.array([firsts[k] for k in ks], np.int64).reshape(len(ks), n)
                best, _ = _align_many(mv, positions, s)
                fit[ks] = best[:, :, n].max(1)
            firsts = [firsts[k] for k in np.argsort(-fit)[: s.chain_first] if np.isfinite(fit[k])]
        if not firsts:
            return []
        perm, nh = _compose(_padded(firsts), hold)
        after = perm[:, state].astype(np.uint8)
        if rust is not None:
            then = rust.pair_solutions(np.ascontiguousarray(after), nh.tolist(), 2, 20000)
        else:
            then = [cfop.pair_solutions(a, int(h)) for a, h in zip(after, nh, strict=True)]
        return [q + r for q, rs in zip(firsts, then, strict=True) for r in rs if r]

    def _remember(self, kept: list[tuple[int, ...]], source: dict) -> None:
        """For each offered sequence, the rest of it after each of its first moves, by the
        state those moves lead to (``_continue``)."""
        for q in kept:
            if q not in source:
                continue
            state, h = source[q]
            state = np.asarray(state)
            for k, m in enumerate(q[:-1]):
                state = PERMS[_PERM_OF[m, h]][state]
                h = int(NEXT_HOLD[m, h])
                key = int(_cube_key(state[None], np.array([h]))[0])
                self._rest.setdefault(key, set()).add(tuple(q[k + 1 :]))

    def _continue(self, layer: _Layer, j: int) -> None:
        """The rest of an offered sequence for the states that made its first moves: a stage
        split over stretches is only searched whole if each part comes from the same way of
        placing it, so the rest is offered again from where its path got to."""
        if not self._rest or not len(layer.alpha):
            return
        live = layer.alpha >= layer.alpha.max() - self.s.margin
        rest: set[tuple[int, ...]] = set()
        for key in np.unique(_cube_key(layer.states[live], layer.holds[live])).tolist():
            rest |= self._rest.pop(key, set())
        if rest:
            self._place(sorted(rest), self._spans(j, self.s.stage_seconds))

    def _shown(self, seqs: list, source: dict, spans: list[int], after: float) -> np.ndarray:
        """(len(seqs),) how well each sequence's end state shows what the best checkpoint in
        reach from ``after`` saw (``Checkpoint.fit`` against a state showing exactly that: 0 at
        best). A stage ends in a pause, where the colours are clear: thousands of crosses become
        a few. Colours seen before (in inspection) say nothing of where a stage ends."""
        points = [self.windows[i].end for i in spans]
        points = [p for p in points if p is not None and len(p.facelets) and p.sightings >= 6
                  and p.start >= after - 1e-9]  # fmt: skip
        out = np.zeros(len(seqs))
        if not points:
            return out
        groups: dict[tuple, list[int]] = {}
        for k, q in enumerate(seqs):
            state, h = source[q]
            groups.setdefault((state.tobytes(), h), []).append(k)
        for (raw, h), ks in groups.items():
            state = np.frombuffer(raw, np.uint8).astype(np.int64)
            perm, nh = _compose(_padded([seqs[k] for k in ks]), h)
            end = np.take_along_axis(perm, np.tile(state, (len(ks), 1)), 1).astype(np.uint8)
            cols = cfop.colours(end, self.unknown)
            best = np.full(len(ks), -np.inf)
            for p in points:
                seen = np.take_along_axis(cols, HELD_AT[nh][:, p.facelets], 1)
                best = np.maximum(best, p.fit(seen, nh) - p.best_fit())
            out[ks] = best
        return out

    def _spans(self, j: int, seconds: float) -> list[int]:
        """Stretch ``j`` and those after it that start within ``seconds`` of it, or of the
        first move when it starts before (in inspection)."""
        spans = []
        t0 = max(self.windows[j].positions[0].start, self._started - 0.3)
        for i in range(j, len(self.windows)):
            spans.append(i)
            last = self.windows[i].positions[-1]
            if last.end - t0 > seconds or self.windows[i].end is None:
                break
        return spans

    def _place(self, sequences, spans: list[int], keep: int | None = None,
               bonus: np.ndarray | None = None,
               floor: tuple[float, float] | None = None) -> list[tuple[int, ...]]:  # fmt: skip
        """Each sequence aligned whole to the first one, two, ... of ``spans`` (``_align``):
        each stretch's part becomes a reading of that stretch (``_Window.extra``). With
        ``keep``, only that many sequences, best by their best alignment plus ``bonus`` (times
        ``Settings.shown_weight``: a clear checkpoint matched outweighs much of the reading).
        ``floor``: (time, nats): in the stretch ending at the checkpoint starting then, the
        parts all read higher alike, so that the best reads at most that many nats below the
        best reading listed there. Returns the sequences placed."""
        s = self.s
        ws = [self.windows[i] for i in spans]
        positions = [p for w in ws for p in w.positions]
        ends = np.cumsum([len(w.positions) for w in ws])  # positions up to each stretch's end
        by_length: dict[int, list] = {}
        for k, q in enumerate(sequences):
            by_length.setdefault(len(q), []).append(k)
        extra = np.zeros(len(sequences)) if bonus is None else np.asarray(bonus, float)
        if (rust := fast.heal()) is not None and len(sequences):
            index, got = _fast_positions(rust, positions, s).place(
                _padded(sequences), ends.tolist(), keep,
                np.ascontiguousarray(s.shown_weight * extra))  # fmt: skip
            parts = []
            for w, (moves, scores, acts) in zip(ws, got, strict=True):
                n = (moves != NO_MOVE).sum(1).tolist()
                acts = acts.reshape(len(moves), len(w.positions), WIDE)
                parts.append(
                    {
                        tuple(q[:k]): (score, act)
                        for q, k, score, act in zip(
                            moves.tolist(), n, scores.tolist(), acts, strict=True
                        )
                    }
                )
            self._add_parts(ws, parts, floor)
            return [tuple(int(m) for m in sequences[k]) for k in index]
        placed = []  # (rank, moves, how, score at each stretch's end)
        for n, index in by_length.items():
            seqs = np.array([sequences[k] for k in index], np.int64).reshape(len(index), n)
            index = np.asarray(index)
            for lo in range(0, len(seqs), 2000):
                mv = seqs[lo : lo + 2000]
                best, how = _align_many(mv, positions, s)
                at_end = best[:, ends, n]
                top = at_end.max(1) + s.shown_weight * extra[index[lo : lo + 2000]]
                placed += [(float(top[r]), mv[r], how[r], at_end[r])
                           for r in np.flatnonzero(np.isfinite(top))]  # fmt: skip
        if keep is not None and len(placed) > keep:
            placed = sorted(placed, key=lambda x: -x[0])[:keep]
        kept = [tuple(int(m) for m in mv) for _, mv, _, _ in placed]
        parts: list[dict] = [{} for _ in ws]  # per stretch: moves -> (read, acts)
        for _, mv, how, at_end in placed:
            for e in np.flatnonzero(np.isfinite(at_end)):
                acts, lo = _backtrack(how, mv, int(ends[e])), 0
                for i, w in enumerate(ws[: e + 1]):
                    part = acts[lo : lo + len(w.positions)]
                    lo += len(w.positions)
                    key = tuple(int(m) for row in part for m in row if m >= 0)
                    score = _part_score(w.positions, part, s)
                    if key not in parts[i] or parts[i][key][0] < score:
                        parts[i][key] = (score, part.copy())
        self._add_parts(ws, parts, floor)
        return kept

    @staticmethod
    def _add_parts(ws: list[_Window], parts: list[dict], floor: tuple[float, float] | None) -> None:
        """``_place``'s parts (per stretch: moves -> (reading score, acts)) as readings of their
        stretches, where they read better than what is there."""
        for w, got in zip(ws, parts, strict=True):
            lift = 0.0
            if got and floor is not None and w.end is not None and w.end.start == floor[0]:
                best = max(v[0] for v in got.values())  # the parts all read higher, alike
                lift = max(0.0, float(w.cands.read.max()) - floor[1] - best)
            for key, (score, part) in got.items():
                if key not in w.extra or w.extra[key][0] < score + lift:
                    w.extra[key] = (score + lift, part)

    # -- one stretch
    def _scores(self, layer: _Layer, c: Candidates, rows: np.ndarray, ks: np.ndarray,
                nh: np.ndarray, at: np.ndarray | None,
                point: Checkpoint | None) -> np.ndarray:  # fmt: skip
        """Exact scores of the pairs (state rows, reading ks) of one hold."""
        s, lm = self.s, self.lm
        group = _group_of(layer.stage[rows], s.prior)
        first, ctx = c.first[ks], layer.ctx[rows]
        f = np.minimum(first, N_MOVES - 1)
        prior = s.lm_weight * (lm[group, ctx, f] + _again()[ctx, f])
        prior = prior - c.z[c.at[ks], group, ctx] + c.lm[ks, group]
        score = layer.alpha[rows] + c.read[ks] + np.where(first == NO_MOVE, 0.0, prior)
        if at is not None:
            seen = np.take_along_axis(layer.cols[rows], at[ks], 1)
            score = score + point.fit(seen, nh[ks])
        return score

    def _block(self, layer: _Layer, c: Candidates, rows: np.ndarray, at: np.ndarray | None,
               nh: np.ndarray, point: Checkpoint | None) -> np.ndarray:  # fmt: skip
        """(len(rows), K) scores of every reading after each of the states ``rows``; ``at``:
        (K, V) the facelets now (of the scan) that each reading brings to the seen places."""
        s, lm = self.s, self.lm
        group = _group_of(layer.stage[rows], s.prior)
        first = np.minimum(c.first, N_MOVES - 1)
        g, ctx = group[:, None], layer.ctx[rows][:, None]
        prior = s.lm_weight * (lm[g, ctx, first[None]] + _again()[ctx, first[None]])
        prior = prior - c.z[c.at[None], g, ctx]
        prior = prior + c.lm[:, group].T
        score = layer.alpha[rows][:, None] + c.read[None]
        score = score + np.where(c.first[None] == NO_MOVE, 0.0, prior)
        if at is not None:
            score = score + point.fit(layer.cols[rows][:, at], nh[None])
        return score

    def _pairs(
        self,
        layer: _Layer,
        w: _Window,
        rows: np.ndarray,
        perm: np.ndarray,
        nh: np.ndarray,
        beam: int,
        forward=None,
    ) -> tuple[np.ndarray, ...]:
        """(rows, readings, scores) worth keeping for the states ``rows`` (one hold)."""
        s, c, point = self.s, w.used, w.end
        n, k = len(rows), len(c)
        reach = s.margin
        seen = point is not None and len(point.facelets) > 0
        if forward is not None and point is not None:
            return self._fast_pairs(forward, layer, c, point, rows, perm, nh, beam)
        inv = _inverse(perm) if seen else None
        at = None
        if seen:
            at = np.take_along_axis(inv, HELD_AT[nh][:, point.facelets], 1).astype(np.int64)
        if point is not None and (n * k <= self.BRUTE or not seen):
            out_r, out_k, out_s = [], [], []
            floor = -np.inf
            step = max(1, int(4e6 // max(k * (at.shape[1] if at is not None else 1), 1)))
            ahead = layer.ahead if layer.ahead is not None else np.zeros(len(layer.alpha))
            for lo in range(0, n, step):
                r = rows[lo : lo + step]
                sc = self._block(layer, c, r, at, nh, point).ravel()
                floor = max(floor, float(sc.max()) - reach)
                ok = np.flatnonzero(sc >= floor)
                if point is not None and not seen and len(ok) > 4 * beam:
                    guide = sc[ok] + np.repeat(ahead[r], k)[ok]  # the parent's look-ahead
                    ok = np.r_[ok[np.argpartition(-sc[ok], 2 * beam)[: 2 * beam]],
                               ok[np.argpartition(-guide, 2 * beam)[: 2 * beam]]]  # fmt: skip
                    ok = np.unique(ok)
                out_r.append(r[ok // k])
                out_k.append(ok % k)
                out_s.append(sc[ok])
            return np.concatenate(out_r), np.concatenate(out_k), np.concatenate(out_s)
        if point is None:  # the end: the states each reading takes to solved
            pre = np.take_along_axis(
                inv if inv is not None else _inverse(perm),
                self.end[None].astype(np.int64).repeat(k, 0),
                1,
            )
            keys = _cube_key(pre, np.zeros(k, np.int64))
            mine = _cube_key(layer.states[rows], np.zeros(n, np.int64))
            order = np.argsort(mine)
            lo_ = np.searchsorted(mine[order], keys)
            hi_ = np.searchsorted(mine[order], keys, side="right")
            kk = np.repeat(np.arange(k), hi_ - lo_)
            r = rows[
                order[np.concatenate([np.arange(a, b) for a, b in zip(lo_, hi_, strict=True)])]
            ]
            r = r if len(r) else np.zeros(0, np.int64)
            return r, kk, self._scores(layer, c, r, kk, nh, None, None)
        # a checkpoint: pairs whose state shows what was read, but for one sticker; and the
        # best few by reading alone, for when the checkpoint was misread
        firm = np.flatnonzero(point.sure >= 0.8)
        read = point.logl[firm, :6].argmax(1)
        top_r = np.argsort(-layer.alpha[rows])[:200]
        top_k = np.argsort(-c.rank)[:200]
        cheap = np.argsort(-c.rank)[: s.misread_readings]  # any state may pass a misread one
        chunks = itertools.chain(
            ((rows[mr], mk) for mr, mk in _match_chunks(layer.cols[rows], at[:, firm], read)),
            [(rows[np.repeat(top_r, len(top_k))], np.tile(top_k, len(top_r)))],
            [(np.repeat(rows, len(cheap)), np.tile(cheap, len(rows)))],
        )
        ahead = layer.ahead if layer.ahead is not None else np.zeros(len(layer.alpha))
        got, floor = [], -np.inf
        for r, kk in chunks:  # a few million at a time: with few firm stickers, most match
            if not len(r):
                continue
            sc = self._scores(layer, c, r, kk, nh, at, point)
            floor = max(floor, float(sc.max()) - reach)
            ok = sc >= floor
            got.append((r[ok], kk[ok], sc[ok]))
            if sum(len(g[2]) for g in got) > 16 * beam:
                # ``_step`` keeps at most the best 4 beams by score and by look-ahead
                r, kk, sc = (np.concatenate(x) for x in zip(*got, strict=True))
                keep = sc >= floor
                r, kk, sc = r[keep], kk[keep], sc[keep]
                by_score = np.argpartition(-sc, 8 * beam)[: 8 * beam]
                by_guide = np.argpartition(-(sc + ahead[r]), 8 * beam)[: 8 * beam]
                ok = np.unique(np.r_[by_score, by_guide])
                got = [(r[ok], kk[ok], sc[ok])]
        if not got:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        r, kk, sc = (np.concatenate(x) for x in zip(*got, strict=True))
        ok = sc >= sc.max() - reach
        return r[ok], kk[ok], sc[ok]

    def _fast_forward(self, layer: _Layer, c: Candidates, point: Checkpoint | None):
        """A stretch's states and readings, for the Rust part: (module, them, the move prior, the
        checkpoint's colours); None without it."""
        rust = fast.heal()
        if rust is None or point is None:
            return None
        whole = lambda x, t: np.ascontiguousarray(x, t)  # noqa: E731
        seen = len(point.facelets) > 0
        of = rust.Forward(
            whole(layer.alpha, np.float64), whole(layer.ctx, np.int64),
            whole(_group_of(layer.stage, self.s.prior), np.int64),
            whole(layer.cols, np.uint8) if seen else None, whole(c.read, np.float64),
            whole(c.lm, np.float64), whole(c.first, np.int64), whole(c.at, np.int64),
            whole(c.z, np.float64),
        )  # fmt: skip
        prior = rust.Prior(whole(self.lm, np.float64), _again(), self.s.lm_weight)
        return rust, of, prior, point.fast(rust) if seen else None

    def _fast_pairs(self, forward, layer: _Layer, c: Candidates, point: Checkpoint,
                    rows: np.ndarray, perm: np.ndarray, nh: np.ndarray, beam: int):  # fmt: skip
        """``_pairs`` before a checkpoint, scored by the Rust part in the same chunks."""
        rust, of, prior, seen = forward
        n, k, reach = len(rows), len(c), self.s.margin
        ahead = layer.ahead if layer.ahead is not None else np.zeros(len(layer.alpha))
        places = None
        if seen is not None:
            places = rust.Places(perm, nh, point.facelets.tolist(), True)
        got, floor = [], -np.inf
        if seen is None or n * k <= self.BRUTE:
            step = max(1, int(4e6 // max(k * (len(point.facelets) if seen is not None else 1), 1)))
            for lo in range(0, n, step):
                r, kk, sc, best, _ = of.block(prior, rows[lo : lo + step], seen, places, floor,
                                              reach)  # fmt: skip
                floor = max(floor, best - reach)
                if seen is None and len(sc) > 4 * beam:
                    ok = _top_either(sc, sc + ahead[r], 2 * beam)  # the parent's look-ahead
                    r, kk, sc = r[ok], kk[ok], sc[ok]
                got.append((r, kk, sc))
            return tuple(np.concatenate(x) for x in zip(*got, strict=True))
        firm = np.flatnonzero(point.sure >= 0.8)
        read = point.logl[firm, :6].argmax(1)
        matcher = rust.Matcher(layer.cols[rows], firm.tolist(), read.tolist())
        step = _match_step(n, len(firm))
        top_r = np.argsort(-layer.alpha[rows])[:200]
        top_k = np.argsort(-c.rank)[:200]
        cheap = np.argsort(-c.rank)[: self.s.misread_readings]  # any state may pass a misread one
        chunks = itertools.chain(
            (of.matches(prior, rows, matcher, seen, places, lo, min(lo + step, k), floor, reach)
             for lo in range(0, k, step)),
            (of.pairs(prior, r, kk, seen, places, floor, reach) for r, kk in (
                (rows[np.repeat(top_r, len(top_k))], np.tile(top_k, len(top_r))),
                (np.repeat(rows, len(cheap)), np.tile(cheap, len(rows))))),
        )  # fmt: skip
        for r, kk, sc, best, looked in chunks:
            if not looked:
                continue
            floor = max(floor, best - reach)
            got.append((r, kk, sc))
            if sum(len(g[2]) for g in got) > 16 * beam:
                # ``_step`` keeps at most the best 4 beams by score and by look-ahead
                r, kk, sc = (np.concatenate(x) for x in zip(*got, strict=True))
                keep = sc >= floor
                r, kk, sc = r[keep], kk[keep], sc[keep]
                ok = _top_either(sc, sc + ahead[r], 8 * beam)
                got = [(r[ok], kk[ok], sc[ok])]
        if not got:
            return np.zeros(0, np.int64), np.zeros(0, np.int64), np.zeros(0)
        r, kk, sc = (np.concatenate(x) for x in zip(*got, strict=True))
        ok = sc >= sc.max() - reach
        return r[ok], kk[ok], sc[ok]

    def _step(self, layer: _Layer, w: _Window, ahead=None) -> _Layer:
        s, c, point = self.s, w.used, w.end
        blank = point is not None and not len(point.facelets)
        beam = self.beam * (BLANK_BEAM if blank else 1)
        found, made = [], {}
        forward = self._fast_forward(layer, c, point)
        for h in np.unique(layer.holds):
            rows = np.flatnonzero(layer.holds == h)
            perm, nh = _compose(c.moves, int(h))
            made[int(h)] = (perm, nh)
            found.append(self._pairs(layer, w, rows, perm, nh, beam, forward))
        prow = np.concatenate([f[0] for f in found]).astype(np.int64)
        pcand = np.concatenate([f[1] for f in found]).astype(np.int64)
        score = np.concatenate([f[2] for f in found])
        if not len(score):
            return self._empty(layer)
        keep = np.flatnonzero(score >= score.max() - s.margin)
        if len(keep) > 8 * beam:
            guide = score[keep] + (0.0 if layer.ahead is None else layer.ahead[prow[keep]])
            keep = keep[_top_either(score[keep], guide, 4 * beam)]
        prow, pcand, score = prow[keep], pcand[keep], score[keep]
        states = np.empty((len(keep), 20), np.uint8)
        holds = np.empty(len(keep), np.int64)
        for h, (perm, nh) in made.items():
            sel = np.flatnonzero(layer.holds[prow] == h)
            if len(sel):
                p_ = perm[pcand[sel]].astype(np.int64)
                states[sel] = np.take_along_axis(p_, layer.states[prow[sel]].astype(np.int64), 1)
                holds[sel] = nh[pcand[sel]]
        last = c.last[pcand]
        ctx = np.where(last < NO_MOVE, last, layer.ctx[prow])
        stage = layer.stage[prow]
        weight = score - layer.alpha[prow]
        if s.prior == "cfop":  # how far the solve is: which move prior applies, which algorithms
            stage = np.maximum(stage_of(states, holds), stage).astype(np.int8)
            if self._judged(point):  # the cross is done by the pause that shows one
                late = np.where(stage_of(states, holds) == 0, -s.no_cross, 0.0)
                score, weight = score + late, weight + late
        if point is None:  # the end: solved, in any hold
            ok = (states == self.end).all(1)
            prow, pcand, score, weight = prow[ok], pcand[ok], score[ok], weight[ok]
            states, holds, ctx, stage = states[ok], holds[ok], ctx[ok], stage[ok]
            if not len(score):
                return self._empty(layer)
        key = _cube_key(states, holds)  # one state per cube and hold: the best way there
        order = np.lexsort((-score, key))
        ks = key[order]
        new_group = np.r_[True, ks[1:] != ks[:-1]]
        heads = order[new_group]
        group_id = np.empty(len(key), np.int64)
        group_id[order] = np.cumsum(new_group) - 1
        alpha = score[heads]
        sel = np.argsort(-alpha)
        sel = sel[alpha[sel] >= alpha[sel[0]] - s.margin]
        cut = -np.inf
        look = np.zeros(len(heads))
        if ahead is not None:
            keys, best = ahead
            k = _cube_key(states[heads], holds[heads])
            at = np.clip(np.searchsorted(keys, k), 0, len(keys) - 1)
            look = np.where(keys[at] == k, best[at], best.min() - s.margin)
        if len(sel) > beam:
            cut = float(alpha[sel[beam]])
            mine = sel[: beam // 2]  # the rest: the best by what lies ahead too
            more = sel[np.argsort(-(alpha[sel] + look[sel]), kind="stable")]
            more = more[~np.isin(more, mine)][: beam - len(mine)]
            sel = np.r_[mine, more]
            sel = sel[np.argsort(-alpha[sel])]
        remap = np.full(len(heads), -1)
        remap[sel] = np.arange(len(sel))
        child = remap[group_id]
        e = np.flatnonzero(child >= 0)
        back = np.searchsorted(e, heads[sel])
        hs = heads[sel]
        fit = best_fit = 0.0
        if point is not None and len(point.facelets):
            b = hs[0]
            cols = cfop.colours(states[b][None], self.unknown)[0]
            cols = cols[HELD_AT[holds[b]][point.facelets]]
            fit = float(point.fit(cols[None], holds[b : b + 1])[0])
            best_fit = point.best_fit()
        return _Layer(states[hs], holds[hs], ctx[hs], stage[hs], alpha[sel], back, prow[e],
                      child[e], pcand[e], weight[e], cut, fit, best_fit, look[sel],
                      self.unknown)  # fmt: skip

    @staticmethod
    def _empty(layer: _Layer) -> _Layer:
        none = np.zeros(0, np.int64)
        return _Layer(layer.states[:0], none, none, layer.stage[:0], np.zeros(0), none, none,
                      none, none, np.zeros(0), unknown=layer.unknown)  # fmt: skip

    # -- after the forward pass
    def snapshot(self) -> tuple:
        """What a finished pass leaves (``restore``)."""
        return (list(self.layers), getattr(self, "ahead", None),
                [(w.cands, w.width, w.used) for w in self.windows])  # fmt: skip

    def restore(self, snap: tuple) -> None:
        self.layers, self.ahead, kept = list(snap[0]), snap[1], snap[2]
        for w, (cands, width, used) in zip(self.windows, kept, strict=True):
            w.cands, w.width, w.used = cands, width, used

    def solved(self) -> bool:
        return len(self.layers) == len(self.windows) + 1 and len(self.layers[-1].alpha) > 0

    def backward(self) -> list[np.ndarray]:
        """Best score from each state to the solved end (-inf: no way there)."""
        beta = [np.full(len(x.alpha), -np.inf) for x in self.layers]
        beta[-1][:] = 0.0
        for j in range(len(self.layers) - 1, 0, -1):
            x = self.layers[j]
            through = x.weight + beta[j][x.child]
            np.maximum.at(beta[j - 1], x.parent, through)
        return beta

    def path(self, j: int, node: int, beta: list[np.ndarray] | None = None) -> list[tuple]:
        """Edges (layer, edge index) of the best path through state ``node`` at checkpoint
        ``j``: back to the start, and with ``beta`` on to the end."""
        out = []
        n = node
        for i in range(j, 0, -1):
            e = int(self.layers[i].back[n])
            out.append((i, e))
            n = int(self.layers[i].parent[e])
        out = out[::-1]
        if beta is not None:
            n = node
            for i in range(j + 1, len(self.layers)):
                x = self.layers[i]
                es = np.flatnonzero(x.parent == n)
                if not len(es):
                    break
                e = int(es[np.argmax(x.weight[es] + beta[i][x.child[es]])])
                out.append((i, e))
                n = int(x.child[e])
        return out

    def start_hold(self, edges: list[tuple]) -> int:
        if not edges:
            return int(np.argmax(self.layers[0].alpha))
        i, e = edges[0]
        return int(self.layers[0].holds[self.layers[i].parent[e]])

    def moves_of(self, edges: list[tuple]) -> list[tuple[int, float, float, int, int]]:
        """(move, start, end, window, position) of a path, in time order."""
        out = []
        for i, e in edges:
            w = self.windows[i - 1]
            ci = int(self.layers[i].cand[e])
            acts = w.used.acts[ci]
            for p, pos in enumerate(w.positions):
                got = [int(a) for a in acts[p] if a >= 0]
                if isinstance(pos, Slot):
                    out += [(m, pos.start, pos.end, i - 1, p) for m in got]
                else:
                    for k, m in enumerate(got):
                        t0, t1 = _gap_times(pos, k, len(got))
                        out.append((m, t0, t1, i - 1, p))
        return out


def _gap_times(gap: Gap, k: int, n: int) -> tuple[float, float]:
    """When the k-th of n moves missed in a gap happened."""
    lo, hi = gap.start, max(gap.end, gap.start)
    mid = lo + (hi - lo) * (k + 1) / (n + 1)
    return mid - 0.04, mid + 0.04


# ---- the result ------------------------------------------------------------------------------


@dataclass
class Change:
    """One healed move, or one heard move that was dropped."""

    kind: str  # "kept", "changed", "added" or "removed"
    move: str | None  # as healed (None when removed)
    heard: str | None  # as read (None when added)
    start: float
    end: float
    confidence: float  # 1: verified; otherwise the healing's confidence

    def to_dict(self) -> dict:
        return {k: getattr(self, k) for k in ("kind", "move", "heard", "start", "end")} | {
            "confidence": round(self.confidence, 3)
        }


@dataclass
class Healing:
    moves: list[TimedMove]  # the healed moves, solver's notation, with times
    confidence: float  # 0..1 that the whole sequence is right
    solves: bool  # the healed moves take the start state to solved
    note: str  # one line for the display
    changes: list[Change] = field(default_factory=list)
    certain_until: float | None = None  # time up to which the moves are trusted (not solved)
    hold: str | None = None  # how the cube was held at the start, as healing found it
    stats: dict = field(default_factory=dict)
    verified: bool = False  # passed every check of ``verify``: good enough to learn from
    verification: dict = field(default_factory=dict)
    rivals: list[Rival] = field(default_factory=list, repr=False)  # not stored with the record

    @property
    def trusted(self) -> bool:
        """Sure enough to show instead of the moves as heard."""
        return self.solves and (self.verified or self.confidence >= TRUST)

    @property
    def fixes(self) -> int:
        return sum(c.kind != "kept" for c in self.changes)

    @property
    def status(self) -> str:
        return "verified" if self.verified else ("unsure" if self.solves else "failed")

    def to_dict(self) -> dict:
        return {
            "version": VERSION,
            "confidence": round(self.confidence, 3),
            "solves": self.solves,
            "trusted": self.trusted,
            "verified": self.verified,
            "status": self.status,
            "note": self.note,
            "fixes": self.fixes,
            "certain_until": self.certain_until,
            "hold": self.hold,
            "changes": [c.to_dict() for c in self.changes],
            "verification": self.verification,
            "stats": self.stats,
        }


def canonical(moves) -> tuple[str, ...]:
    """A move sequence in one standard spelling: turns of one layer in a row joined (``U U`` is
    ``U2``, ``U U'`` nothing) and moves about one axis in a row, which commute, sorted."""
    seq = [m if isinstance(m, Move) else (m.move if isinstance(m, TimedMove) else Move.parse(m))
           for m in moves]  # fmt: skip
    while True:
        out: list[Move] = []
        run: list[Move] = []
        for m in [*seq, None]:
            if m is not None and run and _same_axis(run[0], m):
                run.append(m)
                continue
            if run:
                total: dict[str, int] = {}
                for r in run:
                    total[r.base] = (total.get(r.base, 0) + r.turns) % 4
                out += [Move(base, t) for base, t in sorted(total.items()) if t]
            run = [m] if m is not None else []
        if out == seq:
            return tuple(str(m) for m in out)
        seq = out


_TWIN = {"Rw": "L", "Lw": "R", "Uw": "D", "Dw": "U", "Fw": "B", "Bw": "F"}


def _strict(seq: list[Move]) -> list[Move]:
    """Moves about one axis in a row, which commute, in one order; nothing joined."""
    out, run = [], []
    for m in [*seq, None]:
        if m is not None and run and _same_axis(run[0], m):
            run.append(m)
            continue
        out += sorted(run, key=lambda x: (x.base, x.turns))
        run = [m] if m is not None else []
    return out


def spelling(path) -> tuple[str, ...]:
    """How a timed move list reads: quick flicks of one layer joined into a double as the
    reader writes them (``sequence.JOIN``), commuting moves in one order, and the end settled
    (``settled``: rotations after the last turn dropped, a last wide turn as its face twin).
    Two explanations are the same only if they read the same: ``D D`` is not ``D2``."""
    timed = [(MOVE_INDEX[m.move], m.start, m.end) if isinstance(m, TimedMove) else tuple(m[:3])
             for m in path]  # fmt: skip
    seq = _strict([MOVES[m] for m, *_ in _joined(timed)])
    while seq and (seq[-1].is_rotation or seq[-1].base in _TWIN):
        m = seq.pop()
        if m.base in _TWIN:
            seq = _strict([*seq, Move(_TWIN[m.base], m.turns)])
    return tuple(str(m) for m in seq)


def settled(moves) -> tuple[str, ...]:
    """``canonical``, and the same for sequences that differ only in how the solved cube ends
    up held: whole-cube rotations at the end dropped, and a wide turn at the end written as the
    face turn on the other side (``Dw'`` as ``U'``: the same but for a rotation)."""
    seq = [Move.parse(m) for m in canonical(moves)]
    while seq and (seq[-1].is_rotation or seq[-1].base in _TWIN):
        m = seq.pop()
        if m.base in _TWIN:
            seq.append(Move(_TWIN[m.base], m.turns))
            seq = [Move.parse(x) for x in canonical(seq)]
    return tuple(str(m) for m in seq)


def _joined(moves: list[tuple[int, float, float]]) -> list[tuple[int, float, float]]:
    """Two quarter turns of one layer in quick succession are one double, as the reader writes
    them (``sequence.JOIN``)."""
    out: list[tuple[int, float, float]] = []
    for m in moves:
        if out:
            a, b = MOVES[out[-1][0]], MOVES[m[0]]
            close = m[1] - out[-1][2] + 2 * SPREAD <= JOIN / FPS  # times carry SPREAD each side
            if a.base == b.base and close and a.turns == b.turns != 2:
                out[-1] = (MOVE_INDEX[Move(a.base, 2)], out[-1][1], m[2])
                continue
        out.append(m)
    return out


def _view(record: SolveRecord, trace: SolveTrace | None) -> SolverView:
    """How the camera saw the solve: as its video shows, else as the person set it."""
    return SolverView((trace.view if trace is not None else "") or record.view)


def _prepare(record: SolveRecord, trace: SolveTrace | None, s: Settings, target: str | None,
             seen: str | None = None):  # fmt: skip
    """What a search needs, or None when there is nothing to heal from."""
    if record.start_state is None or record.solved is False or not (record.moves or trace):
        return None
    try:
        from_facelets(record.start_state)
        end = HOME if target is None else from_facelets(target)
        unknown = None if seen is None else cfop.unknown_stickers(record.start_state, seen)
    except ValueError:
        return None
    traced = trace is not None and len(trace.probs) > 0
    view = _view(record, trace)
    if traced and s.calm:
        still = _quiet(trace, s)
        trace = replace(
            trace, sightings=[x for x, k in zip(trace.sightings, still, strict=True) if k]
        )
    mended = None
    if traced:
        slots = slots_from_trace(trace, view, s)
        seen_trace, slots = _untilted(trace, slots, s)
        s = replace(s, cross=cross_colour(seen_trace, slots, s))
        points = checkpoints(seen_trace, slots, s)
        times = (float(trace.times[0]), float(trace.times[-1]))
        first = slots[0].start if slots else times[1]
        mended = mended_start(record, points, first, s) if target is None and s.mend else None
        if mended is not None:  # scrambled otherwise than shown: start from what was seen
            record = replace(record, start_state=mended[0])
    else:  # moves as written down: misses leave no trace to tell them by
        s = replace(s, burst=s.moves_missed, pause=s.moves_missed)
        slots, points = slots_from_moves(record.moves, view, s), []
        times = (slots[0].start - 0.2, slots[-1].end + 0.2) if slots else (0.0, 0.0)
    search = _Search(record, slots, points, times, s, end, unknown)
    search.mended = mended[1] if mended is not None else None
    return search, traced


def _search(search: _Search, s: Settings, t0: float, progress=None) -> dict:
    """Runs the search, relisting stretches whose lists were too short, as time allows.
    ``progress``: as ``heal``'s."""
    passes, best = 0, None
    while True:
        passes += 1
        if progress is not None:
            search.progress = _pass_progress(progress, passes, s.passes)
        search.run()
        if search.solved():  # a wider pass can lose what a narrower one found: keep the best
            score = float(search.layers[-1].alpha.max())
            if best is None or score > best[0]:
                best = (score, search.snapshot())
        if passes >= s.passes or clock.perf_counter() - t0 > s.seconds:
            break
        wider = _too_short(search, s)
        if not wider:
            break
        if progress is not None:
            start = _pass_share(passes + 1, s.passes)[0]
            progress(start, f"pass {passes + 1} of {s.passes} · listing readings again")
        for w, width in wider:
            search.relist(w, width)
    if best is not None and (not search.solved() or float(search.layers[-1].alpha.max()) < best[0]):
        search.restore(best[1])
    return {"passes": passes}


def _pass_share(k: int, passes: int) -> tuple[float, float]:
    """Where search pass ``k`` (from 1) of at most ``passes`` starts in ``heal``'s progress, and
    its share of it. Earlier passes get more: later ones often do not run."""
    weights = [max(passes, k) - i for i in range(max(passes, k))]
    total = sum(weights)
    return SEARCHED * sum(weights[: k - 1]) / total, SEARCHED * weights[k - 1] / total


def _pass_progress(progress: Callable[[float, str], None], k: int, passes: int):
    """``_Search.progress`` for pass ``k``: half for the beam back from solved, half forward."""
    start, share = _pass_share(k, passes)

    def report(part: str, done: int, of: int) -> None:
        half, what = (0.0, "back from solved, ") if part == "back" else (0.5, "")
        fraction = start + share * (half + 0.5 * min(done / max(of, 1), 1.0))
        progress(fraction, f"pass {k} of {passes} · {what}stretch {done} of {of}")

    return report


def _too_short(search: _Search, s: Settings) -> list[tuple[_Window, int]]:
    """Stretches to list again, longer: where the answer came near the end of the list, or
    (with no answer) where the best state fitted its checkpoint badly. A half of a long stretch
    meets many states where nothing was seen, so its list grows less."""

    def longer(j: int, times: int) -> tuple[_Window, int]:
        w = search.windows[j]
        half = (w.end is not None and not len(w.end.facelets)) or (
            j > 0 and not len(search.windows[j - 1].end.facelets))  # fmt: skip
        return w, min(s.widest // (4 if half else 1), w.width * times)

    out = []
    if search.solved():
        node = int(np.argmax(search.layers[-1].alpha))
        for i, e in search.path(len(search.layers) - 1, node):
            w = search.windows[i - 1]
            rank = w.used.rank[int(search.layers[i].cand[e])]
            if np.isfinite(w.cands.cutoff) and rank < w.cands.cutoff + s.cover:
                out.append(longer(i - 1, 8))
    else:
        for j, layer in enumerate(search.layers[1:]):
            w = search.windows[j]
            poor = layer.best_fit - layer.fit > 3.0 or not len(layer.alpha)
            if poor and np.isfinite(w.cands.cutoff):
                out.append(longer(j, 8))
            if not len(layer.alpha):
                break
        if not out:  # nothing stood out: everything longer
            out = [longer(j, 4) for j, w in enumerate(search.windows)
                   if w.cands is not None and np.isfinite(w.cands.cutoff)]  # fmt: skip
    return [(w, n) for w, n in out if n > w.width]


def _checks(search: _Search, edges: list[tuple], s: Settings) -> dict:
    """Checkpoints a path passes and contradicts (firm stickers of another colour), how far each
    stretch's list reached beyond its reading, and whether states were dropped for room near it."""
    used = clear = stickers = bad = 0
    short, crowded, against = [], [], []
    worst_fit = 0.0
    need = s.cover
    node = None
    for i, e in edges:
        layer = search.layers[i]
        w = search.windows[i - 1]
        node = int(layer.child[e])
        ci = int(layer.cand[e])
        rank = w.used.rank[ci]
        if np.isfinite(w.cands.cutoff) and rank < w.cands.cutoff + need:
            short.append(i - 1)
        if layer.alpha[node] < layer.cut + need:
            crowded.append(i - 1)
        point = w.end
        if point is None or not len(point.facelets):
            continue
        used += 1
        hold = int(layer.holds[node])
        cols = layer.cols[node][HELD_AT[hold][point.facelets]]
        if point.clear:
            clear += 1
            stickers += int(point.firm.sum())
            if point.contradictions(cols) > 0:
                bad += 1
                against.append(round(point.time, 3))
        lack = point.best_fit() - float(point.fit(cols[None], np.array([hold]))[0])
        worst_fit = max(worst_fit, lack)
    return {"checkpoints": used, "clear": clear, "stickers": stickers, "contradictions": bad,
            "against": against, "short": short, "crowded": crowded,
            "worst_fit": round(worst_fit, 2)}  # fmt: skip


def _rivals(search: _Search, best: list[tuple], beta: list[np.ndarray], limit: float,
            most: int = 400) -> list[tuple[float, tuple[str, ...], list[tuple]]]:  # fmt: skip
    """The best paths spelled differently from ``best`` (``spelling``), by score: (score,
    spelling, edges), one per spelling, down to ``limit`` below the best."""
    total = float(search.layers[-1].alpha.max())
    on = set(best)
    mine = spelling(search.moves_of(best))
    found: dict[tuple, tuple] = {mine: (total, best)}
    pool = []
    for i in range(1, len(search.layers)):
        x = search.layers[i]
        through = search.layers[i - 1].alpha[x.parent] + x.weight + beta[i][x.child]
        ok = np.flatnonzero(through >= total - limit)
        pool += [(float(through[e]), i, int(e)) for e in ok if (i, int(e)) not in on]
    pool.sort(reverse=True)
    for score, i, e in pool[:most]:
        x = search.layers[i]
        edges = search.path(i - 1, int(x.parent[e])) + [(i, e)]
        edges += search.path(i, int(x.child[e]), beta)[i:] if i < len(search.layers) - 1 else []
        moves = spelling(search.moves_of(edges))
        if moves not in found:
            found[moves] = (score, edges)
    return sorted(((v[0], k, v[1]) for k, v in found.items() if k != mine), key=lambda r: -r[0])


def _parts(search: _Search, edges: list[tuple]) -> tuple[float, float]:
    """What a path's score is made of: (the reading of its stretches, the checkpoints' fit to
    its states). The rest is the move prior and the start hold's."""
    read = colour = 0.0
    for i, e in edges:
        w, layer = search.windows[i - 1], search.layers[i]
        read += float(w.used.read[int(layer.cand[e])])
        point = w.end
        if point is None or not len(point.facelets):
            continue
        node = int(layer.child[e])
        hold = int(layer.holds[node])
        cols = layer.cols[node][HELD_AT[hold][point.facelets]]
        colour += float(point.fit(cols[None], np.array([hold]))[0])
    return read, colour


@dataclass
class Rival:
    """Another explanation of the solve than the answer, and how much worse it is (nats)."""

    behind: float  # in the search's score
    colour: float  # of it, what the checkpoints' colours say
    read: float  # of it, the reading of the stretches (the rest: the move prior)
    apart: bool  # the cube went otherwise (another state at some checkpoint), not just spelled so
    spelling: tuple[str, ...]
    edges: list = field(default_factory=list, repr=False)

    def odds(self, s: Settings) -> float:
        """Calibrated log-odds of the answer over this explanation: the reading and the prior
        count ``trace_scale`` times, the colours ``colour_scale`` times (``Settings``)."""
        return s.trace_scale * (self.behind - self.colour) + s.colour_scale * self.colour


def _unsure(search: _Search, best: list[tuple], others: list[tuple[list[tuple], float]],
            limit: float) -> list[tuple[float, float]]:  # fmt: skip
    """Time spans of the stretches whose moves are in doubt: where the other explanations that
    read them otherwise (``others``: edges and calibrated odds), together, have more than
    ``limit`` chance against the answer."""
    mine = dict(best)
    doubt: dict[int, float] = {}
    for es, odds in others:
        for i, e in es:
            if int(search.layers[i].cand[e]) != int(search.layers[i].cand[mine[i]]):
                doubt[i] = doubt.get(i, 0.0) + math.exp(-odds)
    spans = set()
    for i, d in doubt.items():
        if d > limit:
            w = search.windows[i - 1]
            spans.add((w.positions[0].start, w.positions[-1].end))
    out: list[list[float]] = []
    for a, b in sorted(spans):
        if out and a <= out[-1][1] + 1e-9:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return [tuple(x) for x in out]


def _note(verified: bool, confidence: float, fixes: int, solves: bool) -> str:
    if not solves:
        return "could not be matched to a solved cube"
    what = "as heard" if fixes == 0 else f"after {fixes} fix{'es' if fixes != 1 else ''}"
    return f"solved {what}, " + ("verified" if verified else f"{confidence:.0%} sure, unverified")


def heal(
    record: SolveRecord,
    trace: SolveTrace | None = None,
    settings: Settings | None = None,
    target: str | None = None,
    seen: str | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> Healing | None:
    """The most likely moves that take the start state to solved, with how sure that is and
    whether it is verified. None when there is nothing to heal from: no start state, or the
    cube did not end solved.

    ``target``: another end than solved, as scanned (54 letters, centres U R F D L B in their
    places; any hold), e.g. where a drill of known moves ends. ``seen``: the start state with
    ``?`` for stickers nobody saw (``record.start_state`` is then one completion of it, e.g. a
    drill's): their colours count neither for nor against any explanation.

    ``progress(fraction, text)``, when given, is told now and then how far healing has got: 0 to
    1, never back, with a short text ("pass 2 of 3 · stretch 41 of 96"), which starts with
    "verifying" once the search is over."""
    s = settings or Settings()
    t0 = clock.perf_counter()
    if progress is not None:
        progress(0.0, "preparing")
    got = _prepare(record, trace, s, target, seen)
    if got is None:
        return None
    search, traced = got
    stats = {"slots": len(search.slots), "heard": len(record.moves),
             "sightings": len(trace.sightings) if traced else 0,
             "checkpoints": len(search.points), "stretches": len(search.windows)}  # fmt: skip
    stats |= _search(search, s, t0, progress)
    if not search.solved():
        if traced and s.fallback is not None and s.colour_weight == 1.0:
            w, g = s.fallback
            again = None if progress is None else (  # in what is left of the progress
                lambda f, text: progress(SEARCHED + (1 - SEARCHED) * f,
                                         f"{text} (colours trusted less)"))  # fmt: skip
            soft = heal(record, trace, replace(s, colour_weight=w, garbage=g, fallback=None),
                        target, seen, again)  # fmt: skip
            if soft is not None and soft.solves:
                soft.verified, soft.confidence = False, min(soft.confidence, 0.5)
                soft.verification["fallback"] = True
                soft.note = (
                    _note(False, soft.confidence, soft.fixes, True) + " (colours trusted less)"
                )
                soft.stats["seconds"] = round(clock.perf_counter() - t0, 2)
                return soft
        return _unsolved(search, record, stats, t0)
    if progress is not None:
        progress(SEARCHED, "verifying")
    beta = search.backward()
    node = int(np.argmax(search.layers[-1].alpha))
    edges = search.path(len(search.layers) - 1, node)
    path = search.moves_of(edges)
    total = float(search.layers[-1].alpha[node])
    found = _rivals(search, edges, beta, s.rival_window)
    # Rivals that track the cube otherwise (another state at some checkpoint) make the answer
    # wrong: together, by calibrated odds, they must be unlikely. Rivals with the same states
    # everywhere spell the moves of some stretch otherwise (M' or R' Rw, U U' or nothing): their
    # stretches are unsure when close.
    nodes = {i: int(search.layers[i].child[e]) for i, e in edges}
    nodes[0] = int(search.layers[1].parent[edges[0][1]]) if edges else 0
    # where states can be told apart: the start, checkpoints whose colours were read, the end
    # (where a long stretch was cut with nothing seen, other states are other spellings)
    ends = [w.end for w in search.windows]
    observed = {0} | {i for i in nodes if i and (ends[i - 1] is None or len(ends[i - 1].facelets))}
    read, colour = _parts(search, edges)
    rivals = []
    for v, sp, es in found:
        seen_at = {i: int(search.layers[i].child[e]) for i, e in es}
        seen_at[0] = int(search.layers[1].parent[es[0][1]]) if es else 0
        apart = any(seen_at[i] != nodes.get(i) for i in seen_at if i in observed)
        r, c = _parts(search, es)
        rivals.append(Rival(total - v, colour - c, read - r, apart, sp, es))
    other = [x for x in rivals if x.apart]
    odds = np.array([x.odds(s) for x in other])
    risk = float(np.exp(-odds).sum()) if len(odds) else 0.0
    margin = float(odds.min()) if len(odds) else math.inf
    share = 1 / (1 + sum(math.exp(-x.behind) for x in rivals))
    unsure = _unsure(search, edges, [(x.edges, x.odds(s)) for x in rivals], s.risk)
    checks = _checks(search, edges, s)
    verified = bool(
        traced and risk <= s.risk and checks["contradictions"] == 0
        and not checks["short"] and not checks["crowded"] and checks["clear"] > 0
    )  # fmt: skip
    sure = 1 / (1 + risk)
    confidence = 1.0 if verified else sure * (0.5 if checks["contradictions"] else 1.0)
    changes = _changes(search, path, confidence)
    moves = [TimedMove(MOVES[m], a, b) for m, a, b in _joined([p[:3] for p in path])]
    fixes = sum(c.kind != "kept" for c in changes)
    in_doubt = sum(any(a <= m.start <= b for a, b in unsure) for m in moves)
    first = min(other, key=lambda x: x.odds(s)) if other else None
    spelt = [x for x in rivals if not x.apart]
    verification = {"solves": True, "margin": round(min(margin, 999.0), 2),
                    "risk": float(f"{risk:.3g}"),
                    "runner_up": " ".join(first.spelling) if first else None,
                    "spelling_margin": round(min(x.odds(s) for x in spelt), 2) if spelt else None,
                    "unsure": [[round(a, 3), round(b, 3)] for a, b in unsure],
                    "unsure_moves": in_doubt, "share": round(share, 4),
                    "certain": round(1 - in_doubt / max(len(moves), 1), 3),
                    "mended": search.mended,
                    "rivals": [[round(x.behind, 2), round(x.colour, 2), round(x.read, 2)]
                               for x in sorted(other, key=lambda x: x.odds(s))[:20]],
                    **checks}  # fmt: skip
    stats |= {"score": round(total, 2), "rivals": len(rivals),
              "rewritten": round(fixes / max(len(moves), 1), 3),
              "seconds": round(clock.perf_counter() - t0, 2)}  # fmt: skip
    hold = str(HOLDS[search.start_hold(edges)])
    note = _note(verified, confidence, fixes, True)
    if traced and trace.stickers == "pose":
        stats["explained"] = round(explained(record, trace, moves, hold), 3)
    if search.mended:
        note += f"; scrambled otherwise than shown ({search.mended})"
    return Healing(moves, float(confidence), True, note, changes, None, hold, stats, verified,
                   verification, rivals)  # fmt: skip


def explained(record: SolveRecord, trace: SolveTrace, moves: list[TimedMove],
              hold: Hold | str | None) -> float:  # fmt: skip
    """The share of the solve's still pictures (``trace.sightings`` read through the cube's pose)
    whose every sticker the moves account for: some hold of the cube as it is then, or a move
    earlier or later (their times are rough), shows them all. Says which of two answers fits the
    video better where both are unsure: ``confidence`` only weighs an answer against its rivals."""
    hold = Hold.parse(hold) if isinstance(hold, str) else hold or Hold()
    state = hold.orient(record.start_state)
    states = [state]
    for m in moves:
        state = apply_move(state, m.move)
        states.append(state)
    # (moves + 1, 24, 54): the colours of each state in every hold
    colours = np.array([[FACES.index(c) for c in x] for x in states])[:, _every_hold()]
    middle = np.array([(m.start + m.end) / 2 for m in moves])
    first = moves[0].start if moves else -math.inf
    last = moves[-1].end if moves else math.inf
    right = []
    for x in trace.sightings:
        if x.facelets is None or not first < x.time < last:
            continue
        at = np.flatnonzero(np.isfinite(x.facelets[:, 0]))
        done = int(np.searchsorted(middle, x.time, "right"))
        near = colours[max(done - 1, 0) : done + 2][:, :, at]
        right.append(bool((near == x.facelets[at].argmax(1)).all(2).any()))
    return float(np.mean(right)) if right else 0.0


@cache
def _every_hold() -> np.ndarray:
    """(24, 54): for each way to hold a cube, which facelet comes to each place."""
    plain = "".join(chr(256 + i) for i in range(54))
    turned = [apply_sequence(apply_sequence(plain, a), b)
              for a in ("", "x", "x2", "x'", "z", "z'") for b in ("", "y", "y2", "y'")]  # fmt: skip
    return np.array([[ord(c) - 256 for c in x] for x in turned])


def _unsolved(search: _Search, record: SolveRecord, stats: dict, t0: float) -> Healing:
    """No solved cube in reach: the moves as heard, and how far the search kept up."""
    stats["seconds"] = round(clock.perf_counter() - t0, 2)
    reached = len(search.layers) - 1  # stretches the search got through with some state left
    points = [w.end for w in search.windows[:reached] if w.end is not None]
    until = points[-1].time if points and reached < len(search.windows) else None
    heard = list(record.moves)
    changes = [Change("kept", str(m.move), str(m.move), m.start, m.end, 0.0) for m in heard]
    note = "could not be matched to a solved cube"
    if until is not None and heard:
        note = f"not matched to a solved cube; the first {until - heard[0].start:.1f} s fit"
    stats["reached"] = f"{reached}/{len(search.windows)}"
    return Healing(heard, 0.0, False, note, changes, until, None, stats, False,
                   {"solves": False, "reached": stats["reached"]})  # fmt: skip


def _changes(search: _Search, path: list[tuple], confidence: float) -> list[Change]:
    """Each heard move kept, changed or removed, and each move added, in time order."""
    taken: dict[tuple[int, int], list[int]] = {}
    for m, _, _, w, p in path:
        taken.setdefault((w, p), []).append(m)
    out = []
    for wi, w in enumerate(search.windows):
        for p, pos in enumerate(w.positions):
            got = taken.get((wi, p), [])
            if isinstance(pos, Slot):
                heard = None if pos.heard is None else str(MOVES[pos.heard])
                if got:
                    kind = "added" if heard is None else ("kept" if got[0] == pos.heard
                                                          else "changed")  # fmt: skip
                    out.append(Change(kind, str(MOVES[got[0]]), heard, pos.start, pos.end,
                                      confidence))  # fmt: skip
                elif heard is not None:
                    out.append(Change("removed", None, heard, pos.start, pos.end, confidence))
            else:
                for k, m in enumerate(got):
                    t0, t1 = _gap_times(pos, k, len(got))
                    out.append(Change("added", str(MOVES[m]), None, t0, t1, confidence))
    return out


def verify(
    record: SolveRecord,
    trace: SolveTrace | None,
    moves: list[TimedMove],
    settings: Settings | None = None,
    target: str | None = None,
    seen: str | None = None,
) -> dict:
    """The checks of a heal for any move list: does it end solved, which clear checkpoints does
    it contradict (replayed by time), and is it the answer healing verifies (then with healing's
    margin over the best other explanation). ``verified`` when all hold."""
    s = settings or Settings()
    healing = heal(record, trace, s, target, seen)
    out = {"moves": len(moves), "verified": False}
    if healing is None:
        return out | {"solves": bool(record.solves(moves)), "note": "nothing to reconstruct from"}
    hold = record.hold_for(moves) or (Hold.parse(healing.hold) if healing.hold else Hold())
    held = hold.orient(record.start_state)
    end = apply_sequence(held, [m.move for m in moves])
    out["solves"] = is_solved(end) if target is None else Hold.of(end).orient(target) == end
    if trace is not None and len(trace.probs):
        points = [p for p in checkpoints(trace, slots_from_trace(trace, _view(record, trace), s),
                                         s) if p.clear]  # fmt: skip
        known = apply_sequence(seen, hold.rotations) if seen is not None else None
        bad, state, k = 0, held, 0
        timed = sorted(moves, key=lambda m: m.start)
        for p in points:
            while k < len(timed) and (timed[k].start + timed[k].end) / 2 < p.time:
                state, k = apply_move(state, timed[k].move), k + 1
                known = apply_move(known, timed[k - 1].move) if known is not None else None
            cols = np.array([FACES.index(c) for c in state])
            if known is not None:
                cols[np.array([c == "?" for c in known])] = cfop.UNKNOWN
            bad += p.contradictions(cols[p.facelets]) > 0
        out["contradictions"], out["clear"] = bad, len(points)
    same = healing.solves and spelling(moves) == spelling(healing.moves)
    out |= {"same_as_healing": same, "healing": healing.verification, "note": healing.note}
    if same:
        out |= {k: healing.verification.get(k) for k in ("margin", "risk", "runner_up",
                                                         "unsure")}  # fmt: skip
        out["verified"] = healing.verified
    else:
        out["margin"] = None
        out["better"] = " ".join(spelling(healing.moves)) if healing.solves else None
    return out


# ---- the solver's own last-layer algorithms ---------------------------------------------------

_TOP_TURNS = {"U", "y", "Dw"}  # turns of the top, or of the cube about it (Dw: U and y')


def last_layer_parts(record: SolveRecord, moves: list, hold: Hold | str | None = None,
                     ) -> list[tuple[str, str]]:  # fmt: skip
    """The last layer of a move list that solves the record: ("OLL", moves) from where the first
    two layers are done to where the top is oriented, ("PLL", moves) from there to solved, each
    without the turns of the top at its ends (empty parts are left out). Nothing when the moves
    do not solve the record or no stage is found."""
    hold = Hold.parse(hold) if isinstance(hold, str) else (hold or record.hold)
    if record.start_state is None or hold is None or not moves:
        return []
    seq = [m.move if isinstance(m, TimedMove) else Move.parse(str(m)) for m in moves]
    states, holds = from_facelets(record.start_state)[None], np.array([HOLD_INDEX[hold]])
    stage = [int(stage_of(states, holds)[0])]
    for m in seq:
        states, holds = cfop.turn(states, holds, np.array([MOVE_INDEX[m]]))
        stage.append(int(stage_of(states, holds)[0]))
    if stage[-1] < cfop.DONE:
        return []
    done = len(stage) - 1
    while done > 0 and stage[done - 1] >= cfop.DONE:  # from here on solved but for the top
        done -= 1
    oll = next((i for i, x in enumerate(stage) if x >= cfop.OLL_DONE), done)
    # each algorithm starts at the last state before it that had the stage before
    f2l = max((i for i in range(oll) if stage[i] >= cfop.PAIRS[-1]), default=oll)
    pll = max((i for i in range(done) if stage[i] >= cfop.OLL_DONE), default=done)
    out = []
    for name, a, b in (("OLL", f2l, oll), ("PLL", pll, done)):
        part = seq[a:b]
        while part and part[0].base in _TOP_TURNS:
            part = part[1:]
        while part and part[-1].base in _TOP_TURNS:
            part = part[:-1]
        if len(part) >= 3:
            out.append((name, cfop._tidy(" ".join(str(m) for m in part))))  # noqa: SLF001
    return out


def _known_algorithms() -> set[str]:
    return {cfop._tidy(a) for t in (cfop.OLL, cfop.PLL) for algs in t.values() for a in algs}  # noqa: SLF001


def learn_algorithms(solves: list[tuple[SolveRecord, list, str | None, bool]],
                     least: int = 2) -> dict:  # fmt: skip
    """The solver's own last-layer algorithms, from their healed solves: (record, healed moves,
    start hold, verified) each. An algorithm is the moves of a last-layer stage (``last_layer_
    parts``); it is learned when ``least`` solves healed apart used it (a mistake of healing does
    not come out the same twice, nor as a working algorithm), or one verified solve did. Learned
    ones in the tables are the versions this solver uses (the move prior favours them); the rest
    are new to healing (offered whole, as the tables' are). Nobody labels anything: the stages
    are found from the cube's states."""
    seen: dict[str, dict] = {}
    known = _known_algorithms()
    for record, moves, hold, verified in solves:
        for stage, alg in last_layer_parts(record, moves, hold):
            d = seen.setdefault(alg, {"stage": stage, "solves": 0, "verified": 0,
                                      "table": alg in known})  # fmt: skip
            d["solves"] += 1
            d["verified"] += int(bool(verified))
    learned = sorted(a for a, d in seen.items() if d["solves"] >= least or d["verified"])
    return {"learned": learned, "new": [a for a in learned if not seen[a]["table"]],
            "candidates": seen}  # fmt: skip


def learned_algorithms(folder) -> tuple[str, ...]:
    """The algorithms ``learn_algorithms`` found for the solves in ``folder``
    (``<folder>/algorithms.json``, written by ``scripts/heal_solve.py --learn``); none if absent."""
    import json
    from pathlib import Path

    path = Path(folder) / "algorithms.json"
    try:
        found = json.loads(path.read_text()).get("learned", [])
        return tuple(a for a in found if parse_sequence(a))
    except (OSError, ValueError, AttributeError):
        return ()
