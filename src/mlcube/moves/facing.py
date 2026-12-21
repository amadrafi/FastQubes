"""How the cube is held, from its colours: a ``Sighting`` now and then, the hold at the start of a
solve, and corrections to the moves that carry the centres.

Notation is relative to the solver, so the moves of a solve mean nothing for the scanned state
until it is known which centre was on top and which faced the solver (``mlcube.moves.hold``).
Nothing else knows that: whole-cube rotations read from motion are mostly wrong.

What one sampled frame gives (``FacingTracker.update``):

1. The face the camera sees best, found from its dark inner junctions as in
   ``detection.face_reader`` (the search is reused; colours come from a 36 px warp, which is
   what makes it cheap: about 1.5 ms), and its 9 colours.
2. A second face. The detector's box holds the whole cube, so how far it reaches past each edge
   of the face is how much of the next face shows there; that strip is read as 3x3 cells. In
   the desk's ``overhead`` view it is the B side below the top, mostly under the fingers.
3. Which face is which. The camera sees mostly U (``overhead``) or, with the cube tilted towards
   it for a B turn, mostly B (``facing``): a hidden state that changes rarely. Each reading cell
   is a 3D facelet position in camera axes, which ``SolverView`` turns into a facelet of the held
   cube, so the code is the same for every view.
4. Evidence about the 24 holds: the centre colours of both faces (up; front from its opposite),
   and before the first move the start state, whose stickers identify all 24 holds even when only
   the top is seen. Colours are judged with a lighting gain per face (a side face is about 0.7 as
   bright as the top), with skin as a colour that says nothing, and with an outlier floor, so
   that the log-probabilities stay honest: healing multiplies them.

``reconcile`` fits the hold through a solve: a Viterbi over the 24 holds that may insert a
missed rotation, drop an invented one, turn one the other way or read a face turn as a wide
one, where the colours keep disagreeing with the moves for long enough.

``top_fit`` says how many stickers of the top as read each hold of a state gets wrong: an absolute
fit, which can say that no hold fits (the timer's scramble check, ``mlcube.web.check``).

Measured on the 2026-12-16 drills (``scripts/evaluate_facing.py``; tuning / test clips): the
colour on top is right in 99% / 96% of sightings, the whole hold in 82% / 79% (the front needs
the B side, mostly under the fingers), the top's stickers 98% / 95%, the start hold in 23/23 and
10/11 clips; certainty is honest (0.9-0.98: 97-99% right). ``reconcile`` turns 6 of 18 test
rotations read right into 11 and leaves the tuning clips' moves as they were. The tilted view is
told reliably only when B is clearly the face seen best (Bp_00), not at 45 degrees (B_00).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import cache
from typing import NamedTuple

import cv2
import numpy as np

from mlcube.detection.cube import CubeDetection
from mlcube.detection.face_reader import FaceReader, ReaderConfig
from mlcube.moves.hold import HOLDS, Hold, Sighting
from mlcube.moves.notation import Move
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import SolverView
from mlcube.state.cube import _LOOKUP, FACES

# Sticker colours (OpenCV LAB) on the 2026-12-16 desk clips, in FACES order for the western
# scheme (white U, red R, green F, yellow D, orange L, blue B): the default without a scan.
DEFAULT_PALETTE = np.array(
    [[199, 129, 138], [104, 188, 163], [168, 79, 156],
     [204, 126, 187], [145, 175, 175], [111, 126, 89]], float,
)  # fmt: skip
SKIN = np.array([135.0, 145.0, 142.0])  # hands at the desk: bright varies, hue does not
SKIN_SD = np.array([25.0, 5.0, 5.0])

_WARP = 36  # side of the small rectified face (px): 12 per cell
_CELL = _WARP // 3
_PAD = 3  # px trimmed from each side of a cell before sampling
_CELL_STD_MAX = 16.0  # LAB std of a cell above this: a seam, a finger or glare
_MIN_L = 40.0  # mean L of a cell below this: a gap or a shadow
# A view and the one with the cube tilted 90 degrees about camera x (B or U towards the camera).
_TILTED = {"overhead": "facing", "facing": "overhead"}
# How likely the solver's face beyond an edge is to show, at a desk: F is towards the solver.
_SHOWS = {"U": 1.0, "B": 1.0, "R": 0.12, "L": 0.12, "F": 0.01, "D": 0.01}


@dataclass(frozen=True)
class ColourModel:
    """How a face's cells are judged: Gaussian colours (LAB, L weighted ``l_weight``) under a
    lighting gain with prior ``gain`` +- ``gain_sd``; skin is a seventh colour that tells
    nothing; ``outlier`` of every cell is anything at all. Fitted on the tuning drills."""

    sigma: float
    gain: float
    gain_sd: float
    skin: float
    outlier: float
    l_weight: float = 0.6


MAIN = ColourModel(sigma=8.0, gain=0.97, gain_sd=0.13, skin=0.05, outlier=0.02)
SIDE = ColourModel(sigma=12.0, gain=0.72, gain_sd=0.15, skin=0.3, outlier=0.03)
_GAINS = np.linspace(0.5, 1.15, 14)


def colour_logp(
    lab: np.ndarray, good: np.ndarray, palette: np.ndarray, model: ColourModel
) -> np.ndarray:
    """(n, 6) log-probability of each colour (FACES order) for the n cells of one face. The
    face's lighting gain is shared by its cells and summed out; unclear cells are uniform."""
    lab, good = np.asarray(lab, float), np.asarray(good, bool)
    g = _GAINS[:, None, None]
    pal = palette[None]
    lit = np.concatenate([pal[..., :1] * g, 128 + (pal[..., 1:] - 128) * g], -1)  # (G, 6, 3)
    d = lab[None, :, None, :] - lit[:, None]
    w = np.array([model.l_weight, 1.0, 1.0])
    ll = -((d * w) ** 2).sum(-1) / (2 * model.sigma**2) - math.log(6) + math.log(1 - model.skin)
    # Skin, normalised like the colours (same LAB volume scale) so the two compete fairly.
    sk = ((lab - SKIN) / SKIN_SD) ** 2
    norm = 3 * math.log(model.sigma) - np.log(SKIN_SD).sum() + math.log(model.l_weight)
    ls = -0.5 * sk.sum(1) + math.log(model.skin) + norm
    al = np.concatenate([ll, np.broadcast_to(ls[None, :, None], (len(_GAINS), len(lab), 1))], 2)
    top = al.max(2, keepdims=True)
    lik = np.exp(al - top)
    cell = np.log(lik.sum(2)) + top[..., 0]  # (G, n): log p(cell | gain)
    post = -0.5 * ((_GAINS - model.gain) / model.gain_sd) ** 2 + (cell * good).sum(1)
    post = np.exp(post - post.max())
    p = np.einsum("g,gnc->nc", post / post.sum(), lik / lik.sum(2, keepdims=True))
    skin = p[:, 6:]
    p = (1 - skin) * p[:, :6] / np.maximum(p[:, :6].sum(1, keepdims=True), 1e-12) + skin / 6
    p = (1 - model.outlier) * p + model.outlier / 6
    p[~good] = 1 / 6
    return np.log(p)


# ------------------------------------------------------------------ what one frame shows
@dataclass
class Look:
    """What one frame showed: the main face, the face beyond one of its edges, and geometry.

    ``main_lab``/``side_lab``: (9, 3) LAB per cell. Main cells are row-major in camera-aligned
    axes (image right, image down). Side cells: row 0 along the shared edge, then away from the
    main face; columns along +camera x (top and bottom edges) or +y (left and right edges).
    ``edge``: the edge of the main face the side face is beyond: 0 top, 1 right, 2 bottom,
    3 left; -1 if too little of it shows. ``depth``: how far the box reaches past each edge
    (``extents``) or past ``edge``, as a share of the face's size across: a cube turned by t from
    the camera shows tan(t) of the next face, so above 1 the side face is the squarer one."""

    corners: np.ndarray  # (4, 2) main face TL, TR, BR, BL in the frame
    main_lab: np.ndarray
    main_good: np.ndarray
    edge: int = -1
    side_lab: np.ndarray | None = None
    side_good: np.ndarray | None = None
    side_quad: np.ndarray | None = None  # (4, 2): the shared edge, then the far edge
    depth: float = 0.0
    extents: np.ndarray = field(default_factory=lambda: np.zeros(4))


class _LeanReader(FaceReader):
    """``FaceReader``'s junction search with a cheaper check of each candidate: a 36 px warp and
    cell means instead of a 300 px warp and cell medians (5 ms -> 1.5 ms a frame)."""

    def _best(self, roi, quads, source):
        best, best_score = None, 0.0
        for corners, score in quads:
            lab, std = _sample(roi, corners)
            good = std < _CELL_STD_MAX
            if good.sum() < 6 or not good[4] or np.median(std) > 12:
                continue
            if np.median(lab[good, 0]) < _MIN_L:
                continue
            score *= float(np.exp(-np.minimum(std, 30).mean() / self.cfg.uniformity))
            if score > best_score:
                best, best_score = corners, score
        return None if best is None else (best, source)


def _sample(
    image: np.ndarray, quad: np.ndarray, ring: bool = True
) -> tuple[np.ndarray, np.ndarray]:
    """(9, 3) mean LAB and (9,) std per cell of the 3x3 grid in ``quad`` (TL, TR, BR, BL).
    ``ring``: sample the centre cell around its middle (the logo on the centre cap)."""
    dst = np.float32([[0, 0], [_WARP, 0], [_WARP, _WARP], [0, _WARP]])
    m = cv2.getPerspectiveTransform(np.asarray(quad, np.float32), dst)
    face = cv2.warpPerspective(image, m, (_WARP, _WARP), flags=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(face, cv2.COLOR_BGR2LAB).astype(np.float32)
    cells = lab.reshape(3, _CELL, 3, _CELL, 3)[:, _PAD:-_PAD, :, _PAD:-_PAD]
    cells = cells.transpose(0, 2, 1, 3, 4).reshape(9, -1, 3)
    mean, std = cells.mean(1), cells.std(1).mean(1)
    if not ring:
        return mean, std
    c = lab[_CELL : 2 * _CELL, _CELL : 2 * _CELL]
    ring = np.concatenate([c[1:3, 3:-3].reshape(-1, 3), c[-3:-1, 3:-3].reshape(-1, 3),
                           c[3:-3, 1:3].reshape(-1, 3), c[3:-3, -3:-1].reshape(-1, 3)])  # fmt: skip
    mean[4], std[4] = ring.mean(0), ring.std(0).mean()
    return mean, std


def _side_order() -> list[np.ndarray]:
    """Per edge, which warped strip cell is each side cell (``Look``'s order). The strip's
    columns run clockwise along the edge: +x on top, +y on the right, -x below, -y on the left."""
    g = np.arange(9).reshape(3, 3)
    return [g.ravel(), g.ravel(), g[:, ::-1].ravel(), g[:, ::-1].ravel()]


_SIDE_ORDER = _side_order()


def look(
    frame: np.ndarray,
    cube: CubeDetection,
    reader: FaceReader,
    min_depth: float = 0.12,
    parallel: bool = False,
) -> Look | None:
    """The main face and, if enough of it shows, the face beyond its most visible edge.

    The strip of that face reaches from the shared edge to the box. By default each end of the
    edge goes out square to it as far as the box; with the cube turned in the picture the far
    end then takes in the hands beyond the face. ``parallel``: the strip is the shared edge moved
    straight towards the box by as much as the box reaches past the face, a band of even depth
    (the face's own sides run about that way from an overhead camera)."""
    found = reader._find(frame, cube)  # noqa: SLF001 (the search is reused as it is)
    if found is None:
        return None
    q = found[0].astype(np.float32)  # TL, TR, BR, BL
    lab, std = _sample(frame, q)
    out = Look(q, lab, (std < _CELL_STD_MAX) & (lab[:, 0] > _MIN_L))
    x1, y1, x2, y2 = (float(v) for v in cube.box)
    sides = np.linalg.norm(q - np.roll(q, -1, 0), axis=1)  # top, right, bottom, left
    across = np.roll((sides + np.roll(sides, 2)) / 2, -1)  # size across each edge
    reach = np.array([min(q[0, 1], q[1, 1]) - y1, x2 - max(q[1, 0], q[2, 0]),
                      y2 - max(q[2, 1], q[3, 1]), min(q[0, 0], q[3, 0]) - x1])  # fmt: skip
    out.extents = reach / np.maximum(across, 1.0)
    edge = int(np.argmax(out.extents))
    out.depth = float(max(out.extents[edge], 0.0))
    if out.depth < min_depth:
        return out
    p, r = q[edge], q[(edge + 1) % 4]  # the shared edge, clockwise
    e = (r - p) / max(float(np.linalg.norm(r - p)), 1e-6)
    n = np.array([e[1], -e[0]])  # outward: the face is on the right of a clockwise edge
    axis, limit = [(1, y1), (0, x2), (1, y2), (0, x1)][edge]
    if parallel:
        step = np.zeros(2, np.float32)
        step[axis] = reach[edge] * (1 if edge in (1, 2) else -1)
        far = [r + step, p + step]
    else:
        far = [v + n * max((limit - v[axis]) / n[axis], 0.0) if abs(n[axis]) > 0.3 else v
               for v in (r, p)]  # fmt: skip
    quad = np.float32([p, r, far[0], far[1]])
    side, side_std = _sample(frame, quad, ring=False)  # a strip: the ring would hit seams
    order = _SIDE_ORDER[edge]
    out.edge, out.side_quad, out.side_lab = edge, quad, side[order]
    out.side_good = ((side_std < _CELL_STD_MAX) & (side[:, 0] > _MIN_L))[order]
    return out


@cache
def _cells(view: SolverView) -> np.ndarray:
    """(5, 9) held facelet index of each reading cell when the camera sees the cube as ``view``
    says: row 0 the main face, rows 1-4 the faces beyond its top, right, bottom and left edge
    (cell order as in ``Look``)."""
    C = view.matrix  # p_camera = C @ p_solver
    out = np.zeros((5, 9), int)
    for k in range(9):
        r, c = divmod(k, 3)
        u, v, d = c - 1, r - 1, r - 1  # d: depth away from the camera, for the side faces
        faces = [((u, v, -1), (0, 0, -1)), ((u, -1, d), (0, -1, 0)), ((1, u, d), (1, 0, 0)),
                 ((u, 1, d), (0, 1, 0)), ((-1, u, d), (-1, 0, 0))]  # fmt: skip
        for f, (pos, normal) in enumerate(faces):
            ps, ns = C.T @ np.array(pos), C.T @ np.array(normal)
            out[f, k] = _LOOKUP[(tuple(int(x) for x in ps), tuple(int(x) for x in ns))]
    return out


@cache
def _colour_of() -> np.ndarray:
    """(24, 6): index in FACES of the centre colour each hold puts on each held side."""
    return np.array([[FACES.index(h.face(side)) for side in FACES] for h in HOLDS])


@cache
def _holds_of(state: str) -> np.ndarray:
    """(24, 54) colour index of every held facelet of ``state`` (scan frame) under each hold;
    6 where the state has '?' (not known)."""
    return np.array([[FACES.find(c) % 7 for c in h.orient(state)] for h in HOLDS])


class TopFit(NamedTuple):
    """How well a top face as read fits a state, in each of ``HOLDS`` (``top_fit``)."""

    wrong: np.ndarray  # (24,) stickers read surely in another colour than the hold puts there
    logl: np.ndarray  # (24,) log-probability of the hold's colours over the 9 facelets
    sure: int  # stickers read surely (of 9)


def top_fit(up_logp: np.ndarray, state: str, sure: float = 0.8) -> TopFit:
    """An absolute fit of a top face as read (``Sighting.up_logp``) to ``state`` (scan frame,
    '?' unknown) held each of the 24 ways. Unlike a sighting's ``hold_logp``, which is normalised
    over the holds, it can say that no hold fits: every ``wrong`` 2 or more. Stickers whose
    colour is below ``sure`` probability, and unknown ones in ``state``, count in no hold."""
    logp = np.asarray(up_logp, float)
    expect = _holds_of(state)[:, :9]  # (24, 9) colour index, 6 = unknown
    is_sure = logp.max(1) > math.log(sure)
    seen = logp.argmax(1)
    wrong = ((expect != seen) & (expect < 6) & is_sure).sum(1)
    padded = np.pad(logp, ((0, 0), (0, 1)), constant_values=math.log(1 / 6))
    logl = padded[np.arange(9), expect].sum(1)
    return TopFit(wrong, logl, int(is_sure.sum()))


def _normalise(logp: np.ndarray) -> np.ndarray:
    top = logp.max()
    return logp - top - math.log(np.exp(logp - top).sum())


# ------------------------------------------------------------------ the tracker
class FacingTracker:
    """Sightings of how the cube is held, from a few frames a second.

    ``start_state``: the scanned state (scan frame; None: unknown). ``view``: the camera
    placement moves are read with. ``palette``: (6, 3) OpenCV LAB sticker colour per face letter
    (FACES order) measured during the scan; None: ``DEFAULT_PALETTE``. ``rate``: sightings a
    second at most; frames in between cost nothing.

    ``tilted`` is the probability that the camera sees the cube in the tilted view (``facing``
    for ``overhead``) right now; ``view_now`` the view that applies."""

    FLOOR = 0.02  # share of each sighting that is anything at all
    # ``facelets``: pixels a row of the side strip must be tall to be reported, from the shared
    # edge out; rows beyond are not. On the training drills rows 0 / 1 so reported were 88% /
    # 77% right and as sure as they were right; shorter rows, and row 2, said less than nothing.
    ROW_PX = (10.0, 15.0)
    # ... and only the side cells read at least this sure: on the one real timed solve, side cells
    # read 0.5-0.9 sure were right half the time (the fingers), the surer ones 97%.
    SIDE_SURE = 0.9

    def __init__(
        self,
        start_state: str | None = None,
        view: SolverView | None = None,
        palette: np.ndarray | None = None,
        rate: float = 12.0,
        tilt_prior: float = 0.15,
        switch: float = 0.1,
        facelets: bool = False,
    ):
        self.view = view or SolverView("overhead")
        self.facelets = facelets
        self.start_state = start_state
        self.palette = DEFAULT_PALETTE if palette is None else np.asarray(palette, float)
        self.period = 1.0 / rate
        self.views = (self.view,)
        if self.view.name in _TILTED and self.view.axes == SolverView(self.view.name).axes:
            self.views = (self.view, SolverView(_TILTED[self.view.name]))
        self.tilt_prior, self.switch = tilt_prior, switch
        self.reader = _LeanReader(ReaderConfig(verify=3, edges_fallback=False, max_spots=12))
        self.reset()

    def reset(self) -> None:
        self.sightings: list[Sighting] = []
        self.last: Look | None = None
        self.tilted = 0.0  # P(the tilted view applies now)
        self._next = -math.inf
        self._t = np.array([1 - self.tilt_prior, self.tilt_prior])[: len(self.views)]
        self._t /= self._t.sum()
        self._belief = np.full(24, 1 / 24)  # filtered hold, used only to tell U from B
        self._fresh = self.start_state is not None  # no move seen yet
        self._fresh_hold: int | None = None
        self._strikes = 0  # sightings in a row with stickers the start state disagrees with
        self._fresh_until = -math.inf  # time of the last sighting judged by the start state

    # ---------------------------------------------------------------- per frame
    def update(
        self, frame: np.ndarray, cube: CubeDetection | None, timestamp: float
    ) -> Sighting | None:
        """A sighting at most ``rate`` times a second, when a face can be read; else None.
        About 1.5 ms on a sampled 1080p frame (4.6 ms the worst seen on the drills), nothing on
        the others."""
        if cube is None or timestamp < self._next:
            return None
        self._next = timestamp + self.period
        seen = look(frame, cube, self.reader)
        self.last = seen
        if seen is None:
            return None
        sighting = self.judge(seen, timestamp)
        self.sightings.append(sighting)
        return sighting

    def judge(self, seen: Look, timestamp: float) -> Sighting:
        """Evidence about the hold from one ``Look`` (``update`` without the image work)."""
        lm = colour_logp(seen.main_lab, seen.main_good, self.palette, MAIN)
        ls = None
        if seen.edge >= 0:
            ls = colour_logp(seen.side_lab, seen.side_good, self.palette, SIDE)
        colour = _colour_of()
        centre = np.zeros((len(self.views), 24))  # log p(centres | hold, view)
        geometry = np.zeros(len(self.views))
        for v, view in enumerate(self.views):
            cells = _cells(view)
            centre[v] = lm[4, colour[:, cells[0][4] // 9]]
            if ls is not None:
                beyond = cells[1 + seen.edge][4] // 9
                centre[v] += ls[4, colour[:, beyond]]
                geometry[v] = math.log(_SHOWS[FACES[beyond]])
            elif v > 0:  # nothing beside the face: the camera looks square at it, so it is
                geometry[v] = math.log(0.1)  # rarely the tilted view's face
            geometry[v] += math.log(_SHOWS[FACES[cells[0][4] // 9]])
        # The tilt: rarely changes, says which face is which; colours need a hold to say it.
        prior = (1 - self.switch) * self._t + self.switch / len(self._t)
        # Recent holds only hint: a wide move or rotation changes the hold in a moment.
        hint = 0.5 * self._belief + 0.5 / 24
        marg = np.log(np.exp(centre - centre.max()) @ hint) + centre.max()
        post = np.log(prior) + geometry + marg
        self._t = np.exp(post - post.max())
        self._t /= self._t.sum()
        logl = self._mix(centre)
        start = self._start_evidence(seen, lm, ls)
        if start is not None:
            logl, self._fresh_until = start, float(timestamp)
        hold = _normalise(np.log((1 - self.FLOOR) * np.exp(_normalise(logl)) + self.FLOOR / 24))
        self._belief = 0.8 * self._belief + 0.2 / 24
        self._belief *= np.exp(hold - hold.max())
        self._belief /= self._belief.sum()
        self.tilted = self._tilted(seen)
        every = self._facelets(seen, lm, ls) if self.facelets else None
        return Sighting(float(timestamp), hold, self._up(seen, lm, ls), every)

    def _mix(self, per_view: np.ndarray) -> np.ndarray:
        top = per_view.max()
        return np.log(self._t @ np.exp(per_view - top)) + top

    def _start_evidence(self, seen: Look, lm, ls) -> np.ndarray | None:
        """Before the first move every visible sticker of the start state names the hold. A
        layer has turned once the top no longer matches the start state in any hold, or once
        the best hold changes (a U turn looks like a y from above): from then on only centres
        count."""
        if not self._fresh:
            return None
        states = _holds_of(self.start_state)
        unknown = math.log(1 / 6)
        lm7 = np.pad(lm, ((0, 0), (0, 1)), constant_values=unknown)
        ls7 = None if ls is None else np.pad(ls, ((0, 0), (0, 1)), constant_values=unknown)
        per_view = np.zeros((len(self.views), 24))
        for v, view in enumerate(self.views):
            cells = _cells(view)
            per_view[v] = lm7[np.arange(9), states[:, cells[0]]].sum(1)
            if ls7 is not None:
                per_view[v] += ls7[np.arange(9), states[:, cells[1 + seen.edge]]].sum(1)
        logl = self._mix(per_view)
        best = int(np.argmax(logl))
        # Clear main-face cells that the start state, held the best way, disagrees with.
        v = int(np.argmax(per_view[:, best]))
        expect = states[best, _cells(self.views[v])[0]]
        sure = seen.main_good & (lm.max(1) > math.log(0.8)) & (expect < 6)
        wrong = int((lm.argmax(1)[sure] != expect[sure]).sum())
        self._strikes = self._strikes + 1 if wrong >= 2 else 0
        changed = self._fresh_hold is not None and best != self._fresh_hold
        if wrong >= 3 or self._strikes >= 2 or (changed and np.exp(_normalise(logl)[best]) > 0.9):
            self._fresh = False
            return None
        if self._fresh_hold is None and np.exp(_normalise(logl)[best]) > 0.9:
            self._fresh_hold = best
        return logl

    def _up(self, seen: Look, lm, ls) -> np.ndarray | None:
        """The top's 9 facelets (Kociemba U order as held), from the view that is most likely.
        Faces are read only when each cell is one colour, so a layer turning across the face is
        mostly refused; the top layer itself, caught turning, reads as it was below 45 degrees
        and as it will be past them."""
        v = int(np.argmax(self._t))
        if self._t[v] < 0.75:
            return None
        cells = _cells(self.views[v])
        up = np.full((9, 6), math.log(1 / 6))
        n = 0
        for idx, logp, good in (
            (cells[0], lm, seen.main_good),
            (None if ls is None else cells[1 + seen.edge], ls, seen.side_good),
        ):
            if idx is None:
                continue
            for k in np.flatnonzero(idx < 9):
                up[idx[k]] = logp[k]
                n += int(good[k])
        return up if n >= 5 else None

    def _facelets(self, seen: Look, lm, ls) -> np.ndarray | None:
        """Every sticker read clearly (``Sighting.facelets``), from the view that is most likely;
        None when the view is unsure. The main face's clear cells, and of the strip beyond its
        edge the rows tall enough in the picture (``ROW_PX``), cells read surely (``SIDE_SURE``):
        the far row is under the fingers at a desk, and a row a few pixels tall is read from its
        neighbours."""
        v = int(np.argmax(self._t))
        if self._t[v] < 0.75:
            return None
        cells = _cells(self.views[v])
        out = np.full((54, 6), np.nan)
        out[cells[0][seen.main_good]] = lm[seen.main_good]
        if ls is not None:
            q = seen.corners
            row = seen.depth * float(np.linalg.norm(q - np.roll(q, -1, 0), axis=1).mean()) / 3
            rows = np.arange(9) // 3
            tall = np.array([row >= self.ROW_PX[r] if r < len(self.ROW_PX) else False
                             for r in rows])  # fmt: skip
            good = seen.side_good & tall & (ls.max(1) >= math.log(self.SIDE_SURE))
            out[cells[1 + seen.edge][good]] = ls[good]
        return out if np.isfinite(out[:, 0]).any() else None

    def _tilted(self, seen: Look) -> float:
        """P(the camera sees the tilted view's main face most squarely): the main face if it is
        squarer than the face beyond its edge (depth below 1), else that face."""
        if len(self.views) == 1:
            return 0.0
        squarer = 1 / (1 + math.exp(-6 * math.log(max(seen.depth, 1e-3))))  # P(side squarer)
        p = 0.0
        for v, view in enumerate(self.views):
            cells = _cells(view)
            main = cells[0][4] // 9
            side = cells[1 + seen.edge][4] // 9 if seen.edge >= 0 else main
            tilted = _cells(self.views[1])[0][4] // 9
            p += self._t[v] * ((1 - squarer) * (main == tilted) + squarer * (side == tilted))
        return float(p)

    @property
    def view_now(self) -> SolverView:
        """The camera view moves should be named in now (``tilted`` above 0.5: the other)."""
        return self.views[1] if len(self.views) > 1 and self.tilted > 0.5 else self.view

    # ---------------------------------------------------------------- the start of a solve
    def start_hold(self, before: float | None = None) -> tuple[Hold, float] | None:
        """The most likely hold just before the first move and its probability; None if nothing
        was seen. ``before``: when the first move started (the solve's first ``TimedMove``), if
        known; else the hold the start state was last recognised in (or the first sightings)."""
        use = [s for s in self.sightings if before is None or s.time < before - 0.05]
        fresh = [s for s in use if s.time <= self._fresh_until]
        use = fresh or use
        if not use:
            return None
        # Sightings of one still moment are not independent: count them as about three.
        logl = sum(s.hold_logp for s in use[-12:]) * min(1.0, 3 / len(use[-12:]))
        p = np.exp(_normalise(logl))
        best = int(np.argmax(p))
        return HOLDS[best], float(p[best])


# ------------------------------------------------------------------ fitting the moves
_ROTATIONS = tuple(Move(b, k) for b in "xyz" for k in (1, 2, 3))


@cache
def _routes() -> tuple[np.ndarray, dict[tuple[int, int], tuple[Move, ...]]]:
    """Fewest rotations between any two holds: (24, 24) counts and the rotations themselves."""
    count = np.full((24, 24), 9)
    route: dict[tuple[int, int], tuple[Move, ...]] = {}
    for a, h in enumerate(HOLDS):
        count[a, a], route[(a, a)] = 0, ()
        for r in _ROTATIONS:
            b = HOLDS.index(h.turned(r))
            if count[a, b] > 1:
                count[a, b], route[(a, b)] = 1, (r,)
        for r in _ROTATIONS:
            for s in _ROTATIONS:
                b = HOLDS.index(h.turned(r).turned(s))
                if count[a, b] > 2:
                    count[a, b], route[(a, b)] = 2, (r, s)
    return count, route


def _carries(move: Move) -> bool:
    return move.is_rotation or move.is_slice or move.is_wide


def _options(move: Move, turn: float, drop: float, wide: float) -> list[tuple[Move | None, float]]:
    """What a read move may really have been, with the cost of each correction (nats)."""
    out: list[tuple[Move | None, float]] = [(move, 0.0)]
    if _carries(move):
        out.append((None, drop))  # invented
        out += [(Move(move.base, k), turn) for k in (1, 2, 3) if k != move.turns]
    if move.base in "RLUDFB":  # a wide turn read as one layer
        out.append((Move(move.base + "w", move.turns), wide))
    elif move.is_wide:
        out.append((Move(move.base[0], move.turns), wide))
    return out


def reconcile(
    moves: list[TimedMove],
    sightings: list[Sighting],
    start: Hold,
    insert: float = 10.0,
    drop: float = 6.0,
    turn: float = 8.0,
    wide: float = 9.0,
    weight: float = 0.5,
    floor: float = 0.05,
    guard: float = 0.15,
) -> list[TimedMove]:
    """``moves`` corrected where the colours keep saying the cube is held otherwise.

    A Viterbi over the 24 holds through moves and sightings in time order. A move may be kept,
    dropped (rotations, slices and wide moves only), turned another amount or way, or read as
    the wide move of its face (and back); a rotation may be inserted between any two events.
    Each correction costs nats (``insert`` per rotation, and so on); a sighting adds ``weight``
    times its log-probability of each hold, mixed with ``floor`` of nothing in particular, as
    sightings close in time are not independent. Sightings during a move that carries the
    centres, or within ``guard`` seconds of it (read moves are marked about where they happen,
    not exactly), are left out. With no sighting that disagrees, the moves come back unchanged."""
    moves = sorted(moves, key=lambda m: m.start)
    events: list[tuple[float, int, object]] = [(m.start, 1, m) for m in moves]
    for s in sightings:
        if not any(_carries(m.move) and m.start - guard <= s.time <= m.end + guard for m in moves):
            events.append((s.time, 0, s))
    events.sort(key=lambda e: (e[0], e[1]))
    count, route = _routes()
    step_cost = count * insert  # (24, 24): rotations needed between two holds
    score = np.full(24, -np.inf)
    score[HOLDS.index(start)] = 0.0
    trail: list[tuple[np.ndarray, np.ndarray, list | None]] = []  # per event: back, pick
    turned = {h: {} for h in range(24)}
    for _, kind, item in events:
        if kind == 0:  # a sighting: maybe a rotation was missed, then the evidence
            cand = score[:, None] - step_cost
            back = np.argmax(cand, 0)
            p = np.exp(item.hold_logp)
            score = cand[back, np.arange(24)] + weight * np.log((1 - floor) * p + floor / 24)
            trail.append((back, np.zeros(24, int), None))
            continue
        opts = _options(item.move, turn, drop, wide)
        new = np.full(24, -np.inf)
        back, pick = np.zeros(24, int), np.zeros(24, int)
        for a in np.flatnonzero(np.isfinite(score)):
            for k, (m, cost) in enumerate(opts):
                key = (k, str(m))
                if key not in turned[a]:
                    turned[a][key] = a if m is None else HOLDS.index(HOLDS[a].turned(m))
                b = turned[a][key]
                if score[a] - cost > new[b]:
                    new[b], back[b], pick[b] = score[a] - cost, a, k
        score = new
        trail.append((back, pick, opts))
    # Back through the events: which hold before each, and the corrections.
    h = int(np.argmax(score))
    plan: list[tuple[object, int, int, int]] = []  # (item, option, hold before, hold after)
    for (back, pick, _), (_, _, item) in zip(reversed(trail), reversed(events), strict=True):
        before = int(back[h])
        plan.append((item, int(pick[h]), before, h))
        h = before
    plan.reverse()
    out: list[TimedMove] = []
    last_end = moves[0].start - 0.5 if moves else 0.0
    for item, k, before, after in plan:
        if isinstance(item, TimedMove):
            m = _options(item.move, turn, drop, wide)[k][0]
            if m is not None:
                out.append(item if m == item.move else TimedMove(m, item.start, item.end))
            last_end = max(last_end, item.end)
            continue
        if before != after:  # a rotation missed before this sighting
            t1 = item.time - 0.02
            t0 = max(last_end, t1 - 0.3)
            rot = route[(before, after)]
            share = (t1 - t0) / len(rot)
            out += [TimedMove(r, t0 + i * share, t0 + (i + 1) * share) for i, r in enumerate(rot)]
            last_end = t1
    return sorted(out, key=lambda m: m.start)
