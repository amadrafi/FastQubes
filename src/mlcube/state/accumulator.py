"""Free-form scan: face readings from any frames -> the cube's most likely legal state.

The user turns the cube around in front of the camera in any order and at any in-plane
rotation. Each frame that shows a face gives a ``FaceReading`` (9 cell colours as seen in the
image). The accumulator works out which face each reading belongs to (from the centre colour),
aligns repeated readings of a face, resolves each face's in-plane rotation from piece
constraints, and keeps the most likely legal state (``mlcube.state.inference.infer_state``).
``done`` turns true by itself once the state is certain enough, which ends the scan.

How (cheap steps run on every ``add``, the solve only when the evidence changed):

1. Grouping. A reading joins the face group whose centre colour is close and whose 9 cells
   match under one of 4 in-plane rotations (at most ``max_bad_cells`` disagreeing). Anything
   else starts a new group, so a face caught mid-turn or a misdetected quad ends up in a small
   group of its own instead of polluting a real face. Each group keeps its raw readings,
   aligned to its first reading's frame; per cell, the median of the good readings picks the
   inliers and their mean is the consensus.
2. Naming. Groups are matched to faces by centre colour with a Hungarian assignment against
   the scheme's nominal colours after removing a global offset (lighting, white balance), so
   only relative colours matter; better-supported groups win ties.
3. Solve. With six named faces, every combination of in-plane rotations (4^6) and of the
   confusable centre pairs (red/orange, white/yellow swapped or not) is scored at once from
   piece constraints: does each corner / edge slot hold a real piece with the right
   chirality, and is each piece used once. ``infer_state`` runs on the best few; the gap to
   the best *different* state (or to the proxy score of the best one not run) is the margin.
   If the pieces force a red/orange or white/yellow swap the centre colours disagree with,
   the scan does not finish: that is also what a mirrored image looks like (``mirrored``).
4. Done when every face has enough consistent readings over a short time span, every facelet
   was observed enough (a few may be inferred when the rest of their piece is solid), the
   margin is large, ``infer_state`` corrected nothing beyond a confusable-colour near-tie, and
   the state held over the last readings. ``done`` then latches: later readings are still
   named, but the state no longer changes until ``reset``.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from mlcube.state.cube import FACES
from mlcube.state.inference import (
    CENTRES,
    CORNER_COLORS,
    CORNER_FACELETS,
    EDGE_COLORS,
    EDGE_FACELETS,
    colour_logp,
    estimate_refs,
    legal_state,
)

# Nominal OpenCV LAB (0..255) of sticker colours. Only used relative to each other: a global
# offset is fitted first, and the confusable pairs are settled by piece constraints.
COLOUR_LAB = {
    "white": (235, 128, 130),
    "yellow": (220, 118, 195),
    "red": (125, 178, 160),
    "orange": (165, 162, 185),
    "green": (145, 88, 160),
    "blue": (90, 145, 80),
}
WESTERN = {"U": "white", "R": "red", "F": "green", "D": "yellow", "L": "orange", "B": "blue"}
CONFUSABLE = (("white", "yellow"), ("red", "orange"))

_GRID = np.arange(9).reshape(3, 3)
# ROT[k]: ``cells[ROT[k]]`` is a row-major face turned k quarter turns clockwise as seen.
ROT = np.array([np.rot90(_GRID, -k).ravel() for k in range(4)])
MIRROR = _GRID[:, ::-1].ravel()
_LAB_W = np.array([0.5, 1.0, 1.0])  # lightness changes most with viewing angle: weigh it less
_GREY = (128, 128, 128)

# Piece tables for the vectorised rotation search (same conventions as ``infer_state``:
# facelet ``fl[(o + k) % n]`` has colour ``cols[k]``).
_CF, _EF = np.array(CORNER_FACELETS), np.array(EDGE_FACELETS)
_CT = np.array([[c[(j - o) % 3] for j in range(3)] for c in CORNER_COLORS for o in range(3)])
_ET = np.array([[c[(j - o) % 2] for j in range(2)] for c in EDGE_COLORS for o in range(2)])
_CP, _EP = np.repeat(np.arange(8), 3), np.repeat(np.arange(12), 2)
_ALL_ROT = np.array(list(itertools.product(range(4), repeat=6)))  # (4096, 6)
_CR, _ER = _ALL_ROT[:, _CF // 9], _ALL_ROT[:, _EF // 9]  # each slot's face rotations
# flat index into the (4, 4, 4, 8) corner and (4, 4, 12) edge tables, per combination and slot
_CFLAT = ((_CR[..., 0] * 4 + _CR[..., 1]) * 4 + _CR[..., 2]) * 8 + np.arange(8)
_EFLAT = (_ER[..., 0] * 4 + _ER[..., 1]) * 12 + np.arange(12)
_POPCOUNT = np.array([bin(i).count("1") for i in range(1 << 12)])
_MATES = np.full((54, 2), -1)
for _piece in CORNER_FACELETS + EDGE_FACELETS:
    for _i in _piece:
        _m = [j for j in _piece if j != _i]
        _MATES[_i, : len(_m)] = _m


@dataclass
class FaceReading:
    """One face as seen in one frame."""

    lab: np.ndarray  # (9, 3) OpenCV LAB (0..255) per cell, row-major as seen (TL..BR)
    good: np.ndarray  # (9,) bool: cells clear enough to trust (``FaceSample.good``)
    timestamp: float  # seconds
    corners: np.ndarray | None = None  # (4, 2) TL, TR, BR, BL image quad (for overlays only)
    bgr: np.ndarray | None = None  # (9, 3) display colour per cell


@dataclass
class ScanProgress:
    """Everything a live overlay needs to draw the reconstruction so far."""

    face_readings: dict[str, int]  # face letter (URFDLB) -> readings accepted for it
    facelet_bgr: np.ndarray  # (54, 3) uint8 display colour per facelet, Kociemba order
    facelet_seen: np.ndarray  # (54,) bool: observed (not just inferred)
    facelet_confidence: np.ndarray  # (54,) float 0..1 in the facelet's current colour
    oriented: bool  # every face's in-plane rotation is resolved
    state: str | None  # most likely legal state so far; None until every face has a reading
    done: bool  # scan finished: ``state`` is certain enough to use
    message: str  # one-line hint for the user, e.g. "show the orange face"


@dataclass(frozen=True)
class ScanSettings:
    """Tuning knobs. Colour distances are OpenCV LAB with L weighted by 0.5."""

    # grouping
    centre_tol: float = 20.0  # centre colour distance for a reading to join a face group
    cell_tol: float = 28.0  # a cell further than this from the consensus disagrees
    max_bad_cells: int = 1  # disagreeing cells tolerated in one reading (a finger, glare)
    min_good_cells: int = 5  # readings with fewer trusted cells are rejected
    min_support: int = 2  # readings before a group can be named as a face
    history: int = 150  # most recent readings kept per group
    # naming
    support_weight: float = 6.0  # colour-distance units per log(reading count)
    colour_gate: float = 70.0  # a group this far from a face's colour can't be that face
    colour_sigma: float = 15.0  # how far centres may stray from nominal, for the label prior
    max_colour_conflict: float = 3.0  # label-prior cost of a swap the pieces force, to finish
    # solve
    resolve_every: int = 6  # accepted readings between solves when nothing changed
    n_infer: int = 6  # rotation / label candidates checked with ``infer_state``
    duplicate_cost: float = 3.0  # proxy penalty per piece used twice
    # done
    min_readings: int = 6  # consistent readings per face
    min_span: float = 0.2  # seconds between a face's first and last consistent reading
    min_cell_obs: int = 3  # observations for a facelet to count as seen
    max_filled: int = 2  # facelets that may be inferred (their piece-mates must be seen)
    # Log-likelihood gap to the next different state. In ``colour_logp``'s model a red/orange
    # or white/yellow misread costs ~1.3, any other ~4.6: 2.5 asks the runner-up to need at
    # least two more confusable misreads, or one implausible one.
    min_margin: float = 2.5
    max_corrected: int = 2  # facelets ``infer_state`` may override ...
    max_correction_cost: float = 1.8  # ... if each was a near-tie (a confusable-colour mix-up)
    stable_readings: int = 12  # accepted readings the state must hold for


def _wdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.sqrt((((a - b) * _LAB_W) ** 2).sum(-1))


def _join(words: list[str]) -> str:
    return words[0] if len(words) == 1 else ", ".join(words[:-1]) + " and " + words[-1]


class _Group:
    """Readings of one physical face, aligned to the frame of its first reading."""

    def __init__(self, gid: int, cap: int) -> None:
        self.id = gid
        self.raw = np.zeros((cap, 9, 3))
        self.raw_good = np.zeros((cap, 9), bool)
        self.raw_bgr = np.zeros((cap, 9, 3))
        self.has_bgr = np.zeros(cap, bool)
        self.t = np.zeros(cap)
        self.k = np.zeros(cap, int)  # quarter turns that align each reading to the group frame
        self.ok = np.zeros(cap, bool)  # reading agrees with the consensus
        self.n = 0  # readings stored
        self.total = 0  # readings ever accepted
        self.mean = np.zeros((9, 3))  # consensus LAB per cell
        self.obs = np.zeros(9, int)  # inlier observations per cell
        self.frac = np.zeros(9)  # share of good observations that agree
        self.bgr = np.zeros((9, 3))  # display colour per cell
        self.rot = 0  # quarter turns from the group frame to Kociemba orientation
        self.sig: tuple | None = None  # discrete evidence at the last solve

    def add(self, lab, good, bgr, t: float, k: int) -> None:
        if self.n == len(self.t):  # full: drop the oldest
            for a in (self.raw, self.raw_good, self.raw_bgr, self.has_bgr, self.t, self.k):
                a[:-1] = a[1:].copy()
            self.n -= 1
        i = self.n
        self.raw[i], self.raw_good[i], self.t[i], self.k[i] = lab, good, t, k
        self.has_bgr[i] = bgr is not None
        if bgr is not None:
            self.raw_bgr[i] = bgr
        self.n += 1
        self.total += 1

    @property
    def consistent(self) -> int:
        """Accepted readings that agree with the consensus (dropped history counts as good)."""
        return self.total - self.n + int(self.ok[: self.n].sum())

    @property
    def span(self) -> float:
        t = self.t[: self.n][self.ok[: self.n]]
        return float(t.max() - t.min()) if len(t) else 0.0

    def update(self, s: ScanSettings) -> None:
        """Robust consensus: per-cell median of good readings picks inliers; mean of inliers."""
        n = self.n
        idx = ROT[self.k[:n]]
        lab = np.take_along_axis(self.raw[:n], idx[..., None], 1)
        good = np.take_along_axis(self.raw_good[:n], idx, 1)
        x = np.where(good[..., None], lab, np.nan)
        x[0, ~good.any(0)] = 0.0  # no all-NaN slices
        med = np.nanmedian(x, axis=0)
        agree = good & (_wdist(lab, med) < s.cell_tol)
        ok = (good & ~agree).sum(1) <= s.max_bad_cells
        if not ok.any():  # nothing consistent yet: trust the median
            ok[:] = True
        inl = agree & ok[:, None]
        obs = inl.sum(0)
        w = inl[..., None]
        self.mean = np.where(obs[:, None] > 0, (lab * w).sum(0) / np.maximum(obs, 1)[:, None], med)
        self.obs = obs
        self.frac = obs / np.maximum((good & ok[:, None]).sum(0), 1)
        self.ok[:n] = ok
        wb = w & self.has_bgr[:n, None, None]
        nb = wb.sum(0)
        bgr = np.take_along_axis(self.raw_bgr[:n], idx[..., None], 1)
        conv = cv2.cvtColor(np.clip(self.mean, 0, 255).astype(np.uint8)[:, None], cv2.COLOR_LAB2BGR)
        self.bgr = np.where(nb > 0, (bgr * wb).sum(0) / np.maximum(nb, 1), conv[:, 0])

    def realign(self, s: ScanSettings) -> None:
        """Re-pick every reading's rotation against the current consensus."""
        n = self.n
        lab, good = self.raw[:n][:, ROT], self.raw_good[:n][:, ROT]  # (n, 4, 9, ...)
        d = _wdist(lab, self.mean)
        valid = good & (self.obs > 0)
        nbad = (valid & (d > s.cell_tol)).sum(-1)
        mean = (d * valid).sum(-1) / np.maximum(valid.sum(-1), 1)
        self.k[:n] = np.argmin(nbad * 1000.0 + mean, axis=1)
        self.update(s)


@dataclass
class _Solution:
    labels: tuple[int, ...]  # slot (URFDLB) -> group id
    res: dict  # infer_state output
    margin: float  # log-likelihood gap to the next different state
    rival_face: int | None  # slot where that state differs most, if it was checked exactly
    colour_conflict: float  # colour-prior cost of the chosen naming over the colours' choice
    swapped: list[int]  # slots whose naming the pieces swapped against the colours
    lp: np.ndarray  # (54, 6) colour log-probabilities, Kociemba order
    obs: np.ndarray  # (54,) inlier observations


def _rotation_scores(lp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Piece score of all 4^6 in-plane rotation combinations at once.

    ``lp`` is (6 faces, 9 cells in each group's frame, 6 colours). Returns, per combination,
    the sum over the 20 piece slots of the best (piece, orientation) log-likelihood, an upper
    bound on what ``infer_state`` can reach, and how many pieces that uses twice.
    """
    lpf = lp[:, ROT].transpose(1, 0, 2, 3).reshape(4, 54, 6)  # [rot, facelet, colour]
    c = [lpf[:, _CF[:, k]][:, :, _CT[:, k]] for k in range(3)]  # (4, 8, 24) each
    tc = c[0][:, None, None] + c[1][None, :, None] + c[2][None, None, :]  # (4, 4, 4, 8, 24)
    e = [lpf[:, _EF[:, k]][:, :, _ET[:, k]] for k in range(2)]  # (4, 12, 24) each
    te = e[0][:, None] + e[1][None, :]  # (4, 4, 12, 24)
    total = tc.max(-1).ravel()[_CFLAT].sum(1) + te.max(-1).ravel()[_EFLAT].sum(1)
    used_c = np.bitwise_or.reduce((1 << _CP[tc.argmax(-1)]).ravel()[_CFLAT], axis=1)
    used_e = np.bitwise_or.reduce((1 << _EP[te.argmax(-1)]).ravel()[_EFLAT], axis=1)
    return total, 20 - _POPCOUNT[used_c] - _POPCOUNT[used_e]


def _distinct_rotations(lp: np.ndarray, seen: np.ndarray) -> np.ndarray:
    """(4096,) bool: rotation combinations whose facelet colours differ from all earlier ones
    (a uniform or symmetric face looks the same at several rotations)."""
    am = np.where(seen, lp.argmax(-1), -1)[:, ROT]  # (6, 4, 9)
    same = (am[:, :, None] == am[:, None, :]).all(-1)  # (6, 4, 4): rotations q, r look alike
    first = ~np.tril(same, -1).any(-1)  # r is the first rotation with its look
    return first[np.arange(6), _ALL_ROT].all(1)


class ScanAccumulator:
    """Turns a stream of face readings into the cube's most likely legal state.

    ``scheme`` maps face letters to colour names in ``COLOUR_LAB`` (default Western).
    ``mirrored``: set when readings come from a horizontally flipped image.
    """

    def __init__(
        self,
        scheme: dict[str, str] | None = None,
        settings: ScanSettings | None = None,
        mirrored: bool = False,
    ) -> None:
        self.scheme = dict(scheme or WESTERN)
        self.settings = settings or ScanSettings()
        self.mirrored = mirrored
        self._nominal = np.array([COLOUR_LAB[self.scheme[f]] for f in FACES], float)
        face_of = {c: i for i, c in enumerate(self.scheme[f] for f in FACES)}
        swaps = []
        for a, b in CONFUSABLE:
            if a in face_of and b in face_of:
                p = np.arange(6)
                p[[face_of[a], face_of[b]]] = face_of[b], face_of[a]
                swaps.append(p)
        # Label variants: every subset of the confusable swaps (a group under composition).
        self._variants = [np.arange(6)]
        for p in swaps:
            self._variants += [v[p] for v in self._variants]
        self.reset()

    # ---------------- public API ----------------
    def reset(self) -> None:
        self._groups: dict[int, _Group] = {}
        self._next_id = 0
        self._labels: tuple[int | None, ...] = (None,) * 6  # slot -> group id
        self._offset = np.zeros(3)
        self._sol: _Solution | None = None
        self._accepted = 0
        self._since_solve = 0
        self._stable_state: str | None = None
        self._stable_since = 0
        self._stable_solves = 0
        self._done = False
        self._message = "show a face to the camera"
        self.rejected = 0  # readings rejected (untrusted centre, too few good cells)
        self.solve_count = 0
        # face and clockwise quarter turns that bring the last named reading to Kociemba
        # orientation (rotation None until the solve has oriented its face)
        self.last_face: str | None = None
        self.last_rotation: int | None = None

    def add(self, reading: FaceReading) -> str | None:
        """Add one reading. Returns the face letter it was assigned to, or None if rejected."""
        s = self.settings
        lab = np.asarray(reading.lab, float).reshape(9, 3)
        good = np.asarray(reading.good, bool).reshape(9)
        bgr = None if reading.bgr is None else np.asarray(reading.bgr, float).reshape(9, 3)
        if self.mirrored:
            lab, good = lab[MIRROR], good[MIRROR]
            bgr = None if bgr is None else bgr[MIRROR]
        self.last_face = self.last_rotation = None
        if not good[4] or good.sum() < s.min_good_cells:
            self.rejected += 1
            return None
        gid, k = self._match(lab, good)
        if self._done:  # finished: name the face, change nothing
            return self._name(gid, k)
        if gid is None:
            g = self._new_group()
        else:
            g = self._groups[gid]
        g.add(lab, good, bgr, float(reading.timestamp), k)
        g.update(s)
        structural = self._assign()
        named = g.id in self._labels
        if named:
            self._accepted += 1
            self._since_solve += 1
        if all(i is not None for i in self._labels) and (
            structural
            or named
            and (self._since_solve >= s.resolve_every or self._signature(g) != g.sig)
        ):
            self._solve()
        elif structural:
            self._sol = None
        self._message = self._assess()
        self._done = not self._message
        if self._done:
            self._message = "scan complete"
        return self._name(g.id, int(g.k[g.n - 1])) if named else None

    def progress(self) -> ScanProgress:
        s, sol = self.settings, self._sol
        bgr = np.tile(np.array(_GREY, float), (54, 1))
        seen = np.zeros(54, bool)
        conf = np.zeros(54)
        counts = {}
        for f, gid in enumerate(self._labels):
            counts[FACES[f]] = 0 if gid is None else self._groups[gid].consistent
            if gid is None:
                continue
            g = self._groups[gid]
            idx, sl = ROT[g.rot], slice(9 * f, 9 * f + 9)
            seen[sl] = g.obs[idx] > 0
            bgr[sl] = np.where(seen[sl, None], g.bgr[idx], _GREY)
            conf[sl] = g.frac[idx] * np.minimum(1.0, g.obs[idx] / s.min_cell_obs)
        state = None
        if sol is not None:
            state = sol.res["state"]
            col = np.array([FACES.index(c) for c in state])
            lp = sol.lp
            conf *= np.exp(lp[np.arange(54), col] - lp.max(1))
            # inferred facelets are as sure as the rest of their piece
            mates = np.where(_MATES >= 0, conf[_MATES], 1.0).min(1)
            conf = np.where(seen, conf, 0.9 * mates)
            conf[CENTRES] = [
                min(1.0, self._groups[i].consistent / s.min_readings) for i in sol.labels
            ]
        return ScanProgress(
            face_readings=counts,
            facelet_bgr=np.clip(np.rint(bgr), 0, 255).astype(np.uint8),
            facelet_seen=seen,
            facelet_confidence=np.clip(conf, 0.0, 1.0),
            oriented=sol is not None and sol.margin >= s.min_margin,
            state=state,
            done=self._done,
            message=self._message,
        )

    @property
    def done(self) -> bool:
        return self._done

    def result(self) -> dict:
        """``infer_state`` output plus ``"rotations"``: face letter -> quarter turns applied
        to its readings. Valid once ``progress().state`` is not None.

        Readings of a face come at any angle, so the rotation is given for the face's most
        recent consistent reading: clockwise quarter turns r such that ``cells[ROT[r]]`` is
        in Kociemba orientation (``last_rotation`` gives it for the latest reading).
        ``"margin"`` is the log-likelihood gap to the next most likely different state.
        """
        if self._sol is None:
            raise RuntimeError("No state yet: every face needs readings")
        sol = self._sol
        rotations = {}
        for f, gid in enumerate(sol.labels):
            g = self._groups[gid]
            j = int(np.flatnonzero(g.ok[: g.n])[-1])
            rotations[FACES[f]] = int((g.k[j] + g.rot) % 4)
        return {**sol.res, "rotations": rotations, "margin": sol.margin}

    # ---------------- grouping and naming ----------------
    def _match(self, lab: np.ndarray, good: np.ndarray) -> tuple[int | None, int]:
        """Best group and rotation for a reading, or (None, 0) if it matches none."""
        if not self._groups:
            return None, 0
        s = self.settings
        groups = list(self._groups.values())
        cons = np.stack([g.mean for g in groups])[:, None]  # (G, 1, 9, 3)
        cgood = np.stack([g.obs > 0 for g in groups])[:, None]
        d = _wdist(lab[ROT][None], cons)  # (G, 4, 9)
        valid = good[ROT][None] & cgood
        nbad = (valid & (d > s.cell_tol)).sum(-1)
        nval = valid.sum(-1)
        mean = (d * valid).sum(-1) / np.maximum(nval, 1)
        ok = (
            (d[:, :, 4] < s.centre_tol) & (nval >= s.min_good_cells - 1) & (nbad <= s.max_bad_cells)
        )
        if not ok.any():
            return None, 0
        gi, k = np.unravel_index(np.argmin(np.where(ok, nbad * 1000.0 + mean, np.inf)), ok.shape)
        return groups[gi].id, int(k)

    def _new_group(self) -> _Group:
        s = self.settings
        if len(self._groups) >= 24:  # forget the weakest unnamed group
            spare = [g for g in self._groups.values() if g.id not in self._labels]
            del self._groups[min(spare, key=lambda g: (g.total, g.t[g.n - 1])).id]
        g = _Group(self._next_id, s.history)
        self._next_id += 1
        self._groups[g.id] = g
        return g

    def _assign(self) -> bool:
        """Name groups by centre colour; True if the set of named groups changed."""
        s = self.settings
        groups = [g for g in self._groups.values() if g.total >= s.min_support]
        labels: list[int | None] = [None] * 6
        if groups:
            centre = np.array([g.mean[4] for g in groups])
            support = s.support_weight * np.log1p([g.total for g in groups])
            offset = np.zeros(3)
            for _ in range(3):
                d = _wdist(centre[:, None] - offset, self._nominal[None])
                rows, cols = linear_sum_assignment(d - support[:, None] + 1e3 * (d > s.colour_gate))
                keep = d[rows, cols] <= s.colour_gate
                rows, cols = rows[keep], cols[keep]
                offset = (centre[rows] - self._nominal[cols]).sum(0) / (len(rows) + 1)
            self._offset = offset
            for r, c in zip(rows, cols, strict=True):
                labels[c] = groups[r].id
        # Keep the current naming if it only differs by a confusable swap: the solve owns that.
        if any(tuple(labels[v[f]] for f in range(6)) == self._labels for v in self._variants):
            return False
        self._labels = tuple(labels)
        return True

    def _name(self, gid: int | None, k: int) -> str | None:
        if gid is None or gid not in self._labels:
            return None
        f = self._labels.index(gid)
        self.last_face = FACES[f]
        if self._sol is not None:
            self.last_rotation = (k + self._groups[gid].rot) % 4
        return self.last_face

    def _signature(self, g: _Group) -> tuple:
        """Discrete evidence of a group: nearest centre per cell, and which cells are seen."""
        refs = np.array([self._groups[i].mean[4] for i in self._labels])
        near = _wdist(g.mean[:, None], refs[None]).argmin(1)
        seen = np.minimum(g.obs, self.settings.min_cell_obs)
        return tuple(near.tolist()) + tuple(seen.tolist())

    # ---------------- solve ----------------
    def _colour_cost(self, labels) -> float:
        centre = np.array([self._groups[i].mean[4] for i in labels])
        d = _wdist(centre - self._offset, self._nominal)
        return float((d**2).sum() / (2 * self.settings.colour_sigma**2))

    def _solve(self) -> None:
        s = self.settings
        self._since_solve = 0
        self.solve_count += 1
        groups = [self._groups[i] for i in self._labels]
        for g in groups:
            g.realign(s)
        cons = np.stack([g.mean for g in groups])  # (6, 9, 3) in each group's frame
        seen = np.stack([g.obs > 0 for g in groups])
        # One colour model for every arrangement: it does not depend on where stickers sit.
        refs, sigma = estimate_refs(cons.reshape(54, 3), seen.ravel())
        lp = colour_logp(cons.reshape(54, 3), seen.ravel(), refs, sigma).reshape(6, 9, 6)

        ranked, lps, costs = [], [], []
        for v in self._variants:  # slot f holds group labels[v[f]], colour f is its centre
            lpv = lp[v][:, :, v]
            cost = self._colour_cost([self._labels[i] for i in v])
            total, dups = _rotation_scores(lpv)
            score = total + lpv[np.arange(6), 4, np.arange(6)].sum() - cost
            distinct = _distinct_rotations(lpv, seen[v])
            ranked.append(np.where(distinct, score - s.duplicate_cost * dups, -np.inf))
            lps.append(lpv)
            costs.append(cost)
        ranked = np.concatenate(ranked)

        # The exact legal-state search on the best few; the proxy stands in for the rest.
        top = [int(i) for i in np.argsort(-ranked)[: s.n_infer] if np.isfinite(ranked[i])]
        results = []
        for i in top:
            vi, ri = divmod(i, len(_ALL_ROT))
            v, rot = self._variants[vi], _ALL_ROT[ri]
            lpc = np.concatenate([lps[vi][f][ROT[rot[f]]] for f in range(6)])
            sn = np.concatenate([seen[v[f]][ROT[rot[f]]] for f in range(6)])
            res = legal_state(lpc, sn)
            results.append((res["log_likelihood"] - costs[vi], vi, rot, res, lpc))
        score, vi, rot, res, lpc = max(results, key=lambda r: r[0])
        rivals = [r for r in results if r[3]["state"] != res["state"]]
        rival = max(rivals, key=lambda r: r[0]) if rivals else None
        ranked[top] = -np.inf
        margin = score - max(rival[0] if rival else -np.inf, float(ranked.max()))
        rival_face = None  # the face where the closest rival state differs most
        if rival is not None:
            differ = np.array(list(res["state"])) != np.array(list(rival[3]["state"]))
            rival_face = int(differ.reshape(6, 9).sum(1).argmax())

        v = self._variants[vi]
        labels = tuple(self._labels[i] for i in v)
        # Pieces preferring a confusable swap the colours disagree with: either the colours
        # really are that far off, or the image is mirrored (a mirrored cube with red and
        # orange swapped is legal too). Either way, don't finish on it.
        vc = self._variants[int(np.argmin(costs))]
        swapped = [f for f in range(6) if labels[f] != self._labels[vc[f]]]
        conflict = costs[vi] - min(costs)
        self._labels = labels
        final = [self._groups[i] for i in labels]
        for g, r in zip(final, rot, strict=True):
            g.rot = int(r)
        self._sol = _Solution(
            labels=labels,
            res=res,
            margin=float(margin),
            rival_face=rival_face,
            colour_conflict=float(conflict),
            swapped=swapped,
            lp=lpc,
            obs=np.concatenate([g.obs[ROT[g.rot]] for g in final]),
        )
        for g in final:
            g.sig = self._signature(g)
        if res["state"] != self._stable_state:
            self._stable_state = res["state"]
            self._stable_since = self._accepted
            self._stable_solves = 0
        self._stable_solves += 1

    # ---------------- done ----------------
    def _assess(self) -> str:
        """Empty if the scan can end, else a one-line hint for the user."""
        s = self.settings
        colour = [self.scheme[f] for f in FACES]
        missing = [colour[f] for f in range(6) if self._labels[f] is None]
        if len(missing) == 6:
            return "show a face to the camera"
        if missing:
            return f"show the {_join(missing)} face" + ("s" if len(missing) > 1 else "")
        groups = [self._groups[i] for i in self._labels]
        short = [
            f for f, g in enumerate(groups) if g.consistent < s.min_readings or g.span < s.min_span
        ]
        if short:
            f = min(short, key=lambda f: groups[f].consistent)
            return f"hold the {colour[f]} face steady"
        sol = self._sol
        if sol is None:
            return "hold steady"
        if sol.colour_conflict > s.max_colour_conflict:
            names = sorted({colour[f] for f in sol.swapped})
            return f"{_join(names)} look swapped: is the image mirrored?"
        # every facelet observed enough, or inferred from a well-observed rest of its piece
        weak = sol.obs < s.min_cell_obs
        strong_mates = np.where(_MATES >= 0, ~weak[_MATES], True).all(1)
        if weak.sum() > s.max_filled or (weak & ~strong_mates).any():
            f = int(np.argmax(weak.reshape(6, 9).sum(1)))
            return f"show the {colour[f]} face again"
        state = np.array([FACES.index(c) for c in sol.res["state"]])
        corrected = np.array(sol.res["corrected"], int)
        cost = sol.lp[corrected].max(1) - sol.lp[corrected, state[corrected]]
        if len(corrected) > s.max_corrected or (cost > s.max_correction_cost).any():
            f = int(np.bincount(corrected // 9, minlength=6).argmax())
            return f"show the {colour[f]} face again"
        if sol.margin < s.min_margin:
            if sol.rival_face is None:
                return "turn the cube slowly through all faces"
            return f"show the {colour[sol.rival_face]} face again"
        if self._accepted - self._stable_since < s.stable_readings or self._stable_solves < 2:
            return "hold steady"
        return ""
