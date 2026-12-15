"""Read one face of a detected cube: frame + ``CubeDetection`` -> ``FaceReading``.

The learned detector's box is axis-aligned. With the cube held at an angle it spans two or
three faces, so its outline is not a face, and on a stickerless cube the seams inside a face
are too faint for the edge-quad search in ``face.py`` to find the face's outline. What every
face does show clearly is the dark core at the four inner junctions where its pieces meet.
Four dark spots laid out like a square are the grid points (1, 1), (2, 1), (2, 2), (1, 2) of
the face's 0..3 grid, so a homography from them places the whole 3x3 grid under perspective
and at any in-plane rotation. Candidates are verified with ``face.sample_face`` (uniform
cells; the centre is sampled around its logo) and the most uniform big one wins. Faces
without visible junctions (flat synthetic faces, some stickered cubes) fall back to the edge
quads of ``face.quad_candidates`` inside the box.

The search runs on the box resized to a fixed size, so its cost and thresholds do not depend
on how far the cube is from the camera; colours are then sampled from the full frame.
Measured on the 2026-11-21 clips (v3 detector): a face is read in 60-90% of frames with a
box (36-55% before, mostly wrong: the box outline itself), 5 ms median per frame.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np

from mlcube.detection.cube import CubeDetection
from mlcube.detection.face import FaceDetection, FaceSample, quad_candidates, sample_face
from mlcube.state.accumulator import FaceReading

# Junction grid points in cell units, in the clockwise order the spots are sorted into.
_INNER = np.float32([[1, 1], [2, 1], [2, 2], [1, 2]])
_OUTER = np.float32([[0, 0], [3, 0], [3, 3], [0, 3]])
# Junctions on the face border (not its corners): edge notches, used to refine the fit.
_BORDER = np.float32([[1, 0], [2, 0], [3, 1], [3, 2], [2, 3], [1, 3], [0, 2], [0, 1]])


@dataclass
class ReaderConfig:
    work: int = 256  # the box's long side is resized to this (px) before searching
    margin: float = 0.08  # box margin searched, fraction of its long side
    spot_kernel: float = 0.1  # black-hat kernel, fraction of ``work``: wider than a junction
    spot_contrast: int = 40  # black-hat response (L units) for a pixel to be part of a spot
    max_spots: int = 14  # strongest spots kept (14 -> 1001 four-spot combinations)
    cell_min: float = 0.07  # junction spacing (one cell), fraction of ``work``
    cell_max: float = 0.42
    side_ratio: float = 0.6  # min ratio of opposite sides of the junction quad
    foreshortening: float = 0.35  # min ratio of the quad's two side pairs (steep views)
    parallel: float = 0.35  # max sin of the angle between opposite sides (20 degrees)
    face_side_ratio: float = 0.5  # looser limits for the extrapolated face: close up,
    face_parallel: float = 0.5  # perspective makes a steep face a real trapezoid
    max_cos: float = 0.6  # |cos| of corner angles (0.6 = 53..127 degrees)
    outside: float = 0.12  # face corners may leave the searched area by this fraction
    verify: int = 8  # geometric candidates sampled, best first
    uniformity: float = 6.0  # cell std (LAB) that costs a candidate a factor e in score
    min_cell_l: float = 35.0  # median L of a cell: dark = landed on a gap or a shadow
    edges_fallback: bool = True  # try edge quads when no junction quad verifies
    edges_min_area: float = 0.12  # fraction of the searched area: not one column of pieces


@dataclass
class Candidate:
    """One proposed face, kept for debug overlays."""

    corners: np.ndarray  # (4, 2) full-frame TL, TR, BR, BL
    source: str  # "junctions" or "edges"
    score: float
    reason: str = ""  # empty if accepted


@dataclass
class ReaderDebug:
    spots: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))  # full-frame xy
    candidates: list[Candidate] = field(default_factory=list)
    roi: tuple[int, int, int, int] = (0, 0, 0, 0)


def order_clockwise(pts: np.ndarray) -> np.ndarray:
    """Four points as TL, TR, BR, BL going clockwise on screen, starting from the one
    nearest the top-left direction. Unlike ``face.order_corners`` this stays a proper
    rotation (never a mirror) when the face is turned 45 degrees in the image."""
    pts = np.asarray(pts, np.float32)
    d = pts - pts.mean(0)
    ang = np.arctan2(d[:, 1], d[:, 0])
    pts = pts[np.argsort(ang)]
    ang = np.sort(ang)
    start = int(np.argmin(np.abs(np.angle(np.exp(1j * (ang + 3 * np.pi / 4))))))
    return np.roll(pts, -start, 0)


class FaceReader:
    """Finds the most frontal readable face inside a cube box."""

    def __init__(self, config: ReaderConfig | None = None):
        self.cfg = config or ReaderConfig()
        self.debug = ReaderDebug()
        self.last: FaceDetection | None = None  # face behind the last reading (overlays)
        self.last_source = ""
        k = int(self.cfg.spot_kernel * self.cfg.work) | 1
        self._kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))  # 14x faster than disc
        self._open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        self._combos = np.array(list(combinations(range(self.cfg.max_spots), 4)))

    def read(
        self, frame: np.ndarray, cube: CubeDetection | None, timestamp: float = 0.0
    ) -> FaceReading | None:
        self.last, self.last_source, self.debug = None, "", ReaderDebug()
        if cube is None:
            return None
        found = self._find(frame, cube)
        if found is None:
            return None
        corners, source = found
        sample = sample_face(frame, corners, centre_ring=True)
        if self._verdict(sample, source):
            return None  # passed at search scale, not at full resolution
        self.last, self.last_source = FaceDetection(corners, sample), source
        return FaceReading(
            lab=sample.lab.astype(np.float32),
            good=sample.good.copy(),
            timestamp=timestamp,
            corners=corners.copy(),
            bgr=sample.bgr.astype(np.uint8),
        )

    # ---------- search ----------
    def _roi(self, frame: np.ndarray, cube: CubeDetection) -> tuple[np.ndarray, float, int, int]:
        """The box plus margin, resized so the box's long side is ``work`` px."""
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = cube.box
        side = max(x2 - x1, y2 - y1, 1)
        m = int(self.cfg.margin * side)
        x1, y1, x2, y2 = max(0, x1 - m), max(0, y1 - m), min(w, x2 + m), min(h, y2 + m)
        s = self.cfg.work / side
        # Linear, not area: 6x faster on a large box, and junctions are wide enough not to alias.
        roi = cv2.resize(frame[y1:y2, x1:x2], None, fx=s, fy=s, interpolation=cv2.INTER_LINEAR)
        self.debug.roi = (x1, y1, x2, y2)
        return roi, s, x1, y1

    def _find(self, frame: np.ndarray, cube: CubeDetection) -> tuple[np.ndarray, str] | None:
        roi, s, ox, oy = self._roi(frame, cube)
        if min(roi.shape[:2]) < 16:
            return None
        to_frame = lambda q: (q / s + np.float32([ox, oy])).astype(np.float32)  # noqa: E731
        light = cv2.cvtColor(roi, cv2.COLOR_BGR2LAB)[..., 0]
        spots, strength = self._spots(light)
        self.debug.spots = to_frame(spots) if len(spots) else np.zeros((0, 2), np.float32)

        best = self._best(roi, self._junction_quads(roi, spots, strength), "junctions")
        if best is None and self.cfg.edges_fallback:
            quads = quad_candidates(roi, 6, self.cfg.edges_min_area)
            best = self._best(roi, [(order_clockwise(q), 0.0) for q in quads], "edges")
        for c in self.debug.candidates:
            c.corners = to_frame(c.corners)
        if best is None:
            return None
        return to_frame(best[0]), best[1]

    def _spots(self, light: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Small dark blobs (junction cores): centres (N, 2) and strengths (N,)."""
        cfg = self.cfg
        bh = cv2.morphologyEx(light, cv2.MORPH_BLACKHAT, self._kernel)
        mask = cv2.morphologyEx((bh > cfg.spot_contrast).astype(np.uint8), cv2.MORPH_OPEN,
                                self._open)  # fmt: skip
        _, labels, stats, cents = cv2.connectedComponentsWithStats(mask)
        k = self._kernel.shape[0]
        area = stats[1:, cv2.CC_STAT_AREA]
        bw, bh_ = stats[1:, cv2.CC_STAT_WIDTH], stats[1:, cv2.CC_STAT_HEIGHT]
        keep = (area >= 6) & (np.maximum(bw, bh_) <= 1.5 * k)  # long streaks: hand outlines
        if not keep.any():
            return np.zeros((0, 2), np.float32), np.zeros(0, np.float32)
        ids = np.nonzero(keep)[0] + 1
        peak = np.empty(len(ids), np.float32)
        for n, i in enumerate(ids):  # few spots: slicing each bounding box beats ndimage
            x, y, w, h = stats[i, :4]
            peak[n] = bh[y : y + h, x : x + w][labels[y : y + h, x : x + w] == i].max()
        order = np.argsort(-peak * np.sqrt(area[ids - 1]))[: cfg.max_spots]
        return cents[ids[order]].astype(np.float32), peak[order]

    def _junction_quads(
        self, roi: np.ndarray, spots: np.ndarray, strength: np.ndarray
    ) -> list[tuple[np.ndarray, float]]:
        """Face corners (outer quad) for every four spots that could be inner junctions,
        best first."""
        cfg = self.cfg
        n = len(spots)
        if n < 4:
            return []
        combos = self._combos[(self._combos < n).all(1)]
        pts = spots[combos]  # (C, 4, 2)
        d = pts - pts.mean(1, keepdims=True)
        order = np.argsort(np.arctan2(d[..., 1], d[..., 0]), 1)
        pts = np.take_along_axis(pts, order[..., None], 1)
        combos = np.take_along_axis(combos, order, 1)
        e = np.roll(pts, -1, 1) - pts  # edge i: p[i] -> p[i+1]
        sides = np.linalg.norm(e, axis=2) + 1e-6
        nxt = np.roll(e, -1, 1)
        cross = e[..., 0] * nxt[..., 1] - e[..., 1] * nxt[..., 0]
        cos = np.abs((e * nxt).sum(2)) / (sides * np.roll(sides, -1, 1))
        # Opposite sides stay near-parallel: perspective barely bends a one-cell square.
        far = np.roll(e, -2, 1)[:, :2]
        sin = np.abs(e[:, :2, 0] * far[..., 1] - e[:, :2, 1] * far[..., 0]) / (
            sides[:, :2] * sides[:, 2:]
        )
        opp = np.minimum(
            np.minimum(sides[:, 0], sides[:, 2]) / np.maximum(sides[:, 0], sides[:, 2]),
            np.minimum(sides[:, 1], sides[:, 3]) / np.maximum(sides[:, 1], sides[:, 3]),
        )
        pair_a, pair_b = sides[:, 0] + sides[:, 2], sides[:, 1] + sides[:, 3]
        fore = np.minimum(pair_a, pair_b) / np.maximum(pair_a, pair_b)
        cell = sides.mean(1) / cfg.work
        ok = (
            (cross > 0).all(1)
            & (cos.max(1) < cfg.max_cos)
            & (sin.max(1) < cfg.parallel)
            & (opp >= cfg.side_ratio)
            & (fore >= cfg.foreshortening)
            & (cell >= cfg.cell_min)
            & (cell <= cfg.cell_max)
        )
        if not ok.any():
            return []
        pts, combos, fore, opp = pts[ok], combos[ok], fore[ok], opp[ok]
        area = 0.5 * np.abs(
            (pts[:, 0, 0] - pts[:, 2, 0]) * (pts[:, 1, 1] - pts[:, 3, 1])
            - (pts[:, 1, 0] - pts[:, 3, 0]) * (pts[:, 0, 1] - pts[:, 2, 1])
        )
        # Frontal, big, square faces with four strong spots first.
        weakest = strength[combos].min(1) / max(float(strength.max()), 1.0)
        score = np.sqrt(area) / cfg.work * fore * opp * weakest
        h, w = roi.shape[:2]
        lim = cfg.outside * cfg.work
        out = []
        for i in np.argsort(-score):
            q = order_clockwise(pts[i])
            m = cv2.getPerspectiveTransform(_INNER, q)
            outer = cv2.perspectiveTransform(_OUTER[None], m)[0]
            if (
                (outer < -lim).any()
                or (outer[:, 0] > w + lim).any()
                or (outer[:, 1] > h + lim).any()
            ):
                continue
            outer = self._refine(outer, m, spots)
            if not self._plausible(outer):
                continue
            out.append((outer, float(score[i])))
            if len(out) >= cfg.verify:
                break
        return out

    def _plausible(self, quad: np.ndarray) -> bool:
        """A face at hand-held distance is close to a parallelogram. Extrapolating 3x
        turns a slightly skewed junction quad (one spot from a finger gap) into a strong
        trapezoid, which this rejects."""
        e = np.roll(quad, -1, 0) - quad
        n = np.linalg.norm(e, axis=1) + 1e-6
        for a, b in ((0, 2), (1, 3)):
            if min(n[a], n[b]) / max(n[a], n[b]) < self.cfg.face_side_ratio:
                return False
            sin = abs(e[a, 0] * e[b, 1] - e[a, 1] * e[b, 0]) / (n[a] * n[b])
            if sin > self.cfg.face_parallel:
                return False
        return True

    def _refine(self, outer: np.ndarray, m: np.ndarray, spots: np.ndarray) -> np.ndarray:
        """Refit the grid with the border notches that sit where it predicts them: the four
        inner spots alone extrapolate the face corners 3x, so small centroid errors grow."""
        pred = cv2.perspectiveTransform(_BORDER[None], m)[0]
        cell = np.linalg.norm(outer[1] - outer[0]) / 3
        dist = np.linalg.norm(pred[:, None] - spots[None], axis=2)
        j = dist.argmin(1)
        near = dist[np.arange(len(pred)), j] < 0.2 * cell
        if near.sum() < 2:
            return outer
        src = np.vstack([_INNER, _BORDER[near]])
        inner = cv2.perspectiveTransform(_INNER[None], m)[0]
        dst = np.vstack([inner, spots[j[near]]])
        h, _ = cv2.findHomography(src, dst, 0)
        if h is None:
            return outer
        refined = cv2.perspectiveTransform(_OUTER[None], h)[0].astype(np.float32)
        if np.abs(refined - outer).max() > 0.5 * cell:  # a stray spot pulled it off
            return outer
        return refined

    def _best(
        self,
        roi: np.ndarray,
        quads: list[tuple[np.ndarray, float]],
        source: str,
    ) -> tuple[np.ndarray, str] | None:
        """The candidate that samples as a face with the best score x uniformity. Two faces'
        junction rows can make a bigger quad than either face, whose middle cells each hold
        two faces' colours yet pass the cell test; they are much less uniform than a face."""
        best, best_score = None, 0.0
        for corners, score in quads:
            sample = sample_face(roi, corners, centre_ring=True)
            reason = self._verdict(sample, source)
            if source == "edges":
                score = float(np.sqrt(cv2.contourArea(corners))) / self.cfg.work
            score *= float(np.exp(-np.minimum(sample.std, 30).mean() / self.cfg.uniformity))
            self.debug.candidates.append(Candidate(corners.copy(), source, score, reason))
            if not reason and score > best_score:
                best, best_score = corners, score
        return None if best is None else (best, source)

    def _verdict(self, sample: FaceSample, source: str) -> str:
        """Empty if the sample reads as a face, else why not."""
        reason = sample.reject_reason
        if reason == "no colour contrast" and source == "junctions":
            # A one-colour face: four junctions in a square already rule out a wall, and
            # ``face.py``'s brightness test fails a white face in dim light.
            reason = ""
        if reason:
            return reason
        if not sample.good[4]:
            # A quad made of two faces' junction rows puts the face border through the
            # middle cell; a real face's centre is almost never covered by fingers.
            return "centre unclear"
        light = sample.lab[sample.good, 0]
        if len(light) and float(np.median(light)) < self.cfg.min_cell_l:
            return "dark cells"
        return ""
