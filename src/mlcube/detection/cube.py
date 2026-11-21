"""Whole-cube presence detector (classical, colour based).

Idea: a cube is a compact cluster of strongly saturated patches in *several* of the
cube colours. Hands, wooden desks and walls are usually one hue family.

1. Label pixels by cube colour in HSV (red, orange, yellow, green, blue; white is
   tracked separately because walls and paper are white too).
2. Group nearby chromatic pixels (dilation) into candidate regions.
3. Keep regions that are big enough, reasonably convex and contain at least two
   distinct colour *groups* (red+orange count as one "warm" group so skin can't pass).

Works at any viewing angle (1, 2 or 3 faces visible). A face showing a single
colour on its own (e.g. a solved face held flat) is not enough evidence; the face
detector covers that case during scanning.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

WORK_WIDTH = 640  # frames are downscaled to this width for speed

# Colour classes (OpenCV hue is 0..179)
CLASSES = ("red", "orange", "yellow", "green", "blue", "white")
GROUP_OF = {"red": "warm", "orange": "warm", "yellow": "yellow", "green": "green",
            "blue": "blue", "white": "white"}  # fmt: skip
CLASS_BGR = {
    "red": (40, 40, 220),
    "orange": (0, 140, 255),
    "yellow": (0, 230, 240),
    "green": (60, 190, 40),
    "blue": (200, 90, 20),
    "white": (245, 245, 245),
}


@dataclass
class CubeDetectorConfig:
    sat_min: int = 100  # min saturation for a chromatic cube colour
    val_min: int = 60  # min brightness for a chromatic cube colour
    white_sat_max: int = 50
    white_val_min: int = 165
    group_radius: float = 0.035  # dilation radius as a fraction of frame width
    min_area: float = 0.006  # min region hull area as a fraction of the frame
    max_area: float = 0.7
    min_solidity: float = 0.35  # coloured pixels / hull area
    min_class_share: float = 0.06  # a colour must cover this share of a region to count
    min_groups: int = 2  # distinct colour groups required
    max_aspect: float = 3.0  # hull bounding box long / short side


@dataclass
class CubeDetection:
    box: tuple[int, int, int, int]  # x1, y1, x2, y2 in full-frame pixels
    hull: np.ndarray  # (N, 2) int32 convex hull in full-frame pixels
    score: float  # 0..1
    colours: dict[str, float] = field(default_factory=dict)  # class -> share of region

    @property
    def center(self) -> tuple[float, float]:
        x1, y1, x2, y2 = self.box
        return ((x1 + x2) / 2, (y1 + y2) / 2)

    def face_quad(self) -> np.ndarray:
        """Min-area rectangle around the cube, TL/TR/BR/BL – a face candidate when
        the cube is held face-on to the camera."""
        from mlcube.detection.face import order_corners

        rect = cv2.minAreaRect(self.hull.astype(np.float32))
        return order_corners(cv2.boxPoints(rect).astype(np.float32))


def classify_pixels(bgr: np.ndarray, cfg: CubeDetectorConfig | None = None) -> np.ndarray:
    """Per-pixel class index into CLASSES, or -1 for 'not a cube colour'."""
    cfg = cfg or CubeDetectorConfig()
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    out = np.full(h.shape, -1, np.int8)
    chroma = (s >= cfg.sat_min) & (v >= cfg.val_min)
    out[chroma & ((h < 6) | (h >= 165))] = 0  # red
    out[chroma & (h >= 6) & (h < 21)] = 1  # orange
    out[chroma & (h >= 21) & (h < 38)] = 2  # yellow
    out[chroma & (h >= 38) & (h < 86)] = 3  # green
    out[chroma & (h >= 86) & (h < 131)] = 4  # blue
    out[(s <= cfg.white_sat_max) & (v >= cfg.white_val_min)] = 5  # white
    return out


@dataclass
class _Region:
    hull: np.ndarray
    area_frac: float
    solidity: float
    shares: dict[str, float]
    groups: int
    aspect: float
    accepted: bool
    reason: str
    score: float


class CubeDetector:
    def __init__(self, config: CubeDetectorConfig | None = None):
        self.cfg = config or CubeDetectorConfig()
        self.last_regions: list[_Region] = []  # for debug drawing (work-scale coords)
        self.last_scale: float = 1.0
        self.last_labels: np.ndarray | None = None

    def detect(self, frame: np.ndarray) -> CubeDetection | None:
        """Best cube in the frame, or None."""
        cfg = self.cfg
        h0, w0 = frame.shape[:2]
        scale = WORK_WIDTH / w0 if w0 > WORK_WIDTH else 1.0
        small = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (3, 3), 0)
        h, w = small.shape[:2]

        labels = classify_pixels(small, cfg)
        self.last_labels, self.last_scale = labels, scale
        chroma = ((labels >= 0) & (labels <= 4)).astype(np.uint8)
        chroma = cv2.morphologyEx(chroma, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))

        r = max(3, int(cfg.group_radius * w))
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (r, r))
        grouped = cv2.dilate(chroma, kernel)
        n, comp = cv2.connectedComponents(grouped)

        # White patches (white faces) – bridged across seams, attached to a region later
        # only if they touch it and are no bigger than it (so walls / paper are ignored).
        white = cv2.morphologyEx((labels == 5).astype(np.uint8), cv2.MORPH_CLOSE,
                                 np.ones((5, 5), np.uint8))  # fmt: skip
        nw, wcomp, wstats, _ = cv2.connectedComponentsWithStats(white)

        regions: list[_Region] = []
        for k in range(1, n):
            member = (comp == k) & (chroma > 0)
            ys, xs = np.nonzero(member)
            if len(xs) < 30:
                continue
            hull = cv2.convexHull(np.column_stack([xs, ys]).astype(np.int32)).reshape(-1, 2)
            hull = self._attach_white(hull, comp == k, wcomp, wstats, nw, (h, w))
            hull_area = max(1.0, cv2.contourArea(hull))
            area_frac = hull_area / (h * w)

            hull_mask = np.zeros((h, w), np.uint8)
            cv2.fillConvexPoly(hull_mask, hull, 1)
            inside = labels[hull_mask > 0]
            coloured = inside[inside >= 0]
            solidity = len(coloured) / hull_area
            shares = {
                c: float((coloured == i).sum()) / max(1, len(coloured))
                for i, c in enumerate(CLASSES)
            }
            groups = len({GROUP_OF[c] for c, sh in shares.items() if sh >= cfg.min_class_share})
            bw, bh = cv2.minAreaRect(hull.astype(np.float32))[1]
            aspect = max(bw, bh) / max(1.0, min(bw, bh))

            reason = ""
            if area_frac < cfg.min_area:
                reason = "small"
            elif area_frac > cfg.max_area:
                reason = "large"
            elif solidity < cfg.min_solidity:
                reason = f"sparse {solidity:.2f}"
            elif groups < cfg.min_groups:
                reason = f"{groups} colour group"
            elif aspect > cfg.max_aspect:
                reason = f"aspect {aspect:.1f}"
            score = (
                min(1.0, solidity / 0.8)
                * min(1.0, groups / 3)
                * min(1.0, np.sqrt(area_frac / 0.05))
            )
            regions.append(
                _Region(
                    hull,
                    area_frac,
                    solidity,
                    shares,
                    groups,
                    aspect,
                    not reason,
                    reason or "ok",
                    float(score),
                )  # fmt: skip
            )

        self.last_regions = regions
        accepted = [r for r in regions if r.accepted]
        if not accepted:
            return None
        best = max(accepted, key=lambda r: (r.score, r.area_frac))
        hull_full = (best.hull / scale).astype(np.int32)
        x, y, bw, bh = cv2.boundingRect(hull_full)
        box = (max(0, x), max(0, y), min(w0, x + bw), min(h0, y + bh))
        return CubeDetection(box, hull_full, best.score, best.shares)

    @staticmethod
    def _attach_white(hull, region, wcomp, wstats, nw, shape):
        if nw <= 1:
            return hull
        h, w = shape
        hull_area = max(1.0, cv2.contourArea(hull))
        touching = np.unique(wcomp[region])
        pts = [hull]
        for j in touching:
            if j == 0:
                continue
            x, y, bw, bh, area = wstats[j]
            if area > 1.2 * hull_area or x == 0 or y == 0 or x + bw >= w or y + bh >= h:
                continue  # too big or runs off-frame: background, not a face
            ys, xs = np.nonzero(wcomp == j)
            pts.append(np.column_stack([xs, ys]).astype(np.int32))
        if len(pts) == 1:
            return hull
        return cv2.convexHull(np.vstack(pts)).reshape(-1, 2)


class CubeTracker:
    """Smooths detections over time and suppresses flicker.

    The cube is reported once seen in ``confirm`` consecutive frames and kept for
    ``hold`` frames after it was last seen.
    """

    def __init__(self, alpha: float = 0.5, confirm: int = 2, hold: int = 6):
        self.alpha, self.confirm, self.hold = alpha, confirm, hold
        self._box: np.ndarray | None = None
        self._det: CubeDetection | None = None
        self._streak = 0
        self._missed = 0
        self._confirmed = False

    def update(self, det: CubeDetection | None) -> CubeDetection | None:
        if det is None:
            self._missed += 1
            self._streak = 0
            if self._missed > self.hold:
                self._box, self._det, self._confirmed = None, None, False
            return self.current
        box = np.array(det.box, float)
        if self._box is None or self._missed > self.hold:
            self._box = box
        else:
            self._box = self.alpha * box + (1 - self.alpha) * self._box
        self._streak += 1
        self._missed = 0
        self._det = det
        self._confirmed = self._confirmed or self._streak >= self.confirm
        return self.current

    @property
    def visible(self) -> bool:
        return self._det is not None and self._confirmed

    @property
    def current(self) -> CubeDetection | None:
        if not self.visible:
            return None
        assert self._box is not None and self._det is not None
        x1, y1, x2, y2 = (int(round(v)) for v in self._box)
        d = self._det
        return CubeDetection((x1, y1, x2, y2), d.hull, d.score, d.colours)

    @property
    def lost_frames(self) -> int:
        return self._missed
