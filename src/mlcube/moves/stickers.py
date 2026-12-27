"""Every sticker the camera can see, through the cube's pose in space: what healing reads.

``facing.look`` finds the face the camera sees best and, of one more face, the strip between it
and the detector's box: in a real solve about one side sticker a frame, as the cube is hardly
ever square in the picture. Here the pose of the whole cube is fitted to that face's corners and
the box (``fit_pose``), so every cell of the other faces in view is sampled where it really is
(``sides_of``), whatever the camera's angle:

1. ``Pose`` of each frame's cube, and the colours of the cells beside the main face.
2. The solve's own colours (``palette_of``): while the cube still shows the scramble, whose stickers
   are known, each colour is seen in this room's light by this camera.
3. Which face is the main one (``views_of``). A camera in front of the solver sees the top with the
   back face below it, or, level with the cube, the back face with the top above it: which way the
   main face leans says which, for the video and for a moment's tilt.
4. ``sightings``: the stickers read alike for ``STILL`` seconds. A layer on the move does not
   look the same twice, so the pictures themselves say what is still, not the move model, which
   is unsure in many clear pictures.

Measured on the owner's 30 fps solves (27 December 2026, ``docs/design/sticker-pose.md``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cache

import cv2
import numpy as np

from mlcube.moves.facing import (
    _TILTED,
    DEFAULT_PALETTE,
    MAIN,
    SIDE,
    Look,
    _cells,
    _colour_of,
    _holds_of,
    colour_logp,
)
from mlcube.moves.hold import Sighting
from mlcube.moves.view import SolverView

FOCAL = 1500 / 1920  # focal length as a share of the picture's width: about that of a webcam
BOX_WEIGHT = 0.35  # what the box's edges count for against the face's corners
SOFT = 0.05  # share of the face's side from which a residual counts less (a finger moves the box)
STEPS = 10  # of the fit, from each of the two poses a square seen in perspective allows

MIN_ROW = 9.0  # px a cell must be deep in the picture
MIN_FACING = 0.12  # cosine of the angle to a face from which its cells are read
MAX_STD = 22.0  # LAB std of a cell above this: a seam, a finger or glare
MIN_L = 25.0  # mean L of a cell below this: a gap or a shadow
MAIN_SURE, SIDE_SURE = 0.7, 0.9  # probability from which a cell of the main or a side face counts

STILL = 0.025  # seconds the stickers must be read alike
RECENT = 0.06  # seconds: a look before that says nothing about this one
ENOUGH = 6  # stickers of the top and the back seen in both looks
LEAN = 0.25  # how far the main face must lean the other way to be the tilted view's
CLEAR_LEAN = 0.3  # ... over the whole video, to say the camera's view was named wrong
FLOOR = 0.03  # chance that the centres say nothing about the hold
MATCH = 8  # of the main face's 9 stickers that must be the scramble's to learn colours from it
LEARN = 5  # cells of a colour needed to learn it

# The cube in its own axes: the main face at depth 0, x right, y down, z away from the camera.
_FACE = np.array([[-1.5, -1.5, 0], [1.5, -1.5, 0], [1.5, 1.5, 0], [-1.5, 1.5, 0]])
_BOX = np.array([[x, y, z] for z in (0, 3) for x in (-1.5, 1.5) for y in (-1.5, 1.5)], float)
_NORMALS = np.array([[0, -1, 0], [1, 0, 0], [0, 1, 0], [-1, 0, 0]], float)  # by edge, as ``Look``
_SAMPLES = np.linspace(-0.27, 0.27, 5)  # where in a cell its colour is taken


@cache
def _grids() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """For the faces beyond the main face's top, right, bottom and left edge, in ``Look``'s cell
    order (row 0 at the shared edge): (4, 9, 3) cell centres, (4, 9, 25, 3) points sampled,
    (4, 9, 2, 3) the ends of each cell's depth."""
    centres = np.zeros((4, 9, 3))
    for k in range(9):
        r, c = divmod(k, 3)
        u, d = c - 1, r + 0.5
        centres[:, k] = [(u, -1.5, d), (1.5, u, d), (u, 1.5, d), (-1.5, u, d)]
    along = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]], float)
    away = np.array([0, 0, 1.0])
    spots = [i * along[:, None] + j * away for i in _SAMPLES for j in _SAMPLES]
    points = np.stack([centres + x for x in spots], 2)
    ends = np.stack([centres - 0.5 * away, centres + 0.5 * away], 2)
    return centres, points, ends


@dataclass
class Pose:
    """Where the cube is: ``p_camera = R @ p + t``, in cells, with the camera's focal length and
    middle in px. ``cost``: how badly the corners and the box fit (squares of shares of a side)."""

    R: np.ndarray
    t: np.ndarray
    focal: float
    middle: np.ndarray
    cost: float

    def project(self, points: np.ndarray) -> np.ndarray:
        p = np.asarray(points) @ self.R.T + self.t
        return p[..., :2] / p[..., 2:] * self.focal + self.middle

    @property
    def lean(self) -> float:
        """How far the main face looks up (above 0) or down in the picture: the sine."""
        return float(self.R[1, 2])


def _residuals(x: np.ndarray, corners, box, focal: float, middle, side: float) -> np.ndarray:
    """(..., 12): the four corners and the box's four edges against a pose, in sides of the face."""
    R = np.stack([cv2.Rodrigues(v[:3])[0] for v in x.reshape(-1, 6)])
    t = x.reshape(-1, 6)[:, None, 3:]
    p = np.concatenate([_FACE, _BOX]) @ R.transpose(0, 2, 1) + t
    p = p[..., :2] / np.maximum(p[..., 2:], 1e-3) * focal + middle
    q = p[:, 4:]
    edges = np.concatenate([q.min(1) - box[:2], q.max(1) - box[2:]], 1) * BOX_WEIGHT
    return np.concatenate([(p[:, :4] - corners).reshape(len(p), 8), edges], 1) / side


def fit_pose(corners: np.ndarray, box, size: tuple[int, int]) -> Pose | None:
    """The pose whose main face has these corners (TL, TR, BR, BL) and whose outline fills the
    box, for a picture of ``size`` (width, height). None when none fits."""
    corners = np.asarray(corners, float)
    box = np.asarray(box, float)
    focal = FOCAL * max(size)
    middle = np.array([size[0] / 2, size[1] / 2])
    side = math.sqrt(abs(cv2.contourArea(corners.astype(np.float32))))
    if side < 1:
        return None
    K = np.array([[focal, 0, middle[0]], [0, focal, middle[1]], [0, 0, 1]])
    try:
        found = cv2.solvePnPGeneric(_FACE, corners, K, None, flags=cv2.SOLVEPNP_IPPE)
    except cv2.error:
        return None
    best = None
    for rv, tv in zip(found[1], found[2], strict=True):
        x = np.r_[rv.ravel(), tv.ravel()]
        cost, x = _refine(x, corners, box, focal, middle, side)
        if math.isfinite(cost) and x[5] > 0 and (best is None or cost < best[0]):
            best = cost, x
    if best is None:
        return None
    return Pose(cv2.Rodrigues(best[1][:3])[0], best[1][3:], focal, middle, best[0])


def _refine(x, corners, box, focal, middle, side) -> tuple[float, np.ndarray]:
    """Levenberg-Marquardt, large residuals counting less (``SOFT``)."""

    def cost_of(r: np.ndarray) -> float:
        return float((SOFT**2 * (np.sqrt(1 + (r / SOFT) ** 2) - 1)).sum())

    step = np.r_[np.full(3, 1e-4), np.full(3, 1e-3)]
    damp = 1e-3
    r = _residuals(x, corners, box, focal, middle, side)[0]
    cost = cost_of(r)
    for _ in range(STEPS):
        J = (_residuals(x + np.diag(step), corners, box, focal, middle, side) - r).T / step
        w = 1 / np.sqrt(1 + (r / SOFT) ** 2)
        A, g = (J.T * w) @ J, (J.T * w) @ r
        try:
            d = -np.linalg.solve(A + damp * np.diag(np.diag(A) + 1e-9), g)
        except np.linalg.LinAlgError:
            break
        r2 = _residuals(x + d, corners, box, focal, middle, side)[0]
        new = cost_of(r2)
        if new < cost:
            done = cost - new < 1e-7
            x, r, cost, damp = x + d, r2, new, damp / 5
            if done:
                break
        else:
            damp *= 8
            if damp > 1e6:
                break
    return cost, x


@dataclass
class Side:
    """The cells of one face beside the main one: ``edge`` and cell order as in ``Look``."""

    edge: int
    lab: np.ndarray  # (9, 3)
    good: np.ndarray  # (9,) one colour, bright enough, large enough in the picture


@dataclass
class Seen:
    """What one frame showed: the main face as ``facing.look`` read it, and the sides."""

    look: Look
    pose: Pose
    sides: list[Side]


def sides_of(image: np.ndarray, pose: Pose) -> list[Side]:
    """The colours of the faces beside the main one that look towards the camera."""
    centres, points, ends = _grids()
    height, width = image.shape[:2]
    out = []
    for e in range(4):
        at = centres[e] @ pose.R.T + pose.t
        facing = -(at @ (pose.R @ _NORMALS[e])) / np.linalg.norm(at, axis=1)
        if facing.mean() < MIN_FACING:
            continue
        xy = np.round(pose.project(points[e])).astype(int)
        inside = ((xy >= 0) & (xy < (width, height))).all((1, 2))
        xy = np.clip(xy, 0, (width - 1, height - 1))
        lab = cv2.cvtColor(image[xy[..., 1], xy[..., 0]], cv2.COLOR_BGR2LAB).astype(np.float32)
        # how deep each cell is in the picture, square to its row
        row = pose.project(centres[e][[2, 5, 8]]) - pose.project(centres[e][[0, 3, 6]])
        row = np.repeat(row / np.maximum(np.linalg.norm(row, axis=1, keepdims=True), 1e-6), 3, 0)
        d = pose.project(ends[e])
        d = d[:, 1] - d[:, 0]
        depth = np.abs(d[:, 0] * row[:, 1] - d[:, 1] * row[:, 0])
        good = inside & (lab.std(1).mean(1) < MAX_STD) & (depth > MIN_ROW) & (facing > MIN_FACING)
        mean = np.median(lab, axis=1)
        good &= mean[:, 0] > MIN_L
        if good.any():
            out.append(Side(e, mean, good))
    return out


def see(image: np.ndarray, look: Look | None, box) -> Seen | None:
    """The rest of the cube around the face ``facing.look`` found."""
    if look is None:
        return None
    pose = fit_pose(look.corners, box, (image.shape[1], image.shape[0]))
    return None if pose is None else Seen(look, pose, sides_of(image, pose))


# ---- a whole video ---------------------------------------------------------------------------
def views_of(seen: list[Seen | None], view: SolverView) -> tuple[SolverView, ...]:
    """The view the camera had, and the one with the cube tilted (``facing._TILTED``). People
    choose the view by hand, and a camera half way between the two is easily named wrong: the
    main face leans up when it is the top (the back shows below it), down when it is the back
    (the top shows above it). Straight above the cube it hardly leans either way (by up to 0.2 the
    wrong way in drills): then, and for other views, the view is taken as it was named."""
    if view.name not in _TILTED or view.axes != SolverView(view.name).axes:
        return (view,)
    leans = [s.pose.lean for s in seen if s is not None]
    name = view.name
    if len(leans) >= 20 and abs(float(np.median(leans))) > CLEAR_LEAN:
        name = "overhead" if np.median(leans) > 0 else "facing"
    return SolverView(name), SolverView(_TILTED[name])


def palette_of(seen: list[Seen | None], start: str | None, views) -> np.ndarray:
    """(6, 3) the colours as this video shows them: of the main face while it shows the start
    state's stickers (in any hold); the usual ones where too few were seen."""
    if start is None:
        return DEFAULT_PALETTE
    held = np.stack([_holds_of(start)[:, _cells(v)[0]] for v in views])  # (views, 24, 9)
    found: list[list] = [[] for _ in range(6)]
    for s in seen:
        if s is None or not s.look.main_good.all():
            continue
        read = colour_logp(s.look.main_lab, s.look.main_good, DEFAULT_PALETTE, MAIN).argmax(1)
        same = (held == read).sum(2)
        v, h = np.unravel_index(int(same.argmax()), same.shape)
        if same[v, h] >= MATCH:
            for lab, c in zip(s.look.main_lab, held[v, h], strict=True):
                if c < 6:
                    found[c].append(lab)
    return np.array([np.median(f, 0) if len(f) > LEARN else DEFAULT_PALETTE[c]
                     for c, f in enumerate(found)], float)  # fmt: skip


def _facelets(s: Seen, palette: np.ndarray, views, usual: int) -> tuple[np.ndarray, np.ndarray]:
    """(54, 6) log-probabilities of the stickers read surely, as held, NaN for the others; and the
    (24,) log-probability of each hold from the centres in view, sure or not.
    ``usual``: the centre seen on the main face most, which a tilted cube does not show."""
    main = colour_logp(s.look.main_lab, s.look.main_good, palette, MAIN)
    good = s.look.main_good & (main.max(1) >= math.log(MAIN_SURE))
    v = 0
    if len(views) > 1 and not (good[4] and main[4].argmax() == usual):
        away = -s.pose.lean if views[0].name == "overhead" else s.pose.lean
        v = int(away > LEAN)
    cells = _cells(views[v])
    out = np.full((54, 6), np.nan)
    out[cells[0][good]] = main[good]
    hold = main[4, _colour_of()[:, cells[0][4] // 9]]
    for side in s.sides:
        logp = colour_logp(side.lab, side.good, palette, SIDE)
        ok = side.good & (logp.max(1) >= math.log(SIDE_SURE))
        out[cells[1 + side.edge][ok]] = logp[ok]
        hold = hold + logp[4, _colour_of()[:, cells[1 + side.edge][4] // 9]]
    p = np.exp(hold - hold.max())
    return out, np.log((1 - FLOOR) * p / p.sum() + FLOOR / 24)


def sightings(
    times: np.ndarray, seen: list[Seen | None], view: SolverView, start: str | None = None
) -> tuple[list[Sighting], SolverView]:
    """The stickers of every frame that were read alike for ``STILL`` seconds, in time order, and
    the view they (and the moves) are to be read with (``views_of``)."""
    views = views_of(seen, view)
    palette = palette_of(seen, start, views)
    centres = [int(colour_logp(s.look.main_lab, s.look.main_good, palette, MAIN)[4].argmax())
               for s in seen if s is not None and s.look.main_good[4]]  # fmt: skip
    usual = int(np.bincount(centres, minlength=6).argmax()) if centres else -1
    out: list[Sighting] = []
    before: list[tuple[float, np.ndarray, np.ndarray]] = []  # time, colours (-1: unseen), seen
    for t, s in zip(times, seen, strict=True):
        if s is None:
            continue
        t = float(t)
        faces, hold = _facelets(s, palette, views, usual)
        known = np.isfinite(faces[:, 0])
        colour = np.where(known, np.nan_to_num(faces, nan=-np.inf).argmax(1), -1)
        before = [b for b in before if t - b[0] <= RECENT]
        alike, keep, long = True, known.copy(), False
        for t0, c0, k0 in reversed(before):
            both = known & k0
            if (colour != c0)[both].any():
                alike = False
                break
            keep &= k0
            if t - t0 >= STILL:
                long = True
                break
        before.append((t, colour, known))
        if not (alike and long) or keep[:9].sum() + keep[45:].sum() < ENOUGH:
            continue
        faces[~keep] = np.nan
        up = faces[:9] if keep[:9].all() else None
        out.append(Sighting(t, hold, None if up is None else up.copy(), faces))
    return out, views[0]
