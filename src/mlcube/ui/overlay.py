"""Overlays for the live app, in the look of ``mlcube.viz`` (``label``, translucent panels).

Every size is a multiple of ``ui_scale`` (frame height / 1080), so one layout reads the same
at 1080p and 720p.
"""

from __future__ import annotations

import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from mlcube.detection.face import FaceDetection, FaceSample
from mlcube.moves.turns import TimedMove
from mlcube.state.accumulator import FaceReading, ScanProgress
from mlcube.state.cube import FACES
from mlcube.viz import CYAN, FONT, GREEN, ORANGE, WHITE, draw_face, label

# Face -> (column, row) of its block in the unfolded net: U on top, L F R B, D below.
NET_POS = {"U": (1, 0), "L": (0, 1), "F": (1, 1), "R": (2, 1), "B": (3, 1), "D": (1, 2)}
UNSEEN = (75, 75, 75)
DIM, DIM_TEXT = (90, 90, 90), (130, 130, 130)
LOW_CONFIDENCE = 0.5  # facelets below this get an outline
DONE_SOUND = Path("/System/Library/Sounds/Glass.aiff")


def ui_scale(img: np.ndarray) -> float:
    return img.shape[0] / 1080


def _px(v: float, s: float) -> int:
    return max(1, int(round(v * s)))


def panel(img, x1, y1, x2, y2, alpha=0.6, colour=(0, 0, 0)) -> None:
    """Translucent rectangle, blended in place (only the covered pixels are touched)."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, int(x1)), max(0, int(y1)), min(w, int(x2)), min(h, int(y2))
    if x2 <= x1 or y2 <= y1:
        return
    roi = img[y1:y2, x1:x2]
    roi[:] = (roi * (1 - alpha) + np.array(colour) * alpha).astype(np.uint8)


def text_size(text: str, scale: float, thickness: int) -> tuple[int, int]:
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    return tw, th + base


# ---------- live face ----------
def reading_detection(reading: FaceReading) -> FaceDetection:
    """``FaceDetection`` view of a reading, for ``viz.draw_face`` (bad cells get crossed)."""
    std = np.where(reading.good, 0.0, 99.0)
    bgr = reading.bgr if reading.bgr is not None else np.full((9, 3), 128, np.uint8)
    return FaceDetection(np.asarray(reading.corners, np.float32), FaceSample(reading.lab, std, bgr))


def draw_reading(img: np.ndarray, reading: FaceReading, colour=GREEN) -> None:
    """The face's 3x3 grid in perspective with each cell's sampled colour as a dot."""
    if reading.corners is None:
        return
    face = reading_detection(reading)
    draw_face(img, face, colour)
    q = face.corners
    src = np.float32([[0, 0], [3, 0], [3, 3], [0, 3]])
    m = cv2.getPerspectiveTransform(src, q)
    centres = np.float32([[c + 0.5, r + 0.5] for r in range(3) for c in range(3)])
    centres = cv2.perspectiveTransform(centres[None], m)[0]
    side = float(np.linalg.norm(q - np.roll(q, -1, 0), axis=1).mean()) / 3
    radius = max(3, int(side * 0.18))
    for (x, y), bgr, ok in zip(centres, face.sample.bgr, reading.good, strict=True):
        if not ok:
            continue
        c = (int(x), int(y))
        cv2.circle(img, c, radius + 2, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(img, c, radius, tuple(int(v) for v in bgr), -1, cv2.LINE_AA)
        cv2.circle(img, c, radius + 2, WHITE, 1, cv2.LINE_AA)


# ---------- cube net ----------
def facelet_kinds(progress: ScanProgress) -> tuple[np.ndarray, np.ndarray]:
    """Display colour (54, 3) and kind per facelet: 0 unseen, 1 inferred, 2 seen.

    An unseen facelet is inferred once there is a legal state: it takes the colour of the
    centre of the face its letter names (the accumulator reports unseen facelets as grey).
    """
    bgr = np.asarray(progress.facelet_bgr, np.uint8).copy()
    seen = np.asarray(progress.facelet_seen, bool)
    kind = np.where(seen, 2, 0)
    if progress.state is not None:
        for i in np.nonzero(~seen)[0]:
            centre = 9 * FACES.index(progress.state[i]) + 4
            if seen[centre]:
                bgr[i], kind[i] = bgr[centre], 1
    bgr[kind == 0] = UNSEEN
    return bgr, kind


@dataclass
class NetLayout:
    """Where the net panel and each facelet go; shared by ``draw_net`` and tests."""

    rect: tuple[int, int, int, int]  # panel x1, y1, x2, y2
    cells: np.ndarray  # (54, 4) x1, y1, x2, y2 per facelet, Kociemba order
    faces: dict[str, tuple[int, int, int, int]]  # face block rectangles
    title_org: tuple[int, int]
    counts_y: int
    cell: int


def net_layout(
    img: np.ndarray, origin: tuple[int, int] | None = None, cell: int | None = None
) -> NetLayout:
    """Net panel geometry; by default in the top-right corner."""
    s = ui_scale(img)
    cell = cell or _px(30, s)
    gap, pad = max(2, cell // 5), _px(12, s)
    step = 3 * cell + gap
    title_h, foot_h = _px(40, s), _px(34, s)
    w, h = 4 * step - gap + 2 * pad, 3 * step - gap + 2 * pad + title_h + foot_h
    if origin is None:
        origin = (img.shape[1] - w - _px(16, s), _px(16, s))
    x0, y0 = origin
    top = y0 + pad + title_h
    cells = np.zeros((54, 4), int)
    faces = {}
    for fi, f in enumerate(FACES):
        col, row = NET_POS[f]
        fx, fy = x0 + pad + col * step, top + row * step
        faces[f] = (fx, fy, fx + 3 * cell, fy + 3 * cell)
        for k in range(9):
            r, c = divmod(k, 3)
            x1, y1 = fx + c * cell, fy + r * cell
            cells[9 * fi + k] = (x1, y1, x1 + cell - 2, y1 + cell - 2)
    return NetLayout(
        (x0, y0, x0 + w, y0 + h), cells, faces, (x0 + pad, y0 + pad), top + 3 * step - gap, cell
    )


def draw_net(
    img: np.ndarray,
    progress: ScanProgress,
    origin: tuple[int, int] | None = None,
    cell: int | None = None,
    highlight: bool = False,
    title: str | None = None,
) -> NetLayout:
    """Unfolded cube net filled from ``progress``: grey = unseen, solid = seen, a smaller
    inset on grey = inferred, orange outline = low confidence. Under it, readings per face.
    ``highlight`` (scan finished) draws it with a green frame."""
    s = ui_scale(img)
    lay = net_layout(img, origin, cell)
    x0, y0, x1, y1 = lay.rect
    panel(img, x0, y0, x1, y1, 0.65)
    frame_col = GREEN if highlight else (110, 110, 110)
    cv2.rectangle(img, (x0, y0), (x1, y1), frame_col, _px(4 if highlight else 1, s))

    n_faces = sum(1 for f in FACES if progress.face_readings.get(f, 0) > 0)
    title = title or ("SCAN COMPLETE" if highlight else f"SCAN  {n_faces}/6 faces")
    fs, ft = 0.75 * s, _px(2, s)
    _, th = text_size(title, fs, ft)
    tx, ty = lay.title_org
    title_col = GREEN if highlight else WHITE
    cv2.putText(img, title, (tx, ty + th - _px(4, s)), FONT, fs, title_col, ft, cv2.LINE_AA)

    bgr, kind = facelet_kinds(progress)
    conf = np.asarray(progress.facelet_confidence, float)
    inset = max(2, lay.cell // 5)
    for i, (cx1, cy1, cx2, cy2) in enumerate(lay.cells):
        colour = tuple(int(v) for v in bgr[i])
        if kind[i] == 1:  # inferred: colour inset on grey, reads as tentative
            cv2.rectangle(img, (cx1, cy1), (cx2, cy2), UNSEEN, -1)
            cv2.rectangle(img, (cx1 + inset, cy1 + inset), (cx2 - inset, cy2 - inset), colour, -1)
        else:
            cv2.rectangle(img, (cx1, cy1), (cx2, cy2), colour, -1)
        if kind[i] > 0 and conf[i] < LOW_CONFIDENCE:
            cv2.rectangle(img, (cx1, cy1), (cx2, cy2), ORANGE, _px(2, s))
    for f, (fx1, fy1, fx2, fy2) in lay.faces.items():
        seen_any = progress.face_readings.get(f, 0) > 0
        cv2.rectangle(img, (fx1 - 1, fy1 - 1), (fx2 - 1, fy2 - 1), WHITE if seen_any else DIM, 1)

    # readings per face, URFDLB, dim while a face has none
    slot = (x1 - x0 - 2 * (tx - x0)) // 6
    for k, f in enumerate(FACES):
        n = progress.face_readings.get(f, 0)
        org = (tx + k * slot, lay.counts_y + _px(26, s))
        cv2.putText(
            img, f"{f} {n}", org, FONT, 0.55 * s, WHITE if n else DIM_TEXT, _px(1.5, s), cv2.LINE_AA
        )
    return lay


# ---------- hint, status ----------
def draw_hint(img: np.ndarray, message: str, colour=WHITE) -> None:
    """One-line instruction, large, centred near the bottom of the frame."""
    if not message:
        return
    s = ui_scale(img)
    fs, ft = 1.1 * s, _px(2.5, s)
    tw, th = text_size(message, fs, ft)
    x = (img.shape[1] - tw) // 2
    y = img.shape[0] - _px(110, s)
    p = _px(14, s)
    panel(img, x - p, y - th - p, x + tw + p, y + p, 0.6)
    cv2.putText(img, message, (x, y - _px(6, s)), FONT, fs, colour, ft, cv2.LINE_AA)


def draw_status(img: np.ndarray, lines: list[tuple[str, tuple]]) -> int:
    """Stacked ``label`` lines at the top left. Returns the y below the last one."""
    s = ui_scale(img)
    y = _px(14, s)
    for i, (text, colour) in enumerate(lines):
        big = i == 0
        y = label(
            img,
            text,
            (_px(14, s), y),
            colour,
            (0.9 if big else 0.55) * s,
            _px(2 if big else 1.5, s),
        ) + _px(6, s)
    return y


def draw_keys(img: np.ndarray, text: str) -> None:
    s = ui_scale(img)
    label(img, text, (_px(14, s), img.shape[0] - _px(46, s)), WHITE, 0.55 * s, _px(1.5, s))


# ---------- completion ----------
def play_sound(path: Path = DONE_SOUND) -> None:
    """Non-blocking system sound (macOS ``afplay``); silently does nothing elsewhere."""
    if sys.platform != "darwin" or not path.exists():
        return
    try:
        subprocess.Popen(
            ["afplay", str(path)], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
    except OSError:
        pass


class CompletionSignal:
    """The moment a scan finishes: a sound, a green border that flashes for ``flash`` seconds
    and a "SCAN COMPLETE" banner that stays until ``reset``. Times are frame timestamps, so
    a saved video shows the same flash as the live window."""

    def __init__(self, flash: float = 1.0, sound: bool = True, text: str = "SCAN COMPLETE"):
        self.flash, self.sound, self.text = flash, sound, text
        self.since: float | None = None

    @property
    def active(self) -> bool:
        return self.since is not None

    def update(self, done: bool, now: float) -> bool:
        """True exactly once: on the first frame ``done`` is true."""
        if not done or self.active:
            return False
        self.since = now
        if self.sound:
            play_sound()
        return True

    def reset(self) -> None:
        self.since = None

    def draw(self, img: np.ndarray, now: float) -> None:
        if self.since is None:
            return
        s = ui_scale(img)
        h, w = img.shape[:2]
        fade = 1.0 - (now - self.since) / self.flash
        if fade > 0:  # border flash: two pulses that fade out
            alpha = fade * (
                0.55 + 0.45 * abs(np.cos(np.pi * (now - self.since) / (self.flash / 2)))
            )
            b = _px(28, s)
            for x1, y1, x2, y2 in (
                (0, 0, w, b),
                (0, h - b, w, h),
                (0, b, b, h - b),
                (w - b, b, w, h - b),
            ):
                panel(img, x1, y1, x2, y2, alpha, GREEN)
        fs, ft = 1.6 * s, _px(4, s)
        tw, th = text_size(self.text, fs, ft)
        x, y = (w - tw) // 2, _px(70, s) + th
        p = _px(18, s)
        panel(img, x - p, y - th - p, x + tw + p, y + p, 0.7, (0, 70, 0))
        cv2.rectangle(img, (x - p, y - th - p), (x + tw + p, y + p), GREEN, _px(3, s))
        cv2.putText(img, self.text, (x, y - _px(8, s)), FONT, fs, WHITE, ft, cv2.LINE_AA)


# ---------- turn tracking ----------
def format_moves(moves: list[TimedMove], width: int) -> list[str]:
    """Move notation wrapped into lines of at most ``width`` characters, oldest first."""
    lines, cur = [], ""
    for m in moves:
        tok = str(m.move)
        if cur and len(cur) + 1 + len(tok) > width:
            lines.append(cur)
            cur = tok
        else:
            cur = f"{cur} {tok}" if cur else tok
    if cur:
        lines.append(cur)
    return lines


def draw_moves(
    img: np.ndarray,
    moves: list[TimedMove],
    tps: float | None,
    origin: tuple[int, int] | None = None,
    max_lines: int = 3,
    width: int = 28,
    title: str = "SOLVE",
) -> tuple[int, int, int, int]:
    """Turn-tracking panel: recent moves in notation (latest highlighted), move count and
    turns per second. Returns the panel rectangle."""
    s = ui_scale(img)
    pad = _px(14, s)
    fs, ft = 0.8 * s, _px(2, s)
    cw, lh = text_size("M" * width, fs, ft)
    lh += _px(10, s)
    big, bt = 1.5 * s, _px(4, s)
    _, bh = text_size("0", big, bt)
    w = cw + 2 * pad
    h = 2 * pad + bh + _px(16, s) + max_lines * lh
    if origin is None:
        origin = (img.shape[1] - w - _px(16, s), img.shape[0] - h - _px(16, s))
    x0, y0 = origin
    panel(img, x0, y0, x0 + w, y0 + h, 0.65)
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), CYAN, _px(1, s))

    tps_text = "--" if tps is None else f"{tps:.1f}"
    y = y0 + pad + bh
    cv2.putText(img, tps_text, (x0 + pad, y), FONT, big, CYAN, bt, cv2.LINE_AA)
    tw, _ = text_size(tps_text, big, bt)
    cv2.putText(
        img, "TPS", (x0 + pad + tw + _px(10, s), y), FONT, 0.6 * s, CYAN, _px(1.5, s), cv2.LINE_AA
    )
    info = f"{title}  {len(moves)} moves"
    iw, _ = text_size(info, 0.6 * s, _px(1.5, s))
    cv2.putText(img, info, (x0 + w - pad - iw, y), FONT, 0.6 * s, WHITE, _px(1.5, s), cv2.LINE_AA)

    y += _px(16, s)
    lines = format_moves(moves, width)[-max_lines:]
    if not lines:
        cv2.putText(
            img,
            "waiting for the first turn",
            (x0 + pad, y + lh - _px(10, s)),
            FONT,
            0.6 * s,
            (160, 160, 160),
            _px(1.5, s),
            cv2.LINE_AA,
        )
    for k, line in enumerate(lines):
        yy = y + (k + 1) * lh - _px(10, s)
        last = k == len(lines) - 1
        if last and " " in line:  # the newest move stands out
            head, tail = line.rsplit(" ", 1)
            cv2.putText(img, head, (x0 + pad, yy), FONT, fs, WHITE, ft, cv2.LINE_AA)
            hw, _ = text_size(head + " ", fs, ft)
            cv2.putText(img, tail, (x0 + pad + hw, yy), FONT, fs, CYAN, ft, cv2.LINE_AA)
        else:
            cv2.putText(
                img, line, (x0 + pad, yy), FONT, fs, CYAN if last else WHITE, ft, cv2.LINE_AA
            )
    return x0, y0, x0 + w, y0 + h
