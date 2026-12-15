"""Drawing helpers for live overlays."""

from __future__ import annotations

import cv2
import numpy as np

from mlcube.detection.cube import CLASS_BGR, CLASSES, CubeDetection, CubeDetector
from mlcube.detection.face import WARP, FaceDetection

GREEN = (80, 220, 80)
CYAN = (230, 200, 40)
ORANGE = (0, 165, 255)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
GREY = (150, 150, 150)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def label(img, text, org, colour=WHITE, scale=0.6, thickness=1, bg=(0, 0, 0), alpha=0.6):
    """Text with a translucent background box. ``org`` is the top-left corner."""
    (tw, th), base = cv2.getTextSize(text, FONT, scale, thickness)
    x, y = int(org[0]), int(org[1])
    x2, y2 = x + tw + 10, y + th + base + 8
    roi = img[max(0, y) : y2, max(0, x) : x2]
    if roi.size:
        roi[:] = (roi * (1 - alpha) + np.array(bg) * alpha).astype(np.uint8)
    cv2.putText(img, text, (x + 5, y + th + 4), FONT, scale, colour, thickness, cv2.LINE_AA)
    return y2


def _brackets(img, box, colour, thickness=3, frac=0.22):
    x1, y1, x2, y2 = box
    lx, ly = int((x2 - x1) * frac), int((y2 - y1) * frac)
    for (cx, cy), (dx, dy) in (
        ((x1, y1), (1, 1)),
        ((x2, y1), (-1, 1)),
        ((x2, y2), (-1, -1)),
        ((x1, y2), (1, -1)),
    ):
        cv2.line(img, (cx, cy), (cx + dx * lx, cy), colour, thickness, cv2.LINE_AA)
        cv2.line(img, (cx, cy), (cx, cy + dy * ly), colour, thickness, cv2.LINE_AA)


def draw_cube(img: np.ndarray, det: CubeDetection, lost: bool = False) -> None:
    """Corner-bracket box, translucent outline fill, confidence and colour chips."""
    colour = GREY if lost else CYAN
    # Blend inside the hull's bounding box only: a full-frame copy costs ~3 ms at 1080p.
    x, y, w, h = cv2.boundingRect(det.hull.astype(np.int32))
    x, y = max(0, x), max(0, y)
    roi = img[y : y + h, x : x + w]
    if roi.size:
        overlay = roi.copy()
        cv2.fillConvexPoly(overlay, det.hull.astype(np.int32) - [x, y], colour)
        cv2.addWeighted(overlay, 0.12, roi, 0.88, 0, dst=roi)
    cv2.polylines(img, [det.hull.astype(np.int32)], True, colour, 1, cv2.LINE_AA)
    _brackets(img, det.box, colour)

    x1, y1, _, _ = det.box
    text = f"CUBE {det.score * 100:.0f}%" + ("  (lost)" if lost else "")
    y_text = max(0, y1 - 30)
    label(img, text, (x1, y_text), colour, 0.6, 2)

    # colour chips: which cube colours make up the detection
    chips = [c for c in CLASSES if det.colours.get(c, 0) >= 0.06]
    (tw, _), _ = cv2.getTextSize(text, FONT, 0.6, 2)
    cx = x1 + tw + 16
    for c in chips:
        cv2.rectangle(img, (cx, y_text + 6), (cx + 14, y_text + 20), CLASS_BGR[c], -1)
        cv2.rectangle(img, (cx, y_text + 6), (cx + 14, y_text + 20), (0, 0, 0), 1)
        cx += 18


def draw_face(img: np.ndarray, face: FaceDetection, colour=GREEN) -> None:
    """Face outline with its 3x3 grid projected in perspective, plus a sample preview."""
    q = face.corners.astype(np.float32)
    cv2.polylines(img, [q.astype(np.int32)], True, colour, 3, cv2.LINE_AA)
    src = np.float32([[0, 0], [WARP, 0], [WARP, WARP], [0, WARP]])
    m = cv2.getPerspectiveTransform(src, q)
    for k in (1, 2):
        t = k * WARP / 3
        lines = np.float32([[[t, 0], [t, WARP]], [[0, t], [WARP, t]]])
        for seg in cv2.perspectiveTransform(lines.reshape(-1, 1, 2), m).reshape(-1, 2, 2):
            p1, p2 = (tuple(int(v) for v in p) for p in seg)
            cv2.line(img, p1, p2, colour, 1, cv2.LINE_AA)
    # cross out cells that were not uniform (finger, glare)
    for i, ok in enumerate(face.sample.good):
        if ok:
            continue
        r, c = divmod(i, 3)
        cell = np.float32([[c, r], [c + 1, r + 1], [c + 1, r], [c, r + 1]]) * WARP / 3
        pts = cv2.perspectiveTransform(cell.reshape(-1, 1, 2), m).reshape(-1, 2).astype(int)
        cv2.line(img, tuple(pts[0]), tuple(pts[1]), RED, 2)
        cv2.line(img, tuple(pts[2]), tuple(pts[3]), RED, 2)


def draw_face_preview(img, face: FaceDetection, origin=(10, 10), size=24) -> None:
    for i, col in enumerate(face.sample.bgr):
        r, c = divmod(i, 3)
        x, y = origin[0] + c * size, origin[1] + r * size
        cv2.rectangle(img, (x, y), (x + size - 2, y + size - 2), tuple(int(v) for v in col), -1)
        if not face.sample.good[i]:
            cv2.line(img, (x, y), (x + size - 2, y + size - 2), RED, 2)


def draw_debug(
    img: np.ndarray, detector: CubeDetector, face_candidates: list[FaceDetection] | None = None
) -> None:
    """Colour-class mask inset, every cube region with its verdict, every face candidate."""
    h, w = img.shape[:2]
    inv = 1.0 / detector.last_scale
    for r in detector.last_regions:
        if r.area_frac < 0.002:
            continue
        hull = (r.hull * inv).astype(np.int32)
        col = GREEN if r.accepted else RED
        cv2.polylines(img, [hull], True, col, 1, cv2.LINE_AA)
        x, y = hull.min(0)
        label(img, f"{r.reason} g={r.groups} s={r.solidity:.2f}", (x, y + 2), col, 0.4)

    for fc in face_candidates or []:
        reason = fc.sample.reject_reason or "FACE"
        col = GREEN if not fc.sample.reject_reason else ORANGE
        cv2.polylines(img, [fc.corners.astype(np.int32)], True, col, 1, cv2.LINE_AA)
        x, y = fc.corners.max(0).astype(int)
        label(img, reason, (x - 120, y - 24), col, 0.4)

    if detector.last_labels is not None:
        lbl = detector.last_labels
        palette = np.array([CLASS_BGR[c] for c in CLASSES] + [(0, 0, 0)], np.uint8)
        mask = palette[np.where(lbl < 0, len(CLASSES), lbl)]
        iw = w // 4
        ih = int(mask.shape[0] * iw / mask.shape[1])
        inset = cv2.resize(mask, (iw, ih), interpolation=cv2.INTER_NEAREST)
        img[10 : 10 + ih, w - iw - 10 : w - 10] = inset
        cv2.rectangle(img, (w - iw - 10, 10), (w - 10, 10 + ih), WHITE, 1)
        label(img, "colour classes", (w - iw - 10, 12 + ih), WHITE, 0.45)
