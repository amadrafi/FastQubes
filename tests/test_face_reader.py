import cv2
import numpy as np
import pytest

from mlcube.detection.cube import CubeDetection
from mlcube.detection.face_reader import FaceReader, ReaderConfig, order_clockwise

from .helpers import FACE_BGR, render_face, scrambled

FACE = scrambled()[18:27]  # mixed colours, no rotational symmetry
OTHER = scrambled()[0:9]


def _pieces(colours: str, w: int, h: int, logo: bool = False) -> np.ndarray:
    """A stickerless face, flat: rounded pieces on the dark core, so the four inner
    junctions show as dark spots as on a real speed cube."""
    img = np.full((h, w, 3), 25, np.uint8)
    cw, ch = w / 3, h / 3
    for i, c in enumerate(colours):
        r, col = divmod(i, 3)
        x1, y1 = col * cw + 0.012 * cw, r * ch + 0.012 * ch  # thin seams, as on real cubes
        x2, y2 = (col + 1) * cw - 0.012 * cw, (r + 1) * ch - 0.012 * ch
        rad = int(0.28 * min(cw, ch))
        colour = FACE_BGR[c]
        cv2.rectangle(img, (int(x1 + rad), int(y1)), (int(x2 - rad), int(y2)), colour, -1)
        cv2.rectangle(img, (int(x1), int(y1 + rad)), (int(x2), int(y2 - rad)), colour, -1)
        for cx, cy in (
            (x1 + rad, y1 + rad),
            (x2 - rad, y1 + rad),
            (x2 - rad, y2 - rad),
            (x1 + rad, y2 - rad),
        ):
            cv2.circle(img, (int(cx), int(cy)), rad, colour, -1, cv2.LINE_AA)
    if logo:  # dark logo in the middle of the centre cap
        cv2.circle(img, (w // 2, h // 2), int(0.17 * min(cw, ch)), (120, 60, 20), -1)
    return img


def _place(flat: np.ndarray, angle: float, scale: float = 1.0, seed: int = 0):
    """Rotate ``flat`` about its centre (with a little perspective) onto a noisy 720p frame.
    Returns the frame, the homography and a learned-style axis-aligned box around it."""
    rng = np.random.default_rng(seed)
    h, w = flat.shape[:2]
    a = np.deg2rad(angle)
    rot = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = (src - [w / 2, h / 2]) * scale @ rot.T + [640, 360]
    dst[1] += [6, 3]  # mild perspective
    m = cv2.getPerspectiveTransform(src, dst.astype(np.float32))
    bg = np.clip(rng.normal(95, 6, (720, 1280, 3)), 0, 255).astype(np.uint8)
    warped = cv2.warpPerspective(flat, m, (1280, 720))
    mask = cv2.warpPerspective(np.full((h, w), 255, np.uint8), m, (1280, 720))
    img = np.where(mask[..., None] > 127, warped, bg)
    x1, y1 = dst.min(0) - 12
    x2, y2 = dst.max(0) + 12
    box = tuple(int(v) for v in (x1, y1, x2, y2))
    hull = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]])
    return img, m, CubeDetection(box, hull.astype(np.int32), 0.9)


def _read(bgr: np.ndarray) -> str:
    return "".join(
        min(FACE_BGR, key=lambda f: np.linalg.norm(np.array(FACE_BGR[f]) - c)) for c in bgr
    )


def _rotations(colours: str) -> list[str]:
    grid = np.array(list(colours)).reshape(3, 3)
    return ["".join(np.rot90(grid, k).ravel()) for k in range(4)]


@pytest.mark.parametrize("angle", [0, 25, -30, 45])
def test_reads_rotated_face_from_junctions(angle):
    img, m, cube = _place(_pieces(FACE, 300, 300), angle)
    reader = FaceReader()
    reading = reader.read(img, cube, timestamp=1.5)
    assert reading is not None and reader.last_source == "junctions"
    assert reading.timestamp == 1.5
    assert reading.good.all()
    # any in-plane rotation is fine (the accumulator resolves it), a mirror is not
    assert _read(reading.bgr) in _rotations(FACE)
    true = cv2.perspectiveTransform(np.float32([[[0, 0], [300, 0], [300, 300], [0, 300]]]), m)[0]
    err = min(np.abs(np.roll(reading.corners, k, 0) - true).max() for k in range(4))
    assert err < 0.06 * 300


def test_reading_corners_start_top_left():
    img, _, cube = _place(_pieces(FACE, 300, 300), 10)
    reading = FaceReader().read(img, cube)
    assert reading is not None
    assert _read(reading.bgr) == FACE  # a slight tilt keeps the face's own orientation
    tl = reading.corners[0]
    assert tl[0] < reading.corners[:, 0].mean() and tl[1] < reading.corners[:, 1].mean()


def test_logo_on_centre_cap():
    img, _, cube = _place(_pieces(FACE, 300, 300, logo=True), 20)
    reading = FaceReader().read(img, cube)
    assert reading is not None
    assert reading.good[4]
    assert _read(reading.bgr)[4] == FACE[4]


def test_one_colour_face():
    img, _, cube = _place(_pieces("U" * 9, 300, 300), 15)
    reading = FaceReader().read(img, cube)
    assert reading is not None
    assert set(_read(reading.bgr)) == {"U"}


def test_prefers_a_real_face_over_a_straddle():
    """A steep top face above a front face whose lower rows are under fingers. Four
    junctions from the two faces make a bigger quad than the top face's own, but its middle
    cells mix two faces, so the most uniform candidate (the top face) must win."""
    top = cv2.resize(_pieces(OTHER, 300, 300), (300, 110))
    front = _pieces(FACE, 300, 300)
    front[110:] = (150, 175, 215)  # fingers
    flat = np.vstack([top, np.full((6, 300, 3), 25, np.uint8), front])
    img, _, cube = _place(flat, 8)
    reading = FaceReader().read(img, cube)
    assert reading is not None
    assert _read(reading.bgr) in _rotations(OTHER)
    by_size = FaceReader(ReaderConfig(uniformity=1e9)).read(img, cube)  # size alone: fooled
    assert by_size is not None and _read(by_size.bgr) not in _rotations(OTHER)


def test_small_cube_far_away():
    img, _, cube = _place(_pieces(FACE, 300, 300), 30, scale=0.4)
    reading = FaceReader().read(img, cube)
    assert reading is not None
    assert _read(reading.bgr) in _rotations(FACE)


def test_falls_back_to_edges_without_junctions():
    img, corners = render_face(FACE)  # flat colours, no dark core between pieces
    x1, y1 = corners.min(0) - 20
    x2, y2 = corners.max(0) + 20
    box = (int(x1), int(y1), int(x2), int(y2))
    cube = CubeDetection(box, np.array([[box[0], box[1]], [box[2], box[3]]], np.int32), 0.9)
    reader = FaceReader()
    reading = reader.read(img, cube)
    assert reading is not None and reader.last_source == "edges"
    assert _read(reading.bgr) == FACE


def test_nothing_to_read():
    reader = FaceReader()
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(90, 6, (720, 1280, 3)), 0, 255).astype(np.uint8)
    box = (500, 200, 800, 500)
    cube = CubeDetection(box, np.array([[500, 200], [800, 500]], np.int32), 0.9)
    assert reader.read(img, cube) is None
    assert reader.read(img, None) is None
    assert reader.last is None


def test_order_clockwise_keeps_a_diamond_a_rotation():
    diamond = np.float32([[50, 0], [100, 50], [50, 100], [0, 50]])
    for k in range(4):
        q = order_clockwise(np.roll(diamond, k, 0)[::-1])  # any input order
        # clockwise on screen (y down): positive cross products
        e = np.roll(q, -1, 0) - q
        assert (e[:, 0] * np.roll(e, -1, 0)[:, 1] - e[:, 1] * np.roll(e, -1, 0)[:, 0] > 0).all()
        assert np.allclose(q[0], [0, 50]) or np.allclose(q[0], [50, 0])
