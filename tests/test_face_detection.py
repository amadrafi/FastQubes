import numpy as np
import pytest

from mlcube.detection.face import detect_face, order_corners, quad_candidates
from mlcube.state.cube import FACES

from .helpers import FACE_BGR, render_face, scrambled

FACE_COLOURS = scrambled()[18:27]  # a mixed-colour face


def _nearest_face(bgr):
    return min(FACE_BGR, key=lambda f: np.linalg.norm(np.array(FACE_BGR[f]) - bgr))


def test_order_corners():
    pts = np.array([[10, 90], [90, 10], [10, 10], [90, 90]], np.float32)
    assert order_corners(pts).tolist() == [[10, 10], [90, 10], [90, 90], [10, 90]]


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_detects_stickerless_face(seed):
    img, true_corners = render_face(FACE_COLOURS, seed=seed)
    det = detect_face(img)
    assert det is not None
    assert np.abs(det.corners - true_corners).max() < 12  # px
    assert det.sample.good.all()
    read = "".join(_nearest_face(b) for b in det.sample.bgr)
    assert read == FACE_COLOURS


def test_detects_solved_face():
    img, _ = render_face("F" * 9)
    det = detect_face(img)
    assert det is not None
    assert {_nearest_face(b) for b in det.sample.bgr} == {"F"}


def test_no_face_in_empty_frame():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(90, 6, (720, 1280, 3)), 0, 255).astype(np.uint8)
    assert detect_face(img) is None
    assert quad_candidates(img) == []


def test_guide_mode_reads_centred_face():
    # face_px chosen to match the guide box (45% of frame height)
    img, _ = render_face(FACE_COLOURS, face_px=324, skew=0.0)
    det = detect_face(img, guide=True)
    assert det is not None
    assert "".join(_nearest_face(b) for b in det.sample.bgr) == FACE_COLOURS


def test_all_face_colours_distinguishable():
    assert len({_nearest_face(np.array(FACE_BGR[f])) for f in FACES}) == 6
