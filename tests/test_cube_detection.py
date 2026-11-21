import numpy as np
import pytest

from mlcube.detection.cube import CubeDetection, CubeDetector, CubeTracker, classify_pixels
from mlcube.detection.face import detect_face
from mlcube.state.cube import SOLVED

from .helpers import FACE_BGR, render_cube, render_face, scrambled


def _iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    area = lambda r: (r[2] - r[0]) * (r[3] - r[1])  # noqa: E731
    return inter / (area(a) + area(b) - inter)


def test_pixel_classes():
    swatch = np.array([[FACE_BGR[f] for f in "RLDFBU"]], np.uint8)
    assert classify_pixels(swatch).tolist() == [[0, 1, 2, 3, 4, 5]]


@pytest.mark.parametrize("state", [SOLVED, scrambled()])
@pytest.mark.parametrize("seed", [0, 1])
def test_detects_cube_corner_view(state, seed):
    img, truth = render_cube(state, seed=seed)
    det = CubeDetector().detect(img)
    assert det is not None
    assert _iou(det.box, truth) > 0.75


def test_detects_cube_next_to_hand():
    img, truth = render_cube(scrambled(), centre=(800, 380), distractor=True)
    det = CubeDetector().detect(img)
    assert det is not None
    assert _iou(det.box, truth) > 0.75


def test_hand_alone_is_not_a_cube():
    img, _ = render_cube(SOLVED, centre=(-1000, -1000), distractor=True)
    assert CubeDetector().detect(img) is None


def test_empty_frame():
    rng = np.random.default_rng(0)
    img = np.clip(rng.normal(95, 8, (720, 1280, 3)), 0, 255).astype(np.uint8)
    assert CubeDetector().detect(img) is None


def test_face_on_cube_guides_face_detection():
    colours = scrambled()[18:27]
    img, corners = render_face(colours)
    cube = CubeDetector().detect(img)
    assert cube is not None
    face = detect_face(img, cube=cube)
    assert face is not None
    assert np.abs(face.corners - corners).max() < 15


def test_tracker_confirm_hold_and_smoothing():
    hull = np.zeros((3, 2), np.int32)
    d1 = CubeDetection((0, 0, 100, 100), hull, 0.9)
    d2 = CubeDetection((20, 20, 120, 120), hull, 0.9)
    tr = CubeTracker(alpha=0.5, confirm=2, hold=2)
    assert tr.update(d1) is None  # not confirmed yet
    assert tr.update(d2).box == (10, 10, 110, 110)  # smoothed
    assert tr.update(None) is not None  # held
    assert tr.lost_frames == 1
    tr.update(None)
    assert tr.update(None) is None  # dropped after hold
    assert tr.update(d1) is None  # needs re-confirming


def test_white_wall_behind_cube_is_not_absorbed():
    img, truth = render_cube(SOLVED)
    img[:, 900:] = (235, 235, 235)  # white wall on the right, runs off-frame
    det = CubeDetector().detect(img)
    assert det is not None
    assert _iou(det.box, truth) > 0.75


def test_overlays_draw_without_error():
    from mlcube.detection.face import candidates_for, evaluate
    from mlcube.viz import draw_cube, draw_debug, draw_face

    img, _ = render_face(scrambled()[18:27])
    detector = CubeDetector()
    cube = detector.detect(img)
    face = detect_face(img, cube=cube)
    out = img.copy()
    draw_debug(out, detector, evaluate(img, candidates_for(img, cube=cube)))
    draw_cube(out, cube)
    draw_face(out, face)
    assert out.shape == img.shape and not np.array_equal(out, img)
