import numpy as np
import pytest

from mlcube.detection.face import FaceDetection, FaceSample
from mlcube.state.scanner import FACE_ORDER, FaceScanner

from .helpers import face_strings, scrambled, state_to_lab


def _detection(lab9: np.ndarray, std: float = 2.0) -> FaceDetection:
    return FaceDetection(np.zeros((4, 2), np.float32), FaceSample(lab9, np.full(9, std), lab9))


def test_capture_requires_stable_buffer():
    sc = FaceScanner(buffer=8, stable_min=6)
    lab = state_to_lab("U" * 9)
    for _ in range(5):
        sc.update(_detection(lab))
    assert not sc.stable
    assert not sc.capture()
    sc.update(_detection(lab))
    assert sc.stable
    assert sc.capture()
    assert sc.next_face == "R"
    assert len(sc.history) == 0  # buffer cleared after capture


def test_full_scan_reconstructs_state():
    state = scrambled()
    faces = face_strings(state)
    sc = FaceScanner()
    for i, f in enumerate(FACE_ORDER):
        assert sc.next_face == f
        for k in range(8):
            sc.update(_detection(state_to_lab(faces[f], noise=3.0, seed=10 * i + k)))
        assert sc.capture()
    assert sc.done
    assert sc.result()["state"] == state


def test_skip_face_and_occluded_cell():
    state = scrambled()
    faces = face_strings(state)
    sc = FaceScanner()
    for f in FACE_ORDER:
        if f == "B":
            sc.skip()
            continue
        lab = state_to_lab(faces[f])
        std = np.full(9, 2.0)
        if f == "F":
            std[0] = 40.0  # finger over F1 in every frame
        for _ in range(8):
            sc.update(FaceDetection(np.zeros((4, 2), np.float32), FaceSample(lab, std, lab)))
        sc.capture()
    assert not sc.seen["F"][0]
    res = sc.result()
    assert res["state"] == state
    assert 18 in res["filled"]  # F1


def test_result_before_done_raises():
    with pytest.raises(RuntimeError):
        FaceScanner().result()


def test_reset():
    sc = FaceScanner()
    sc.skip()
    sc.reset()
    assert sc.next_face == "U" and not sc.lab
