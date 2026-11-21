import numpy as np

from mlcube.geometry import CORNERS, CUBE_ROTATIONS, canonical_corners, canonical_rotation


def _random_rotation(rng):
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q *= np.sign(np.diag(r))
    return q if np.linalg.det(q) > 0 else -q


def test_24_distinct_rotations_map_corners_to_corners():
    assert CUBE_ROTATIONS.shape == (24, 3, 3)
    assert len({m.tobytes() for m in CUBE_ROTATIONS}) == 24
    corner_set = {tuple(c) for c in CORNERS}
    for g in CUBE_ROTATIONS:
        assert np.isclose(np.linalg.det(g), 1)
        assert {tuple(c) for c in CORNERS @ g.T} == corner_set


def test_canonical_labels_ignore_which_symmetric_pose_was_given():
    rng = np.random.default_rng(0)
    K, t = (900, 900, 640, 360), np.array([0.5, -0.3, 20.0])
    for _ in range(20):
        R = _random_rotation(rng)
        ref = canonical_corners(R, t, K)
        for g in CUBE_ROTATIONS:
            assert np.allclose(canonical_corners(R @ g, t, K), ref)


def test_canonical_pose_is_within_the_symmetry_cell():
    rng = np.random.default_rng(1)
    for _ in range(50):
        Rc, _ = canonical_rotation(_random_rotation(rng))
        # closest to the camera axes: no body axis is turned past its neighbours
        assert np.trace(Rc) >= max(np.trace(Rc @ g) for g in CUBE_ROTATIONS) - 1e-9
        assert (np.diag(Rc) > 0).sum() >= 2
