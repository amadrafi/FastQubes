import math

import numpy as np

from mlcube.moves.turns import to_camera_aligned, wrap_angle


def _rot(axis, angle):
    k = np.asarray(axis, float)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def test_wrap_angle():
    assert math.isclose(wrap_angle(0.1), 0.1)
    assert math.isclose(wrap_angle(math.pi / 2 + 0.1), 0.1)
    assert math.isclose(wrap_angle(-math.pi / 2 - 0.1), -0.1)
    assert math.isclose(wrap_angle(math.pi / 4), -math.pi / 4)


def test_identity_pose_keeps_body_axes():
    for body_axis, layer, angle, i in (([1, 0, 0], 1, 0.3, 0), ([0, 0, 1], -1, -0.2, 2)):
        axis, cl, ca = to_camera_aligned(np.eye(3), body_axis, layer, angle)
        assert (axis, cl) == (i, layer)
        assert math.isclose(ca, angle)


def test_axes_follow_the_camera():
    # Body +x points to image left: the body's +x layer is the camera-aligned -x layer,
    # and a right-handed turn about body +x is a left-handed one about camera +x.
    R = _rot([0, 1, 0], math.pi)
    axis, layer, angle = to_camera_aligned(R, [1, 0, 0], 1, 0.3)
    assert (axis, layer) == (0, -1)
    assert math.isclose(angle, -0.3)


def test_turning_layer_moves_where_predicted():
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.normal(size=4)
        q /= np.linalg.norm(q)
        R = _rot(q[1:] / np.linalg.norm(q[1:]), 2 * math.acos(abs(q[0])))
        body_axis = np.eye(3)[rng.integers(3)]
        layer, angle = int(rng.integers(-1, 2)), float(rng.uniform(-0.7, 0.7))
        i, cl, ca = to_camera_aligned(R, body_axis, layer, angle)
        # A piece centre of the turning layer, rotated, seen in the camera frame ...
        piece = body_axis * layer + np.cross(body_axis, np.roll(body_axis, 1))
        moved = R @ _rot(body_axis, angle) @ piece
        # ... equals the same rotation about the camera-aligned axis, in canonical coordinates.
        from mlcube.geometry import CUBE_ROTATIONS, canonical_rotation

        Rc, k = canonical_rotation(R)
        p_can = CUBE_ROTATIONS[k].T @ piece
        assert round(p_can[i]) == cl
        expected = Rc @ _rot(np.eye(3)[i], ca) @ p_can
        assert np.allclose(moved, expected, atol=1e-9)
