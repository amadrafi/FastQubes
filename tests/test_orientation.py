import math

import numpy as np

from mlcube.geometry import CUBE_ROTATIONS, canonical_rotation
from mlcube.moves.orientation import (
    N_POSE,
    OrientationTracker,
    angle_between,
    decode,
    encode,
    quarter_turns,
    ray_rotation,
    rotation_vector,
)


def _random(rng):
    return rotation_vector(rng.normal(size=3) * rng.uniform(0, 1.5))


def test_look_alikes_encode_the_same_and_others_do_not():
    rng = np.random.default_rng(0)
    R = _random(rng)
    v = encode(R)
    assert v.shape == (N_POSE,)
    assert np.allclose(encode(R @ CUBE_ROTATIONS), v)
    mirror = np.diag([-1.0, 1, 1])
    assert np.allclose(encode(mirror @ R), encode(mirror @ R @ mirror))  # a mirrored crop
    assert np.linalg.norm(encode(rotation_vector([0, 0, math.pi / 4]) @ R) - v) > 0.5


def test_encoding_distance_does_not_depend_on_the_camera():
    rng = np.random.default_rng(1)
    A, B, C = (_random(rng) for _ in range(3))
    assert math.isclose(np.linalg.norm(encode(A) - encode(B)),
                        np.linalg.norm(encode(C @ A) - encode(C @ B)))  # fmt: skip


def test_decode_finds_the_rotation_even_from_noisy_numbers():
    rng = np.random.default_rng(2)
    for _ in range(40):
        R = canonical_rotation(_random(rng))[0]
        got, misfit = decode(encode(R))
        assert min(angle_between(got, R @ g) for g in CUBE_ROTATIONS) < 1e-3 and misfit < 1e-3
        got, _ = decode(encode(R) + rng.normal(0, 0.05, N_POSE))
        assert min(angle_between(got, R @ g) for g in CUBE_ROTATIONS) < math.radians(8)


def test_ray_rotation_points_at_the_pixel():
    M = ray_rotation(1500, 300, 1400, 1920, 1080)
    d = M @ [0, 0, 1]
    assert math.isclose(d[0] / d[2], (1500 - 960) / 1400)
    assert math.isclose(d[1] / d[2], (300 - 540) / 1400)
    assert np.allclose(ray_rotation(960, 540, 1400, 1920, 1080), np.eye(3))


def _play(steps, hold, fps=60, noise=0.02, rest=0.4, seconds=0.2):
    """Track a cube held at ``hold`` while it turns by each rotation vector in ``steps``."""
    rng, tracker, out, t, R = np.random.default_rng(0), OrientationTracker(), [], 0.0, hold
    for w in [None, *steps]:
        path = [R] * int(rest * fps)
        if w is not None:
            n = int(seconds * fps)
            x = (np.arange(n) + 1) / n
            path = [R @ rotation_vector(np.array(w) * s) for s in x * x * (3 - 2 * x)] + path
            R = R @ rotation_vector(w)
            path[len(path) - int(rest * fps) :] = [R] * int(rest * fps)
        for P in path:
            out += tracker.update(encode(P) + rng.normal(0, noise, N_POSE), t)
            t += 1 / fps
    return tracker, out


TILTED = rotation_vector([math.radians(-35), 0, 0]) @ rotation_vector([0, 0.2, 0.1])


def test_tracker_reports_quarter_turns_of_a_tilted_cube():
    q = math.pi / 2
    tracker, out = _play([[q, 0, 0], [-q, 0, 0]], TILTED)
    assert [(r.axis, r.quarter_turns) for r in out] == [(0, 1), (0, -1)]
    assert np.allclose(tracker.offset, np.eye(3))
    assert 0.3 < out[0].start < out[0].end < 0.75  # it turned from 0.4 to 0.6 s
    _, out = _play([[0, q, 0], [0, 0, 2 * q]], TILTED)
    assert [(r.axis, r.quarter_turns) for r in out][0] == (1, 1) and len(out) == 2


def test_tilting_the_cube_is_not_a_rotation():
    _, out = _play([[math.radians(50), 0, 0], [math.radians(-50), 0, 0]], TILTED)
    assert out == []


def test_quarter_turns_rebuild_every_cube_rotation():
    for g in CUBE_ROTATIONS:
        total = np.eye(3)
        for a, q in quarter_turns(g):
            total = np.round(rotation_vector(np.eye(3)[a] * q * math.pi / 2)) @ total
        assert np.allclose(total, g) and len(quarter_turns(g)) <= 2
