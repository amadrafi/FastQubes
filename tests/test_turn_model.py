import math

import numpy as np
import pytest

from mlcube.detection.cube import CubeDetection
from mlcube.moves.turn_model import (
    GREY,
    N_OUT,
    class_axis_layer,
    class_index,
    crop_cube,
    d4_image,
    d4_label,
    d4_matrix,
    decode_angle,
    decode_outputs,
    encode_angle,
    history,
    playback,
    square_around,
    to_input,
    turning_target,
)
from mlcube.moves.turns import to_camera_aligned


def _rot(axis, angle):
    k = np.asarray(axis, float)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def _random_pose(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    return _rot(q[1:] / np.linalg.norm(q[1:]), 2 * math.acos(abs(q[0])))


# ----------------------------------------------------------------------------- crops
def test_crop_maps_box_to_centre():
    frame = np.zeros((200, 300, 3), np.uint8)
    frame[50:90, 100:140] = 255  # a 40 px "cube"
    crop = crop_cube(frame, (100, 50, 140, 90), size=50, margin=1.25)  # side 50: 1:1
    assert crop.shape == (50, 50, 3)
    assert (crop[5:45, 5:45] == 255).all()
    assert (crop[:5] == 0).all() and (crop[:, 45:] == 0).all()


def test_crop_square_uses_longer_side_and_pads_grey():
    cx, cy, side = square_around((0, 0, 40, 20), margin=1.5)
    assert (cx, cy, side) == (20, 10, 60)
    frame = np.full((100, 100, 3), 255, np.uint8)
    crop = crop_cube(frame, (0, 0, 40, 20), size=60, margin=1.5)
    assert (crop[:20, :10] == GREY).all()  # above and left of the frame
    assert (crop[30:, 20:] == 255).all()


def test_crop_resizes():
    frame = np.zeros((720, 1280, 3), np.uint8)
    frame[100:500, 200:600] = 200
    crop = crop_cube(frame, (200, 100, 600, 500), size=160, margin=1.25)
    assert crop.shape == (160, 160, 3)
    assert (crop[20:140, 20:140] == 200).all()


# ---------------------------------------------------------------------------- labels
def test_class_index_round_trip():
    seen = set()
    for axis in range(3):
        for layer in (-1, 0, 1):
            k = class_index(axis, layer)
            seen.add(k)
            assert class_axis_layer(k) == (axis, layer)
    assert seen == set(range(9))


def test_angle_encoding_round_trip():
    for a in np.linspace(-math.pi / 4, math.pi / 4, 37, endpoint=False):
        assert math.isclose(decode_angle(*encode_angle(a)), a, abs_tol=1e-9)
    # +-45 degrees look the same, and encode to the same point.
    assert np.allclose(encode_angle(math.pi / 4), encode_angle(-math.pi / 4))
    assert math.isclose(decode_angle(*encode_angle(math.pi / 4)), -math.pi / 4, abs_tol=1e-9)


def test_turning_target_ramps_around_5_degrees():
    r = math.radians
    assert turning_target(0.0) == 0 and turning_target(r(2.9)) == 0
    assert math.isclose(turning_target(r(5)), 0.5)
    assert math.isclose(turning_target(r(-5)), 0.5)
    assert turning_target(r(7.1)) == 1 and turning_target(r(44)) == 1


# --------------------------------------------------------------- flips and rotations
def test_d4_image_moves_pixels_as_its_matrix():
    img = np.zeros((9, 9, 3), np.uint8)
    img[4 + 1, 4 + 3] = 255  # offset (x=3, y=1) from the centre
    for k in range(8):
        out = d4_image(img, k)
        y, x = np.argwhere(out[..., 0] == 255)[0]
        assert np.allclose([x - 4, y - 4], d4_matrix(k)[:2, :2] @ [3, 1])


@pytest.mark.parametrize("k", range(8))
def test_d4_label_matches_transformed_scene(k):
    """The label of the flipped / rotated crop equals the label computed from the transformed
    3D scene. A mirror image is the scene of a mirrored cube: body reflection M keeps the
    pose proper, and conjugating a turn by M reverses its sense."""
    rng = np.random.default_rng(k)
    a = d4_matrix(k)
    for _ in range(30):
        R = _random_pose(rng)
        body_axis = np.eye(3)[rng.integers(3)]
        layer, angle = int(rng.integers(-1, 2)), float(rng.uniform(-0.7, 0.7))
        label = to_camera_aligned(R, body_axis, layer, angle)
        if np.linalg.det(a) > 0:
            expected = to_camera_aligned(a @ R, body_axis, layer, angle)
        else:
            m = np.diag([-1.0, 1, 1])
            n = m @ body_axis  # +-e_j
            j = int(np.argmax(np.abs(n)))
            s = int(np.sign(n[j]))
            # Rot_{Mn}(-angle) written about +e_j: layer at s * layer, angle -s * angle.
            expected = to_camera_aligned(a @ R @ m, np.eye(3)[j], s * layer, -s * angle)
        got = d4_label(k, *label)
        assert got[:2] == expected[:2]
        assert math.isclose(got[2], expected[2], abs_tol=1e-9)


def test_d4_label_identity_and_involutions():
    for k in (0, 1, 2, 3, 4):
        a = d4_matrix(k)
        if np.allclose(a @ a, np.eye(3)):
            for label in ((0, 1, 0.3), (1, -1, -0.2), (2, 0, 0.6)):
                back = d4_label(k, *d4_label(k, *label))
                assert back[:2] == label[:2] and math.isclose(back[2], label[2])
    assert d4_label(0, 1, -1, 0.25) == (1, -1, 0.25)


# ------------------------------------------------------------------- model outputs
def test_decode_outputs_picks_axis_layer_and_its_angle():
    out = np.zeros(N_OUT)
    out[0] = 2.0
    out[1 + class_index(2, -1)] = 5.0
    k = class_index(2, -1)
    out[10:12] = encode_angle(-0.6)  # another class's angle: must be ignored
    out[10 + 2 * k : 12 + 2 * k] = encode_angle(0.3)
    est = decode_outputs(out, timestamp=1.25)
    assert (est.axis, est.layer) == (2, -1)
    assert math.isclose(est.angle, 0.3, abs_tol=1e-9)
    assert math.isclose(est.turning, 1 / (1 + math.exp(-2)))
    assert est.axis_layer_probs.shape == (3, 3)
    assert math.isclose(est.axis_layer_probs.sum(), 1.0)
    assert math.isclose(est.confidence, est.axis_layer_probs[2, 0])
    assert est.timestamp == 1.25


def test_turn_model_predicts_with_a_tiny_random_net():
    pytest.importorskip("torch")
    from mlcube.moves.turn_model import TurnModel, build_net

    model = TurnModel(build_net("tiny", size=64), size=64, device="cpu")
    frame = np.random.default_rng(0).integers(0, 255, (360, 640, 3), np.uint8)
    box = (300, 100, 380, 190)
    det = CubeDetection(box, np.array([[300, 100], [380, 100], [380, 190], [300, 190]]), 0.9)
    assert model.raw([model.crop(frame, det)]).shape == (1, N_OUT)
    est = model.predict(frame, det, timestamp=2.0)
    assert est.timestamp == 2.0
    assert 0 <= est.turning <= 1
    assert est.axis in (0, 1, 2) and est.layer in (-1, 0, 1)
    assert -math.pi / 4 <= est.angle < math.pi / 4
    assert math.isclose(est.axis_layer_probs.sum(), 1.0, rel_tol=1e-6)
    assert math.isclose(est.confidence, est.axis_layer_probs.max())


# --------------------------------------------------------------- several frames as input
OFFSETS = (0.0, 1 / 30, 2 / 30)


def test_history_picks_frames_by_time():
    at_60 = [i / 60 for i in range(6)]
    assert history(at_60, at_60[-1], OFFSETS) == [5, 3, 1]
    at_40 = [i / 40 for i in range(6)]  # 33 ms back is nearest to one frame, 67 ms to three
    assert history(at_40, at_40[-1], OFFSETS) == [5, 4, 2]
    assert history([1.0], 1.0, OFFSETS) == [0, 0, 0]  # nothing earlier: a still cube
    assert history([0.0, 1.0], 1.0, OFFSETS) == [1, 1, 1]  # the older frame is too far back


def test_to_input_swaps_channels_within_each_frame():
    stack = np.arange(6, dtype=np.uint8).reshape(1, 1, 6)  # two frames, BGR BGR
    assert np.allclose(to_input(stack)[0, :, 0, 0] * 255, [2, 1, 0, 5, 4, 3])


def test_multi_frame_model_stacks_earlier_frames_with_the_current_box():
    pytest.importorskip("torch")
    from mlcube.moves.turn_model import TurnModel, build_net

    net = build_net("tiny", size=64, frames=3)
    model = TurnModel(net, size=64, device="cpu", offsets=OFFSETS)
    det = CubeDetection((300, 100, 380, 190), np.zeros((4, 2), np.int32), 0.9)
    frames = [np.full((360, 640, 3), v, np.uint8) for v in range(10, 18)]
    for i, f in enumerate(frames):
        model.predict(f, det, i / 60)
    crop = model.crop(frames[-1], det)
    assert crop.shape == (64, 64, 9)
    assert [int(crop[0, 0, 3 * j]) for j in range(3)] == [17, 15, 13]
    assert len(model._recent) <= 6  # only as many full frames as the offsets need
    model.predict(frames[0], det, 0.0)  # the clock went back: a new clip
    assert [int(model.crop(frames[0], det)[0, 0, 3 * j]) for j in range(3)] == [10, 10, 10]


def test_extra_frames_start_without_effect_on_the_backbone():
    torch = pytest.importorskip("torch")
    pytest.importorskip("ultralytics")
    from mlcube.moves.turn_model import build_net

    conv = build_net("yolo11n_p4", size=64, frames=3).backbone[0].conv
    assert conv.weight.shape[1] == 9
    assert torch.count_nonzero(conv.weight[:, 3:]) == 0 and conv.weight[:, :3].abs().sum() > 0


def test_playback_backwards_and_faster():
    times = [0.0, 0.02, 0.03, 0.05, 0.07, 0.08]
    order, stamps = playback(times, 1, True)
    assert order == [5, 4, 3, 2, 1, 0]
    assert np.allclose(stamps, [0, 0.01, 0.03, 0.05, 0.06, 0.08])  # same gaps, reversed
    order, stamps = playback([i / 60 for i in range(9)], 2, False)
    assert order == [0, 2, 4, 6, 8] and np.allclose(stamps, [i / 60 for i in range(5)])
    order, stamps = playback([i / 60 for i in range(9)], 2, True)
    assert order == [8, 6, 4, 2, 0] and np.allclose(stamps, [i / 60 for i in range(5)])
