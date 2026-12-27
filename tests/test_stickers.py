"""Every sticker in view, through the cube's pose (``mlcube.moves.stickers``)."""

import cv2
import numpy as np
import pytest

from mlcube.moves import stickers as K
from mlcube.moves.facing import _CELL_STD_MAX, Look, _cells, _sample
from mlcube.moves.hold import Hold
from mlcube.moves.view import SolverView
from mlcube.state.cube import FACES, apply_move

from .helpers import FACE_BGR, scrambled

OVERHEAD, FACING = SolverView("overhead"), SolverView("facing")
SIZE = (1920, 1080)
HOLD = Hold("D", "R")


def _pose(pitch: float = 35, yaw: float = 0, roll: float = 0, at=(1.0, 0.5, 14.0)) -> K.Pose:
    """The main face leaning up by ``pitch`` degrees, the cube turned by ``yaw`` and rolled."""
    turns = [cv2.Rodrigues(np.radians(v) * np.array(a, float))[0]
             for v, a in ((roll, (0, 0, 1)), (yaw, (0, 1, 0)), (-pitch, (1, 0, 0)))]  # fmt: skip
    return K.Pose(turns[0] @ turns[1] @ turns[2], np.array(at), K.FOCAL * SIZE[0],
                  np.array(SIZE) / 2, 0.0)  # fmt: skip


def _picture(held: str, pose: K.Pose, view: SolverView = OVERHEAD):
    """The cube drawn in ``pose``, its box, and what ``facing.look`` would find of it."""
    image = np.full((SIZE[1], SIZE[0], 3), 60, np.uint8)
    cells = _cells(view)
    centres, _, _ = K._grids()
    along = np.array([[1, 0, 0], [0, 1, 0], [1, 0, 0], [0, 1, 0]], float)
    faces = [(np.array([[c % 3 - 1, c // 3 - 1, 0] for c in range(9)], float), (1, 0, 0),
              (0, 1, 0), (0, 0, -1), cells[0])]  # fmt: skip
    faces += [(centres[e], along[e], (0, 0, 1), K._NORMALS[e], cells[1 + e]) for e in range(4)]
    for middle, a, b, normal, places in faces:
        a, b = np.array(a, float), np.array(b, float)
        if ((middle @ pose.R.T + pose.t) @ (pose.R @ np.array(normal, float))).mean() >= 0:
            continue
        # dark core, then pieces with their corners cut off: the junctions show as dark spots
        square = [(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]
        piece = [(-0.33, -0.48), (0.33, -0.48), (0.48, -0.33), (0.48, 0.33),
                 (0.33, 0.48), (-0.33, 0.48), (-0.48, 0.33), (-0.48, -0.33)]  # fmt: skip
        for around, colours in ((square, None), (piece, FACE_BGR)):
            for c, place in zip(middle, places, strict=True):
                shape = np.round(pose.project([c + i * a + j * b for i, j in around]))
                fill = (25, 25, 25) if colours is None else colours[held[place]]
                cv2.fillPoly(image, [shape.astype(np.int32)], fill)
    corners = pose.project(K._FACE).astype(np.float32)
    outline = pose.project(K._BOX)
    lab, std = _sample(image, corners)
    return image, Look(corners, lab, std < _CELL_STD_MAX), (*outline.min(0), *outline.max(0))


def _see(held: str, pose: K.Pose, view: SolverView = OVERHEAD) -> K.Seen:
    return K.see(*_picture(held, pose, view))


@pytest.mark.parametrize("angles", [(35, 0, 0), (50, 20, 15), (20, -25, -30), (-30, 15, 5)])
def test_the_pose_is_found_from_the_face_and_the_box(angles):
    pose = _pose(*angles)
    outline = pose.project(K._BOX)
    found = K.fit_pose(pose.project(K._FACE), (*outline.min(0), *outline.max(0)), SIZE)
    assert np.abs(found.project(K._BOX) - outline).max() < 2  # px, of a cube 300 px wide
    assert (found.lean > 0) == (angles[0] > 0)


def test_no_pose_from_a_face_without_size():
    assert K.fit_pose(np.zeros((4, 2)), (0, 0, 10, 10), SIZE) is None


@pytest.mark.parametrize("angles", [(45, 0, 0), (45, 25, 20), (40, -30, -25)])
def test_every_sticker_in_view_is_read_however_the_cube_is_turned(angles):
    """The strip beside the face, cut straight, is wrong as soon as the cube is not square."""
    held = HOLD.orient(scrambled())
    seen = [_see(held, _pose(*angles))] * 6
    got, view = K.sightings(np.arange(6) / 30, seen, OVERHEAD, scrambled())
    assert view == OVERHEAD and len(got) == 5  # the first has nothing to be compared with
    faces = got[-1].facelets
    known = np.flatnonzero(np.isfinite(faces[:, 0]))
    assert set(range(9)) <= set(known) and set(range(45, 54)) <= set(known)  # top and back
    assert (len(known) > 18) == (angles[1] != 0)  # and the third face when it shows
    assert "".join(FACES[k] for k in faces[known].argmax(1)) == "".join(held[i] for i in known)
    assert got[-1].hold == HOLD and got[-1].up_logp is not None


def test_a_camera_named_wrong_is_put_right():
    held = HOLD.orient(scrambled())
    seen = [_see(held, _pose(45))] * 24  # the top, leaning up: the camera is above
    got, view = K.sightings(np.arange(24) / 30, seen, FACING, scrambled())
    assert view.name == "overhead" and got[-1].hold == HOLD
    level = [_see(held, _pose(-40), FACING)] * 24  # the back, the top showing above it
    got, view = K.sightings(np.arange(24) / 30, level, OVERHEAD, scrambled())
    assert view.name == "facing" and got[-1].hold == HOLD


def test_a_camera_straight_above_keeps_the_view_it_was_given():
    held = HOLD.orient(scrambled())
    seen = [_see(held, _pose(-8))] * 24
    assert K.sightings(np.arange(24) / 30, seen, OVERHEAD)[1] == OVERHEAD
    behind = SolverView("behind")  # nothing to choose from
    assert K.sightings(np.arange(24) / 30, seen, behind)[1] == behind


def test_only_what_looks_the_same_for_a_moment_is_reported():
    first = HOLD.orient(scrambled())
    then = apply_move(first, "R")
    a, b = _see(first, _pose(45)), _see(then, _pose(45))
    times = np.arange(12) / 60
    got, _ = K.sightings(times, [a] * 6 + [b] * 6, OVERHEAD, scrambled())
    # At 60 frames a second two in a row are 17 ms: too short; and none across the turn.
    assert [round(s.time * 60) for s in got] == [2, 3, 4, 5, 8, 9, 10, 11]
    got, _ = K.sightings(times, [a, None] * 6, OVERHEAD, scrambled())
    assert [round(s.time * 60) for s in got] == [2, 4, 6, 8, 10]


def test_colours_are_learned_from_the_scramble():
    """In warm light orange looks red: the scramble shows which is which here."""
    state = scrambled()
    held = HOLD.orient(state)
    image, look, box = _picture(held, _pose(45))
    warm = np.clip(image * np.array([0.8, 0.95, 1.05]), 0, 255).astype(np.uint8)
    lab, std = _sample(warm, look.corners)
    seen = [K.see(warm, Look(look.corners, lab, std < _CELL_STD_MAX), box)] * 8
    palette = K.palette_of(seen, state, (OVERHEAD, FACING))
    for k, place in enumerate(_cells(OVERHEAD)[0]):
        assert np.abs(palette[FACES.index(held[place])] - lab[k]).max() < 1
    assert (K.palette_of(seen, None, (OVERHEAD,)) == K.DEFAULT_PALETTE).all()
