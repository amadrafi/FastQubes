import cv2
import numpy as np
import pytest

from mlcube.detection.cube import CubeDetection
from mlcube.moves.facing import (
    MAIN,
    SIDE,
    FacingTracker,
    Look,
    _cells,
    colour_logp,
    reconcile,
)
from mlcube.moves.hold import HOLDS, Hold, Sighting
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import SolverView
from mlcube.state.cube import FACES, SOLVED, apply_sequence

from .helpers import FACE_BGR, scrambled

OVERHEAD, FACING = SolverView("overhead"), SolverView("facing")
PALETTE = np.array(
    [cv2.cvtColor(np.uint8([[FACE_BGR[f]]]), cv2.COLOR_BGR2LAB)[0, 0] for f in FACES], float
)


def _lab(colours: str, gain: float = 1.0) -> np.ndarray:
    lab = PALETTE[[FACES.index(c) for c in colours]].copy()
    lab[:, 0] *= gain
    lab[:, 1:] = 128 + (lab[:, 1:] - 128) * gain
    return lab


def _look(held: str, view=OVERHEAD, edge: int = 2, side_gain: float = 0.7) -> Look:
    """What the camera would read of a held cube (facelets as held), cell by cell."""
    cells = _cells(view)
    main = "".join(held[i] for i in cells[0])
    look = Look(np.zeros((4, 2), np.float32), _lab(main), np.ones(9, bool), depth=0.5)
    if edge >= 0:
        look.edge = edge
        look.side_lab = _lab("".join(held[i] for i in cells[1 + edge]), side_gain)
        look.side_good = np.ones(9, bool)
    return look


def _feed(tracker: FacingTracker, looks, t0: float = 0.0) -> list[Sighting]:
    out = []
    for i, look in enumerate(looks):
        out.append(tracker.judge(look, t0 + i / 12))
        tracker.sightings.append(out[-1])
    return out


def test_overhead_sees_the_top_turned_half_way_and_the_back_below_it():
    cells = _cells(OVERHEAD)
    assert list(cells[0]) == list(range(8, -1, -1))  # U9 at the top left of the image
    assert list(cells[3]) == list(range(45, 54))  # B as seen from behind, U edge on top
    assert list(_cells(FACING)[0]) == list(range(45, 54))  # facing the camera: B as it is
    assert set(_cells(FACING)[1]) == set(range(9))  # with the top above it


def test_side_faces_are_judged_in_their_own_light():
    colours = "URFDLBUDF"
    assert "".join(FACES[k] for k in colour_logp(_lab(colours), np.ones(9, bool),
                                                 PALETTE, MAIN).argmax(1)) == colours  # fmt: skip
    dark = colour_logp(_lab(colours, 0.7), np.ones(9, bool), PALETTE, SIDE)
    assert "".join(FACES[k] for k in dark.argmax(1)) == colours
    skin = colour_logp(np.array([[150.0, 146, 142]]), np.ones(1, bool), PALETTE, SIDE)
    assert np.exp(skin).max() < 0.4  # a finger says little
    unclear = colour_logp(_lab("R"), np.zeros(1, bool), PALETTE, MAIN)
    assert np.allclose(np.exp(unclear), 1 / 6)


@pytest.mark.parametrize("hold", [Hold("D", "R"), Hold("U", "F"), Hold("F", "L"), Hold("B", "D")])
def test_both_centres_name_the_hold(hold):
    tracker = FacingTracker(None, OVERHEAD, PALETTE)
    held = hold.orient(scrambled())
    s = _feed(tracker, [_look(held)] * 3)[-1]
    assert s.hold == hold and s.certainty > 0.9
    top = _feed(FacingTracker(None, OVERHEAD, PALETTE), [_look(held, edge=-1)])[-1]
    p = np.exp(top.hold_logp)
    assert p[[h.up == hold.up for h in HOLDS]].sum() > 0.9  # up, not which side is in front


@pytest.mark.parametrize("hold", [Hold("D", "R"), Hold("L", "B")])
def test_the_start_state_names_the_hold_from_the_top_alone(hold):
    start = scrambled()
    tracker = FacingTracker(start, OVERHEAD, PALETTE)
    s = _feed(tracker, [_look(hold.orient(start), edge=-1)] * 4)
    assert all(x.hold == hold for x in s)
    found, p = tracker.start_hold()
    assert found == hold and p > 0.95


def test_top_stickers_are_in_kociemba_order_as_held():
    held = Hold("D", "R").orient(scrambled())
    s = _feed(FacingTracker(None, OVERHEAD, PALETTE), [_look(held)])[-1]
    assert "".join(FACES[k] for k in s.up_logp.argmax(1)) == held[:9]


def test_after_a_move_the_start_state_no_longer_counts():
    start, hold = scrambled(), Hold("D", "R")
    tracker = FacingTracker(start, OVERHEAD, PALETTE)
    before = hold.orient(start)
    _feed(tracker, [_look(before, edge=-1)] * 3)
    # U from above looks like y: the start state would name the wrong hold now.
    after = apply_sequence(before, "U")
    s = _feed(tracker, [_look(after, edge=-1)] * 3, t0=1.0)
    assert all(x.certainty < 0.5 for x in s[1:])  # only the centre is evidence now
    assert tracker.start_hold()[0] == hold
    assert tracker.start_hold(before=0.5)[0] == hold


def test_tilted_towards_the_camera():
    held = Hold("D", "R").orient(scrambled())
    tracker = FacingTracker(None, OVERHEAD, PALETTE)
    _feed(tracker, [_look(held)] * 4)
    assert tracker.view_now == OVERHEAD
    s = _feed(tracker, [_look(held, FACING, edge=0)] * 6, t0=1.0)
    assert tracker.view_now == FACING and s[-1].hold == Hold("D", "R")


def test_nothing_seen_no_start_hold():
    assert FacingTracker(SOLVED, OVERHEAD, PALETTE).start_hold() is None


# ------------------------------------------------------------------ reading frames
def _pieces(colours: str, w: int, h: int, gain: float = 1.0) -> np.ndarray:
    """A stickerless face: rounded pieces on the dark core (junctions show as dark spots)."""
    img = np.full((h, w, 3), 25, np.uint8)
    cw, ch = w / 3, h / 3
    for i, c in enumerate(colours):
        r, col = divmod(i, 3)
        x1, y1, x2, y2 = col * cw + 2, r * ch + 2, (col + 1) * cw - 2, (r + 1) * ch - 2
        rad = int(0.28 * min(cw, ch))
        colour = tuple(int(v * gain) for v in FACE_BGR[c])
        cv2.rectangle(img, (int(x1 + rad), int(y1)), (int(x2 - rad), int(y2)), colour, -1)
        cv2.rectangle(img, (int(x1), int(y1 + rad)), (int(x2), int(y2 - rad)), colour, -1)
        for cx, cy in ((x1 + rad, y1 + rad), (x2 - rad, y1 + rad), (x2 - rad, y2 - rad),
                       (x1 + rad, y2 - rad)):  # fmt: skip
            cv2.circle(img, (int(cx), int(cy)), rad, colour, -1, cv2.LINE_AA)
    return img


def _frame(held: str) -> tuple[np.ndarray, CubeDetection]:
    """The desk view: the top (turned half way) and below it the back, foreshortened."""
    cells = _cells(OVERHEAD)
    top = _pieces("".join(held[i] for i in cells[0]), 300, 270)
    back = _pieces("".join(held[i] for i in cells[3]), 300, 120, gain=0.8)
    img = np.full((720, 1280, 3), 60, np.uint8)
    img[200:470, 490:790], img[470:590, 490:790] = top, back
    box = (482, 192, 798, 590)
    hull = np.array([[box[0], box[1]], [box[2], box[3]]], np.int32)
    return img, CubeDetection(box, hull, 0.9)


def test_update_reads_a_frame_and_keeps_to_its_rate():
    hold = Hold("D", "R")
    held = hold.orient(scrambled())
    img, cube = _frame(held)
    tracker = FacingTracker(None, OVERHEAD, PALETTE, rate=10)
    s = tracker.update(img, cube, 1.0)
    assert s is not None and s.hold == hold
    assert tracker.last.edge == 2 and "".join(
        FACES[k] for k in s.up_logp.argmax(1)) == held[:9]  # fmt: skip
    assert tracker.update(img, cube, 1.05) is None  # too soon
    assert tracker.update(img, None, 1.2) is None  # no cube
    assert tracker.update(img, cube, 1.3) is not None


# ------------------------------------------------------------------ fitting the moves
def _timed(text: str, t0: float = 1.0, step: float = 0.5) -> list[TimedMove]:
    return [TimedMove(m, t0 + i * step, t0 + i * step + 0.1)
            for i, m in enumerate(parse_sequence(text))]  # fmt: skip


def _sightings(moves: list[TimedMove], start: Hold, p: float = 0.9) -> list[Sighting]:
    """Two sightings between moves, each fairly sure of the hold there."""
    out, hold = [], start
    times = [m.end + 0.15 for m in moves] + [0.4]
    for t in sorted(times):
        hold = start
        for m in moves:
            if m.end < t:
                hold = hold.turned(m.move)
        logp = np.full(24, np.log((1 - p) / 23))
        logp[HOLDS.index(hold)] = np.log(p)
        out += [Sighting(t, logp), Sighting(t + 0.1, logp)]
    return out


def test_reconcile_leaves_moves_alone_when_the_colours_agree():
    moves = _timed("R U R' U' y R U2 Rw' M")
    assert reconcile(moves, _sightings(moves, Hold("D", "R")), Hold("D", "R")) == moves
    assert reconcile(moves, [], Hold("D", "R")) == moves


def test_reconcile_inserts_a_missed_rotation():
    true = _timed("R U y R U' R' F R")
    read = [m for m in true if not m.move.is_rotation]
    fixed = reconcile(read, _sightings(true, Hold("D", "R")), Hold("D", "R"))
    assert [str(m.move) for m in fixed] == [str(m.move) for m in true]
    y = next(m for m in fixed if m.move.is_rotation)
    assert read[1].end <= y.start < y.end <= read[2].start


def test_reconcile_drops_or_turns_a_rotation_the_colours_deny():
    true = _timed("R U x' R U' R'")
    wrong = [TimedMove(Move("x"), m.start, m.end) if m.move.is_rotation else m for m in true]
    fixed = reconcile(wrong, _sightings(true, Hold("D", "B")), Hold("D", "B"))
    assert [str(m.move) for m in fixed] == [str(m.move) for m in true]
    invented = [*true[:3], TimedMove(Move("y"), 2.2, 2.3), *true[3:]]
    fixed = reconcile(invented, _sightings(true, Hold("D", "B")), Hold("D", "B"))
    assert [str(m.move) for m in fixed] == [str(m.move) for m in true]


def test_reconcile_needs_more_than_one_stray_sighting():
    moves = _timed("R U R' U'")
    stray = np.full(24, np.log(0.01 / 23))
    stray[HOLDS.index(Hold("D", "F"))] = np.log(0.99)
    sightings = [*_sightings(moves, Hold("D", "R")), Sighting(2.0, stray)]
    assert reconcile(moves, sightings, Hold("D", "R")) == moves


# ------------------------------------------------------------------ every sticker in view
def test_every_clear_sticker_is_reported_with_facelets_and_only_then():
    held = Hold("D", "R").orient(scrambled())
    look = _look(held)
    look.corners = np.float32([[0, 0], [90, 0], [90, 90], [0, 90]])  # rows 0.5 x 90 / 3 = 15 px
    assert FacingTracker(None, OVERHEAD, PALETTE).judge(look, 1.0).facelets is None  # live
    s = FacingTracker(None, OVERHEAD, PALETTE, facelets=True).judge(look, 1.0)
    seen = np.flatnonzero(np.isfinite(s.facelets[:, 0]))
    # The top, and of the back below it the rows tall enough (the far one never: the fingers).
    assert set(seen) == set(range(9)) | set(range(45, 51))
    assert "".join(FACES[k] for k in s.facelets[seen].argmax(1)) == "".join(held[i] for i in seen)
    look.depth = 0.3  # rows of 9 px: none
    s = FacingTracker(None, OVERHEAD, PALETTE, facelets=True).judge(look, 1.0)
    assert set(np.flatnonzero(np.isfinite(s.facelets[:, 0]))) == set(range(9))
    look.main_good[:] = False
    look.main_good[4] = True
    s = FacingTracker(None, OVERHEAD, PALETTE, facelets=True).judge(look, 1.0)
    assert list(np.flatnonzero(np.isfinite(s.facelets[:, 0]))) == [4]


def test_a_parallel_strip_is_the_shared_edge_moved_towards_the_box():
    from mlcube.moves.facing import look

    img, cube = _frame(Hold("D", "R").orient(scrambled()))
    tracker = FacingTracker(None, OVERHEAD, PALETTE)
    a, b = look(img, cube, tracker.reader), look(img, cube, tracker.reader, parallel=True)
    assert a.edge == b.edge == 2 and np.allclose(a.corners, b.corners)
    p, r, far_r, far_p = b.side_quad
    step = cube.box[3] - max(b.corners[2, 1], b.corners[3, 1])  # how far the box reaches below
    assert np.allclose(far_r - r, [0, step]) and np.allclose(far_p - p, [0, step])
