import math

import numpy as np
import pytest

from mlcube.data.algorithms import ALGORITHMS, DRILLS
from mlcube.data.synth_turns import (
    _VIEW_BASE,
    SLOTS,
    E,
    ScriptMove,
    Shot,
    axis_rotation,
    body_turn,
    camera_turn,
    frame_times,
    make_script,
    make_shot,
    turn_profile,
)
from mlcube.geometry import CUBE_ROTATIONS, canonical_rotation, project
from mlcube.moves.notation import Move, parse_sequence
from mlcube.state.cube import _LOOKUP, _NRM, _POS, SOLVED, apply_move, apply_sequence

LABELLED = "".join(chr(0x100 + i) for i in range(54))  # every facelet distinct
_SLOT = {tuple(s): k for k, s in enumerate(SLOTS.tolist())}


def arrangement(state: str, G: np.ndarray) -> str:
    """``state`` with every piece moved rigidly by its rotation in ``G`` (quarter turns)."""
    out = [""] * 54
    for i, (p, n) in enumerate(zip(_POS, _NRM, strict=True)):
        g = np.rint(G[_SLOT[tuple(p.tolist())]]).astype(int)
        out[_LOOKUP[(tuple(g @ p), tuple(g @ n))]] = state[i]
    return "".join(out)


def same_points(a: np.ndarray, b: np.ndarray, tol: float = 1e-6) -> bool:
    d = np.linalg.norm(a[:, None] - b[None], axis=2)
    return len(a) == len(b) and (d.min(1) < tol).all() and (d.min(0) < tol).all()


@pytest.mark.parametrize("base", list("URFDLBMESxyz"))
@pytest.mark.parametrize("turns", [1, 2, 3])
def test_body_turn_matches_state_model(base, turns):
    move = Move(base, turns)
    axis, layers, quarters = body_turn(move)
    for q in {quarters, -quarters} if turns == 2 else {quarters}:  # doubles go either way
        G = np.repeat(E[None], len(SLOTS), 0)
        G[np.isin(SLOTS[:, axis], layers)] = axis_rotation(E[axis], q * math.pi / 2)
        assert arrangement(LABELLED, G) == apply_move(LABELLED, move)


def test_piece_rotations_apply_and_undo_moves():
    script = make_script(np.random.default_rng(0), moves="R U2 M' y F x' S D", tps=5, pad=0.1)
    moves = script.moves
    gaps = zip(moves, moves[1:], strict=False)
    idle = [moves[0].start / 2] + [(a.end + b.start) / 2 for a, b in gaps]
    for t in idle + [script.duration]:
        for ref in range(len(moves) + 1):  # from any reference, earlier or later
            G = script.piece_rotations(t, ref)
            assert np.allclose(G, np.rint(G), atol=1e-9)
            assert arrangement(script.states[ref], G) == script.states[script.done(t)]


def test_camera_label_matches_projected_layer():
    for seed in range(12):
        rng = np.random.default_rng(seed)
        script = make_script(rng, moves="R U' M F2 E' L D2 S B'", tps=3, pad=0.05)
        shot = make_shot(rng, script, 640, 360, 60, view="random" if seed % 2 else None)
        checked = 0
        for i in range(len(shot.times)):
            label = shot.label(i)
            turn, cam = label["turn"], label["turn_camera"]
            if not turn:
                continue
            R, t, K = np.array(label["R"]), np.array(label["t"]), label["K"]
            G = script.piece_rotations(label["timestamp"], label["moves_done"])
            axis = int(np.argmax(turn["axis"]))
            layer = SLOTS[:, axis] == turn["layer"]
            assert np.allclose(G[~layer], E)  # only the turning layer moves
            # Where the renderer puts the turning pieces ...
            drawn = project(np.einsum("nij,nj->ni", G[layer], SLOTS[layer]), R, t, K)
            # ... and where the camera-aligned label says they are (canonical pose, wrapped).
            Rc, k = canonical_rotation(R)
            canon = SLOTS @ CUBE_ROTATIONS[k]
            sel = canon[np.rint(canon[:, cam["axis"]]) == cam["layer"]]
            rot = axis_rotation(E[cam["axis"]], cam["angle"])
            assert same_points(drawn, project(sel @ rot.T, Rc, t, K))
            assert -math.pi / 4 <= cam["angle"] < math.pi / 4
            checked += 1
        assert checked > 20


def test_camera_turns_turn_the_same_pieces_the_same_way():
    rng = np.random.default_rng(3)
    script = make_script(rng, moves="R U2 y M' F' x E S2", tps=4)
    shot = make_shot(rng, script, 640, 360, 60, view="random")
    pairs = shot.camera_turns()
    assert [k for k, _ in pairs] == [k for k, m in enumerate(script.moves) if not m.is_rotation]
    for k, ct in pairs:
        m = script.moves[k]
        assert (ct.start, ct.end) == (m.start, m.end)
        R, _ = shot.pose.at(float(shot.times[shot.nearest_frame((m.start + m.end) / 2)]))
        Rc, g = canonical_rotation(R)
        pieces = SLOTS[np.isin(SLOTS[:, m.axis], m.layers)]
        body = pieces @ (R @ axis_rotation(E[m.axis], m.total)).T
        canon = pieces @ CUBE_ROTATIONS[g]
        assert (np.rint(canon[:, ct.axis]) == ct.layer).all()
        cam = canon @ (Rc @ axis_rotation(E[ct.axis], ct.quarter_turns * math.pi / 2)).T
        assert np.allclose(body, cam)  # piece by piece: whole quarter turns do not wrap


def test_known_views():
    def seen(R, notation):
        axis, layers, q = body_turn(Move.parse(notation))
        c = camera_turn(R, ScriptMove(notation, axis, layers, q, 0.0, 0.1, 0.1))
        return c.axis, c.layer, c.quarter_turns

    # Webcam facing the solver: the solver's R layer is on the image left, U at the top, F
    # the far layer, and each turns the other way round the camera axis than round the body's.
    facing = _VIEW_BASE["facing"]
    assert seen(facing, "R") == (0, -1, 1)
    assert seen(facing, "U") == (1, -1, 1)
    assert seen(facing, "F") == (2, 1, -1)
    behind = _VIEW_BASE["behind"]
    assert seen(behind, "R") == (0, 1, -1)
    assert seen(behind, "F") == (2, -1, 1)


def test_timing():
    double_vs_quarter = []
    for seed in range(30):
        script = make_script(np.random.default_rng(seed), seconds=6)
        moves = script.moves
        assert 2 <= script.tps <= 12
        assert 3 < script.duration < 15
        assert 0 < moves[0].start and moves[-1].end < script.duration
        for a, b in zip(moves, moves[1:], strict=False):
            assert a.end < b.start  # moves never overlap
            if a.segment == b.segment:  # within a burst, one move per slot
                assert math.isclose(b.start - a.start, a.slot)
        assert all(0 < m.end - m.start <= m.slot for m in moves)
        turns = [m for m in moves if not m.is_rotation]
        assert math.isclose(len(turns) / sum(m.slot for m in turns), script.tps)
        for prev, seg in zip(script.segments, script.segments[1:], strict=False):
            assert 0.2 <= seg["start"] - prev["end"] <= 1.5  # recognition pause
        quarter = [m.end - m.start for m in turns if abs(m.quarter_turns) == 1]
        double = [m.end - m.start for m in turns if abs(m.quarter_turns) == 2]
        if quarter and double:
            double_vs_quarter.append(np.mean(double) / np.mean(quarter))
    assert np.median(double_vs_quarter) > 1.2


def test_moves_are_varied():
    seen, rotations, slices = set(), 0, 0
    for seed in range(40):
        script = make_script(np.random.default_rng(seed), seconds=6)
        seen |= {s["name"] for s in script.segments}
        rotations += sum(m.is_rotation for m in script.moves)
        slices += sum(Move.parse(m.move).is_slice for m in script.moves)
        assert all(not Move.parse(m.move).is_wide for m in script.moves)
    assert {"random", "rotation"} <= seen and len(seen) > 15
    assert rotations > 5 and slices > 5


def test_frame_times():
    rng = np.random.default_rng(0)
    t = frame_times(rng, 2.0, 60)
    assert t[0] == 0 and t[-1] >= 2.0 and np.allclose(np.diff(t), 1 / 60)
    dropped = frame_times(rng, 2.0, 60, drop_rate=0.3)
    assert dropped[0] == 0 and (np.diff(dropped) > 0).all() and len(dropped) < len(t)
    assert np.allclose(dropped * 60, np.rint(dropped * 60))  # still on the camera's clock


def test_turn_profile():
    u = np.linspace(0, 1, 201)
    for warp in (0.75, 1.0, 1.3):
        p = np.array([turn_profile(x, warp) for x in u])
        assert p[0] == 0 and math.isclose(p[-1], 1) and (np.diff(p) >= 0).all()
        assert turn_profile(1e-3, warp) < 1e-4 and 1 - turn_profile(1 - 1e-3, warp) < 1e-4


def test_labels_follow_the_state():
    rng = np.random.default_rng(5)
    script = make_script(rng, seconds=3)
    shot = make_shot(rng, script, 320, 240, 30)
    notation = [m.move for m in script.moves]
    for i in range(len(shot.times)):
        label = shot.label(i)
        done = label["moves_done"]
        assert label["state"] == apply_sequence(script.start_state, " ".join(notation[:done]))
        assert (label["move"] is None) == (label["turn"] is None and label["rotation"] is None)
        x1, y1, x2, y2 = label["bbox"]
        assert 0 <= x1 < x2 <= 320 and 0 <= y1 < y2 <= 240
    summary = shot.summary("seq_000000")
    assert summary["end_state"] == apply_sequence(script.start_state, " ".join(notation))
    assert len(summary["camera_turns"]) + len(summary["rotations"]) == len(notation)


def test_fingers_ride_the_turning_layer_and_return():
    script = make_script(np.random.default_rng(0), moves="R y", tps=4, pad=0.3)
    on_r = ([1.5 + 0.4, 0.5, 0.0], [5.0, 1.0, 0.0], 0.4)  # resting on the R face
    on_l = ([-1.9, 0.5, 0.0], [-5.0, 1.0, 0.0], 0.4)
    palm = {"centre": [0.0, -3.0, 1.0], "R": E.tolist(), "scale": [2.0, 3.0, 1.5]}
    shot = Shot(script, (64, 48), (50, 50, 32, 24), None, np.zeros(1), 60, "behind", 0.01,
                [on_r, on_l], palm)  # fmt: skip
    r, y = script.moves
    mid = (r.start + r.end) / 2
    fingers, moved_palm = shot.hands_at(mid)
    expected = axis_rotation(E[0], r.angle(mid)) @ np.array(on_r[0])
    assert np.allclose(fingers[0][0], expected)
    assert np.allclose(fingers[1][0], on_l[0]) and moved_palm["centre"] == palm["centre"]
    fingers, moved_palm = shot.hands_at((y.start + y.end) / 2)  # rotation: whole hand turns
    assert not np.allclose(fingers[1][0], on_l[0]) and moved_palm["centre"] != palm["centre"]
    fingers, moved_palm = shot.hands_at(y.end + shot.finger_return)
    assert np.allclose(fingers[0][0], on_r[0]) and np.allclose(moved_palm["centre"], palm["centre"])


def test_algorithms_parse():
    for alg in ALGORITHMS.values():
        assert not any(m.is_wide for m in parse_sequence(alg))


@pytest.mark.parametrize("name", list(DRILLS))
def test_drills_return_to_start(name):
    """A drill of reps that are a multiple of its order must end where it started."""
    moves = parse_sequence(DRILLS[name])
    state = SOLVED
    for _ in range(6):
        state = apply_sequence(state, moves)
        if state == SOLVED:
            break
    assert state == SOLVED
