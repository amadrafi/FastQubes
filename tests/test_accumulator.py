import time

import numpy as np
import pytest

from mlcube.state.accumulator import MIRROR, ROT, FaceReading, ScanAccumulator
from mlcube.state.cube import FACES, SOLVED, apply_move, apply_sequence

from .helpers import FACE_BGR, FACE_LAB, face_strings, scrambled

FPS = 30.0


def scan(
    state: str,
    seed: int = 0,
    faces: str = FACES,
    views: int = 12,
    passes: int = 2,
    noise: float = 3.0,
    shift=(0.0, 0.0, 0.0),
    occlude: float = 0.1,
    garbage: int = 0,
    colours: dict | None = None,
    bgr: bool = False,
) -> tuple[list[FaceReading], list[tuple[str, int]]]:
    """A free-form scan: each face shown for ``views`` frames in random order, at a random
    in-plane rotation that changes now and then, with per-frame lighting jitter, sensor noise
    and occluded cells (unusable colour, ``good`` False). ``garbage`` junk readings follow
    each face: random colours, or a face caught mid-turn.

    Returns the readings and, per reading, (face letter, quarter turns shown) with face
    "" for junk; ``cells[ROT[(4 - q) % 4]]`` undoes the rotation.
    """
    rng = np.random.default_rng(seed)
    colours = colours or FACE_LAB
    by_face = face_strings(state)
    out, truth, t = [], [], 0.0
    for _ in range(passes):
        for f in rng.permutation(list(faces)):
            q = int(rng.integers(4))
            for _ in range(views):
                if rng.random() < 0.2:  # the user twists the cube in their hands
                    q = int(rng.integers(4))
                cells = np.array([colours[c] for c in by_face[f]], float)[ROT[q]]
                jitter = [rng.normal(0, 8), rng.normal(0, 2), rng.normal(0, 2)]
                lab = cells + rng.normal(0, noise, (9, 3)) + shift + jitter
                good = rng.random(9) > occlude
                lab[~good] = rng.uniform(0, 255, (int((~good).sum()), 3))
                shown = np.array([FACE_BGR[c] for c in by_face[f]], float)[ROT[q]]
                out.append(FaceReading(lab, good, t, bgr=shown if bgr else None))
                truth.append((f, q))
                t += 1 / FPS
            for _ in range(garbage):
                if rng.random() < 0.5:
                    lab = rng.uniform(0, 255, (9, 3))
                else:  # a layer half-turned: the face mixes two faces' stickers
                    mid = face_strings(apply_move(state, str(rng.choice(list(FACES)))))
                    cells = mid[str(rng.choice(list(FACES)))]
                    lab = np.array([colours[c] for c in cells], float) + shift
                out.append(FaceReading(lab, np.ones(9, bool), t))
                truth.append(("", 0))
                t += 1 / FPS
    return out, truth


def feed(acc: ScanAccumulator, readings: list[FaceReading]) -> int | None:
    """Add all readings; returns the index at which ``done`` first turned true."""
    done_at = None
    for i, r in enumerate(readings):
        acc.add(r)
        if acc.done and done_at is None:
            done_at = i
    return done_at


SCRAMBLES = [
    scrambled(),
    scrambled("R U R' U' F2 D L' B2 U' R2 F' L D2 B' U"),
    scrambled("F' L2 D R' B U2 L F2 R D' B2 U L' F D2 R2"),
]


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("state", SCRAMBLES)
def test_free_scan_scrambled(state, seed):
    kociemba = pytest.importorskip("kociemba")
    acc = ScanAccumulator()
    readings, _ = scan(state, seed=seed, occlude=0.15)
    done_at = feed(acc, readings)
    p = acc.progress()
    assert done_at is not None and p.done
    assert p.state == state
    assert p.message == "scan complete"
    assert p.oriented and p.facelet_seen.all()
    assert kociemba.solve(p.state)
    res = acc.result()
    assert res["state"] == state and res["corrected"] == []


def test_global_lighting_shift():
    """Dim, warm light: every colour far from nominal, only their relations survive."""
    state = SCRAMBLES[1]
    acc = ScanAccumulator()
    feed(acc, scan(state, seed=4, shift=(-40.0, 8.0, 15.0))[0])
    assert acc.done and acc.progress().state == state


def test_garbage_readings_are_ignored():
    state = SCRAMBLES[2]
    acc = ScanAccumulator()
    readings, truth = scan(state, seed=5, garbage=6)
    feed(acc, readings)
    assert acc.done and acc.progress().state == state
    # junk never inflates a face's count beyond its real readings
    shown = {f: sum(t[0] == f for t in truth) for f in FACES}
    assert all(acc.progress().face_readings[f] <= shown[f] for f in FACES)


def test_mid_turn_face_does_not_join_its_face():
    state = scrambled()
    acc = ScanAccumulator()
    feed(acc, scan(state, seed=6, faces="F", views=10, passes=1)[0])
    before = acc.progress().face_readings["F"]
    mid = face_strings(apply_move(state, "U"))["F"]  # F with its top row from R
    lab = np.array([FACE_LAB[c] for c in mid], float)
    assert acc.add(FaceReading(lab, np.ones(9, bool), 10.0)) is None
    assert acc.progress().face_readings["F"] == before >= 8


def test_solved_cube():
    acc = ScanAccumulator()
    feed(acc, scan(SOLVED, seed=7, shift=(-25.0, 5.0, 10.0))[0])
    p = acc.progress()
    assert p.done and p.state == SOLVED


def test_red_orange_closer_than_nominal():
    """Orange under this light sits close to red; pieces tell the two faces apart."""
    colours = dict(FACE_LAB, L=(150, 172, 178))
    state = SCRAMBLES[0]
    acc = ScanAccumulator()
    feed(acc, scan(state, seed=8, colours=colours)[0])
    assert acc.done and acc.progress().state == state


def test_colour_scheme_option():
    """The same physical cube held yellow up, green front: orange is then on the right."""
    scheme = {"U": "yellow", "R": "orange", "F": "green", "D": "white", "L": "red", "B": "blue"}
    real = {"white": "U", "red": "R", "green": "F", "yellow": "D", "orange": "L", "blue": "B"}
    colours = {f: FACE_LAB[real[scheme[f]]] for f in FACES}
    state = SCRAMBLES[1]
    acc = ScanAccumulator(scheme=scheme)
    feed(acc, scan(state, seed=9, colours=colours)[0])
    assert acc.done and acc.progress().state == state


def test_mirrored_images():
    state = SCRAMBLES[0]
    readings, _ = scan(state, seed=10)
    flipped = [FaceReading(r.lab[MIRROR], r.good[MIRROR], r.timestamp) for r in readings]
    acc = ScanAccumulator(mirrored=True)
    feed(acc, flipped)
    assert acc.done and acc.progress().state == state
    # Not told: a mirrored cube with red and orange swapped is legal too, so it must not finish.
    acc = ScanAccumulator()
    feed(acc, flipped)
    assert not acc.done
    assert "mirrored" in acc.progress().message


def test_not_done_with_five_faces():
    acc = ScanAccumulator()
    feed(acc, scan(SCRAMBLES[0], seed=11, faces="URFDL", views=30)[0])
    p = acc.progress()
    assert not p.done and p.state is None
    assert p.message == "show the blue face"
    assert p.face_readings["B"] == 0 and not p.facelet_seen[45:].any()
    with pytest.raises(RuntimeError):
        acc.result()


@pytest.mark.parametrize(("views", "passes", "noise"), [(1, 1, 8.0), (1, 2, 3.0), (2, 2, 3.0)])
def test_not_done_on_little_evidence(views, passes, noise):
    """One noisy glimpse per face, or a few glimpses each shown twice, are not enough."""
    acc = ScanAccumulator()
    feed(acc, scan(SCRAMBLES[0], seed=12, views=views, passes=passes, noise=noise)[0])
    assert not acc.done
    assert not acc.progress().done


def test_rejects_untrusted_centre_and_occluded_readings():
    acc = ScanAccumulator()
    lab = np.array([FACE_LAB[c] for c in "U" * 9], float)
    good = np.ones(9, bool)
    good[4] = False
    assert acc.add(FaceReading(lab, good, 0.0)) is None
    good = np.zeros(9, bool)
    good[[0, 4, 8]] = True
    assert acc.add(FaceReading(lab, good, 0.1)) is None
    assert acc.rejected == 2


def test_progress_fields():
    acc = ScanAccumulator()
    p = acc.progress()
    assert p.state is None and not p.done and not p.oriented
    assert p.facelet_bgr.shape == (54, 3) and p.facelet_bgr.dtype == np.uint8
    assert (p.facelet_bgr == 128).all() and not p.facelet_seen.any()
    assert p.face_readings == dict.fromkeys(FACES, 0)
    assert p.message

    state = SCRAMBLES[1]
    feed(acc, scan(state, seed=13, bgr=True)[0])
    p = acc.progress()
    assert p.done
    want = np.array([FACE_BGR[c] for c in state])
    assert np.abs(p.facelet_bgr.astype(int) - want).max() <= 1  # display colours, placed
    assert p.facelet_confidence.shape == (54,)
    assert (p.facelet_confidence > 0.9).all() and (p.facelet_confidence <= 1).all()
    assert all(n >= acc.settings.min_readings for n in p.face_readings.values())


def test_display_colour_without_bgr_is_converted_from_lab():
    acc = ScanAccumulator()
    feed(acc, scan(SOLVED, seed=14, faces="R", views=8, passes=1, occlude=0.0)[0])
    p = acc.progress()
    red = p.facelet_bgr[9:18].astype(int)
    assert p.facelet_seen[9:18].all() and (red[:, 2] > red[:, 0] + 60).all()  # reddish


def test_rotations_bring_readings_to_kociemba_orientation():
    state = SCRAMBLES[2]
    acc = ScanAccumulator()
    readings, truth = scan(state, seed=15, occlude=0.0)
    last, i = {}, 0
    while not acc.done:
        acc.add(readings[i])
        last[truth[i][0]] = readings[i]
        i += 1
    rotations = acc.result()["rotations"]  # for each face's latest reading
    by_face = face_strings(state)
    for f in FACES:
        want = np.array([FACE_LAB[c] for c in by_face[f]], float)
        assert np.abs(last[f].lab[ROT[rotations[f]]] - want).max() < 40
    for r, (f, q) in zip(readings[i:], truth[i:], strict=True):
        assert acc.add(r) == f
        assert acc.last_face == f and acc.last_rotation == (4 - q) % 4


def test_done_latches():
    state = SCRAMBLES[0]
    acc = ScanAccumulator()
    readings, _ = scan(state, seed=16)
    feed(acc, readings)
    assert acc.done
    # the solver starts turning: further (changed) faces don't touch the finished scan
    turned = scan(apply_sequence(state, "R"), seed=17)[0]
    names = [acc.add(r) for r in turned]
    assert acc.done and acc.progress().state == state
    assert any(names)  # unchanged faces are still named for overlays


def test_reset():
    acc = ScanAccumulator()
    feed(acc, scan(SCRAMBLES[0], seed=18)[0])
    assert acc.done
    acc.reset()
    p = acc.progress()
    assert not acc.done and p.state is None and not p.facelet_seen.any()
    feed(acc, scan(SCRAMBLES[1], seed=19)[0])
    assert acc.done and acc.progress().state == SCRAMBLES[1]


def test_quick_scan_finishes_in_time():
    """About 0.75 s per face at 30 fps, one pass: done within the 4.5 s of footage."""
    acc = ScanAccumulator()
    readings, _ = scan(SCRAMBLES[1], seed=20, views=22, passes=1)
    done_at = feed(acc, readings)
    assert done_at is not None and readings[done_at].timestamp < 4.5
    assert acc.progress().state == SCRAMBLES[1]


def test_add_is_cheap():
    """Most adds are lookups; the solve runs only when evidence changed, well under 20 ms."""
    acc = ScanAccumulator()
    readings, _ = scan(SCRAMBLES[2], seed=21, garbage=2)
    plain, solves = [], []
    for r in readings:
        n = acc.solve_count
        t0 = time.perf_counter()
        acc.add(r)
        (solves if acc.solve_count > n else plain).append(time.perf_counter() - t0)
    assert acc.done
    assert np.mean(plain) < 1e-3
    assert np.median(solves) < 15e-3
    assert len(solves) < len(readings) / 3
