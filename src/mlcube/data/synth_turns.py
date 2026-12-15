"""Animated solves for synthetic turn data: what moves when, where the cube is, exact labels.

Pure numpy, so it runs in the main environment (tests, readers) and inside Blender's Python,
where ``tools/synth/render_turns.py`` renders it.

Body frame: ``mlcube.state.cube``'s (x right, y up, z front, as the solver holds the cube).
Every move, whole-cube rotations included, turns a set of layers about a body axis, so
``apply_sequence(start_state, moves)`` is the end state. ``PoseTrack`` (body -> camera)
drifts smoothly with the hands and does not include the moves.

Pieces are tracked physically: a frame is drawn from the state after the moves completed by
its timestamp, plus a rotation per piece for the move in progress. The same rule evaluated a
few milliseconds earlier or later (inside the exposure) gives the motion-blur keyframes, so a
move that ends during the exposure never swaps colours mid-blur.

Frame labels: ``R`` is the pose of the pieces that are not turning. During a whole-cube
rotation it includes the rotation so far and ``state`` is the state before it, so ``R`` jumps
by one of the cube's 24 symmetries when the rotation completes (its ``canonical_rotation``
does not). Wide moves are not generated: no single-layer label describes them.
"""

from __future__ import annotations

import math
from bisect import bisect_right
from dataclasses import dataclass, field

import numpy as np

from mlcube.data.algorithms import ALGORITHMS
from mlcube.geometry import CORNERS, project
from mlcube.moves.notation import Move, invert_sequence, parse_sequence
from mlcube.moves.turns import QUARTER, CameraTurn, to_camera_aligned
from mlcube.state.cube import _MOVE_AXES, SOLVED, apply_move

E = np.eye(3)
# Piece centres in the order render.Scene builds its pieces.
_STEPS = (-1, 0, 1)
SLOTS = np.array([(x, y, z) for x in _STEPS for y in _STEPS for z in _STEPS if x or y or z])
PIECE_HALF = 0.97 / 2  # render.PIECE / 2, for bounding boxes
_PIECE_CORNERS = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)])
_PIECE_CORNERS = _PIECE_CORNERS * PIECE_HALF

FACE_MOVES = [f + s for f in "URFDLB" for s in ("", "'", "2")]
SLICE_MOVES = [f + s for f in "MES" for s in ("", "'", "2")]
ROTATIONS = ["y", "y'", "y2", "x", "x'", "x2"]
_ROTATION_P = [0.25, 0.25, 0.15, 0.15, 0.15, 0.05]
SYNTH_VIEWS = ("facing", "behind", "top_down", "random")

# Body -> camera for the solver's standard grip, per camera placement (see algorithms.VIEWS).
_VIEW_BASE = {
    "facing": np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]], float),  # sees B, R on image left
    "behind": np.diag([1.0, -1.0, -1.0]),  # sees F
    "top_down": np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float),  # sees U, solver at bottom
}


# ---------------------------------------------------------------- rotations
def axis_rotation(axis, angle: float) -> np.ndarray:
    """3x3 right-handed rotation by ``angle`` about ``axis``."""
    k = np.asarray(axis, float)
    k = k / np.linalg.norm(k)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx


def rotvec_matrix(w) -> np.ndarray:
    angle = float(np.linalg.norm(w))
    return np.eye(3) if angle < 1e-12 else axis_rotation(np.asarray(w) / angle, angle)


def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    q *= np.sign(q[0]) / np.linalg.norm(q)
    return rotvec_matrix(q[1:] / max(np.linalg.norm(q[1:]), 1e-12) * 2 * math.acos(min(q[0], 1)))


def body_turn(move: Move, rng=None) -> tuple[int, tuple[int, ...], int]:
    """(body axis, layers along it, signed quarter turns right-handed about +axis).

    Doubles go clockwise twice unless ``rng`` picks the direction: solvers do both, and the
    state after is the same.
    """
    normal, layers = _MOVE_AXES[move.base]
    axis = int(np.argmax(np.abs(normal)))
    sign = int(normal[axis])
    quarters = {1: -1, 2: -2, 3: 1}[move.turns]
    if move.turns == 2 and rng is not None and rng.random() < 0.5:
        quarters = 2
    return axis, tuple(sorted(sign * layer for layer in layers)), sign * quarters


# ------------------------------------------------------------------ timing
def smootherstep(u: float) -> float:
    u = min(max(u, 0.0), 1.0)
    return u * u * u * (u * (6 * u - 15) + 10)


def turn_profile(u: float, warp: float = 1.0) -> float:
    """Share of the angle turned at share ``u`` of the duration: starts and stops at rest;
    ``warp`` < 1 front-loads the motion like a flick, > 1 makes it late."""
    return smootherstep(min(max(u, 0.0), 1.0) ** warp)


@dataclass(frozen=True)
class ScriptMove:
    """One move of a scripted solve, in body-frame notation, with its timing."""

    move: str  # e.g. "R", "U2", "M'", "y"
    axis: int  # body axis 0, 1, 2 (x, y, z)
    layers: tuple[int, ...]  # layer coordinates along ``axis`` that turn (all three: rotation)
    quarter_turns: int  # signed, right-handed about +axis: -2, -1, +1, +2
    start: float  # seconds
    end: float
    slot: float  # this move's share of the solver's rhythm (turn plus idle after it)
    warp: float = 1.0
    segment: int = 0

    @property
    def is_rotation(self) -> bool:
        return len(self.layers) == 3

    @property
    def total(self) -> float:
        return self.quarter_turns * QUARTER

    def progress(self, t: float) -> float:
        return (t - self.start) / (self.end - self.start)

    def angle(self, t: float) -> float:
        return self.total * turn_profile(self.progress(t), self.warp)


def _weight(move: Move) -> float:
    """Relative duration: doubles a bit longer than quarters, slices and rotations longer."""
    w = 1.5 if move.turns == 2 else 1.0
    if move.is_slice:
        w *= 1.2
    if move.is_rotation:
        w *= 1.8
    return w


def random_moves(rng, n: int, slices: float = 0.08) -> list[str]:
    """Random face moves including doubles, occasionally a slice; never one layer twice."""
    out: list[str] = []
    while len(out) < n:
        m = str(rng.choice(SLICE_MOVES if rng.random() < slices else FACE_MOVES))
        if out and out[-1][0] == m[0]:
            continue
        out.append(m)
    return out


def sample_segment(rng) -> tuple[str, list[str]]:
    """A burst of moves executed without a recognition pause: a known algorithm (maybe
    inverted, maybe after an AUF), random moves, or a whole-cube rotation."""
    roll = rng.random()
    if roll < 0.12:
        return "rotation", [str(rng.choice(ROTATIONS, p=_ROTATION_P))]
    if roll < 0.4:
        return "random", random_moves(rng, int(rng.integers(3, 11)))
    name = str(rng.choice(list(ALGORITHMS)))
    moves = ALGORITHMS[name].split()
    if rng.random() < 0.3:
        moves = [str(m) for m in invert_sequence(parse_sequence(ALGORITHMS[name]))]
        name += "_inv"
    if rng.random() < 0.4 and moves[0][0] != "U":
        moves = [str(rng.choice(["U", "U'", "U2"]))] + moves
    return name, moves


@dataclass
class Script:
    """Moves with timing, and the state after each."""

    start_state: str
    moves: list[ScriptMove]
    segments: list[dict]  # name, first move index, move count, start, end
    tps: float  # layer turns per second of execution time (sum of their slots)
    duration: float
    states: list[str] = field(init=False)  # states[k]: after the first k moves

    def __post_init__(self) -> None:
        self.states = [self.start_state]
        for m in self.moves:
            self.states.append(apply_move(self.states[-1], m.move))
        self._ends = [m.end for m in self.moves]

    def done(self, t: float) -> int:
        """Number of moves completed at time ``t``."""
        return bisect_right(self._ends, t)

    def active(self, t: float) -> ScriptMove | None:
        k = self.done(t)
        if k < len(self.moves) and self.moves[k].start <= t:
            return self.moves[k]
        return None

    def piece_rotations(self, t: float, ref: int) -> np.ndarray:
        """(26, 3, 3) rotation of each piece of ``SLOTS`` at time ``t``, relative to the
        arrangement in ``states[ref]``. Moves between ``ref`` and ``t`` are applied (in
        progress or done) or undone, so ``t`` may lie on either side of the reference."""
        G = np.repeat(E[None], len(SLOTS), 0)
        pos = SLOTS.astype(float)
        for m in self.moves[ref:]:
            if m.start >= t:
                break
            _turn_pieces(G, pos, m, m.angle(t))
        for m in reversed(self.moves[:ref]):
            if m.end <= t:
                break
            _turn_pieces(G, pos, m, m.angle(t) - m.total)
        return G


def _turn_pieces(G: np.ndarray, pos: np.ndarray, m: ScriptMove, angle: float) -> None:
    if angle == 0:
        return
    rot = axis_rotation(E[m.axis], angle)
    sel = np.isin(np.rint(pos[:, m.axis]).astype(int), m.layers)
    G[sel] = rot @ G[sel]
    pos[sel] = pos[sel] @ rot.T


def make_script(
    rng,
    seconds: float = 6.0,
    tps: float | None = None,
    moves: str | None = None,
    start_state: str | None = None,
    pad: float | None = None,
) -> Script:
    """Segments of moves separated by recognition pauses, timed at one TPS with jitter.

    ``moves`` replaces the random segments with one fixed algorithm. ``pad`` fixes the idle
    time before the first and after the last move.
    """
    tps = float(rng.uniform(2, 12)) if tps is None else float(tps)
    if start_state is None:  # a solve ends near solved, so both are common
        n = 25 if rng.random() < 0.5 else int(rng.integers(0, 7))
        start_state = SOLVED
        for m in random_moves(rng, n, slices=0):
            start_state = apply_move(start_state, m)
    if moves is not None:
        segments = [("custom", moves.split())]
    else:
        segments, estimate = [], 0.4
        while estimate < seconds:
            name, seg = sample_segment(rng)
            segments.append((name, seg))
            estimate += sum(_weight(Move.parse(m)) for m in seg) / tps + 0.85

    parsed = [(i, Move.parse(m)) for i, (_, seg) in enumerate(segments) for m in seg]
    raw = [_weight(mv) * float(np.clip(rng.lognormal(0, 0.25), 0.6, 1.6)) for _, mv in parsed]
    turn_raw = sum(w for w, (_, mv) in zip(raw, parsed, strict=True) if not mv.is_rotation)
    n_turns = sum(1 for _, mv in parsed if not mv.is_rotation)
    scale = n_turns / tps / turn_raw if n_turns else 1 / tps

    lead, tail = (pad, pad) if pad is not None else rng.uniform(0.2, 0.6, 2)
    t = last_end = float(lead)
    out: list[ScriptMove] = []
    info: list[dict] = []
    j = 0
    for i, (name, seg) in enumerate(segments):
        if i > 0:
            t = last_end + float(rng.uniform(0.2, 1.5))  # recognition pause
        first, seg_start = len(out), t
        for _ in seg:
            _, mv = parsed[j]
            slot = raw[j] * scale
            fill = rng.uniform(0.6, 0.92)  # a slow solver turns, then hesitates
            cap = 0.3 * (_weight(mv) if not mv.is_rotation else 1.8)
            duration = max(min(fill * slot, cap), min(0.035, slot))
            axis, layers, quarters = body_turn(mv, rng)
            warp = float(rng.uniform(0.75, 1.3))
            out.append(ScriptMove(str(mv), axis, layers, quarters, t, t + duration, slot, warp, i))
            last_end, t = t + duration, t + slot
            j += 1
        info.append(
            {"name": name, "first": first, "count": len(seg), "start": seg_start, "end": last_end}
        )
    return Script(start_state, out, info, tps, last_end + float(tail))


# -------------------------------------------------------------------- pose
@dataclass
class PoseTrack:
    """Body -> camera pose drifting with the hands: slow sinusoids on top of a base pose.
    Amplitude, frequency and phase arrays are (components, 3 camera axes)."""

    R0: np.ndarray
    t0: np.ndarray
    rot_amp: np.ndarray  # radians
    rot_freq: np.ndarray  # Hz
    rot_phase: np.ndarray
    pos_amp: np.ndarray  # piece units
    pos_freq: np.ndarray
    pos_phase: np.ndarray

    @classmethod
    def sample(cls, rng, R0, t0, components: int = 2) -> PoseTrack:
        shape = (components, 3)
        deg = np.radians(rng.uniform(0.5, 4.0, shape))
        pos = rng.uniform(0.05, 0.4, shape) * np.array([1.0, 1.0, 2.0])
        return cls(
            np.asarray(R0, float), np.asarray(t0, float),
            deg, rng.uniform(0.08, 0.6, shape), rng.uniform(0, 2 * math.pi, shape),
            pos, rng.uniform(0.08, 0.6, shape), rng.uniform(0, 2 * math.pi, shape),
        )  # fmt: skip

    def at(self, t: float) -> tuple[np.ndarray, np.ndarray]:
        w = (self.rot_amp * np.sin(2 * math.pi * self.rot_freq * t + self.rot_phase)).sum(0)
        d = (self.pos_amp * np.sin(2 * math.pi * self.pos_freq * t + self.pos_phase)).sum(0)
        return rotvec_matrix(w) @ self.R0, self.t0 + d


def view_rotation(rng, view: str) -> np.ndarray:
    """Base pose for a camera placement: the solver's grip (a little yaw, pitch, roll) seen
    from the camera, which looks down on the cube unless it is above it."""
    if view == "random":
        return random_rotation(rng)
    hold = (
        axis_rotation(E[1], math.radians(rng.uniform(-35, 35)))
        @ axis_rotation(E[0], math.radians(rng.uniform(-20, 20)))
        @ axis_rotation(E[2], math.radians(rng.uniform(-12, 12)))
    )
    elevation = rng.uniform(-12, 12) if view == "top_down" else rng.uniform(5, 40)
    return axis_rotation(E[0], math.radians(elevation)) @ _VIEW_BASE[view] @ hold


def frame_times(rng, duration: float, fps: float, drop_rate: float = 0.0) -> np.ndarray:
    """Capture times on the camera's clock; dropped frames leave gaps as in real clips."""
    slots = np.arange(int(math.ceil(duration * fps)) + 1)
    keep = rng.random(len(slots)) >= drop_rate
    keep[0] = True
    return slots[keep] / fps


# -------------------------------------------------------------------- shot
def _onehot(axis: int) -> list[int]:
    return [int(v) for v in E[axis]]


def _layer_of(point, axis: int) -> int:
    return int(np.clip(np.rint(point[axis]), -1, 1))


def camera_turn(R, move: ScriptMove) -> CameraTurn:
    """A completed layer turn in camera-aligned axes for pose ``R``. A whole quarter turn
    wraps to angle 0, so the direction is read from a small probe angle."""
    probe = 0.1
    axis, layer, angle = to_camera_aligned(R, E[move.axis], move.layers[0], probe)
    sign = 1 if angle > 0 else -1
    return CameraTurn(axis, layer, sign * move.quarter_turns, move.start, move.end)


@dataclass
class Shot:
    """One synthetic clip: the script, the camera, and the cube and hands in front of it."""

    script: Script
    size: tuple[int, int]  # width, height
    K: tuple[float, float, float, float]  # fx, fy, cx, cy
    pose: PoseTrack
    times: np.ndarray  # frame timestamps, seconds
    fps: float
    view: str
    exposure: float  # seconds the shutter is open; the renderer blurs motion over it
    fingers: list = field(default_factory=list)  # rest pose, body frame: (a, b, radius)
    palm: dict | None = None  # rest pose, body frame (render.py's palm dict)
    finger_return: float = 0.18  # seconds for a finger to fall back after a turn

    # ------------------------------------------------------------ hands
    def _carried(self, t: float, carries) -> tuple[np.ndarray, float]:
        """Rotation of a hand part that rides along with the moves ``carries`` selects and
        then falls back (lifted off the surface, so it does not cut through the pieces)."""
        M, lift, ret = np.eye(3), 0.0, self.finger_return
        moves = self.script.moves
        for m in moves[self.script.done(t - ret) :]:
            if m.start >= t:
                break
            if not carries(m):
                continue
            if t < m.end:
                angle = m.angle(t)
            else:
                v = (t - m.end) / ret
                angle = m.total * (1 - smootherstep(v))
                lift = max(lift, math.sin(math.pi * min(v, 1.0)))
            M = axis_rotation(E[m.axis], angle) @ M
        return M, lift

    def hands_at(self, t: float) -> tuple[list, dict | None]:
        """Fingers resting on a turning layer turn with it; the palm only with rotations."""
        fingers = []
        for a, b, r in self.fingers:
            a, b = np.asarray(a, float), np.asarray(b, float)
            n = np.zeros(3)
            i = int(np.argmax(np.abs(a)))
            n[i] = np.sign(a[i])
            tip = a - r * n  # where the finger touches the cube
            M, lift = self._carried(t, lambda m, tip=tip: _layer_of(tip, m.axis) in m.layers)
            s = 1 + 0.25 * lift
            fingers.append(((M @ a * s).tolist(), (M @ b * s).tolist(), r))
        palm = self.palm
        if palm is not None:
            M, lift = self._carried(t, lambda m: m.is_rotation)
            palm = {
                **palm,
                "centre": (M @ np.asarray(palm["centre"]) * (1 + 0.25 * lift)).tolist(),
                "R": (M @ np.asarray(palm["R"])).tolist(),
            }
        return fingers, palm

    # ------------------------------------------------------------ labels
    def label(self, i: int) -> dict:
        """render.py's label fields for frame ``i``, plus timestamp, turn in body and
        camera-aligned axes, move in progress and whole-cube rotation in progress."""
        t = float(self.times[i])
        sc = self.script
        ref = sc.done(t)
        m = sc.active(t)
        R_hands, tvec = self.pose.at(t)
        R = R_hands
        turn = turn_camera = rotation = move = None
        if m is not None:
            angle = m.angle(t)
            move = {"index": ref, "move": m.move, "progress": round(m.progress(t), 4)}
            if m.is_rotation:
                R = R_hands @ axis_rotation(E[m.axis], angle)
                rotation = {"move": m.move, "axis": _onehot(m.axis), "angle": angle}
            else:
                turn = {"axis": _onehot(m.axis), "layer": m.layers[0], "angle": angle}
                axis, layer, cam_angle = to_camera_aligned(R, E[m.axis], m.layers[0], angle)
                turn_camera = {"axis": axis, "layer": layer, "angle": cam_angle}
        G = sc.piece_rotations(t, ref)
        verts = np.einsum("nij,nkj->nki", G, SLOTS[:, None, :] + _PIECE_CORNERS[None])
        pts = project(verts.reshape(-1, 3), R_hands, tvec, self.K)
        w, h = self.size
        lo, hi = pts.min(0), pts.max(0)
        bbox = [max(0.0, lo[0]), max(0.0, lo[1]), min(float(w), hi[0]), min(float(h), hi[1])]
        return {
            "frame": i,
            "timestamp": t,
            "size": [w, h],
            "K": list(self.K),
            "has_cube": True,
            "R": np.round(R, 8).tolist(),
            "t": np.round(tvec, 6).tolist(),
            "state": sc.states[ref],
            "turn": turn,
            "turn_camera": turn_camera,
            "move": move,
            "rotation": rotation,
            "moves_done": ref,
            "corners": np.round(project(CORNERS, R, tvec, self.K), 3).tolist(),
            "bbox": [round(float(v), 3) for v in bbox],
            "fingers": len(self.fingers),
        }

    def nearest_frame(self, t: float) -> int:
        return int(np.argmin(np.abs(self.times - t)))

    def camera_turns(self) -> list[tuple[int, CameraTurn]]:
        """(move index, CameraTurn) per layer turn, camera-aligned at its midpoint frame."""
        out = []
        for k, m in enumerate(self.script.moves):
            if not m.is_rotation:
                R, _ = self.pose.at(float(self.times[self.nearest_frame((m.start + m.end) / 2)]))
                out.append((k, camera_turn(R, m)))
        return out

    def summary(self, name: str) -> dict:
        """Ground truth for ``sequence.json``."""
        sc = self.script
        moves = [
            {"index": k, "move": m.move, "start": m.start, "end": m.end,
             "axis": _onehot(m.axis), "layers": list(m.layers),
             "quarter_turns": m.quarter_turns, "rotation": m.is_rotation, "segment": m.segment}
            for k, m in enumerate(sc.moves)
        ]  # fmt: skip
        turns = [
            {"move_index": k, "axis": c.axis, "layer": c.layer,
             "quarter_turns": c.quarter_turns, "start": c.start, "end": c.end}
            for k, c in self.camera_turns()
        ]  # fmt: skip
        rotations = [
            {"move_index": k, "move": m.move, "axis": _onehot(m.axis),
             "quarter_turns": m.quarter_turns, "start": m.start, "end": m.end}
            for k, m in enumerate(sc.moves) if m.is_rotation
        ]  # fmt: skip
        return {
            "version": 1,
            "name": name,
            "fps": self.fps,
            "frames": len(self.times),
            "duration": sc.duration,
            "size": list(self.size),
            "K": list(self.K),
            "view": self.view,
            "exposure": self.exposure,
            "tps": sc.tps,
            "start_state": sc.start_state,
            "end_state": sc.states[-1],
            "moves": moves,
            "camera_turns": turns,
            "rotations": rotations,
            "segments": sc.segments,
        }


def make_shot(
    rng,
    script: Script,
    width: int,
    height: int,
    fps: float = 60,
    view: str | None = None,
    drop_rate: float = 0.0,
) -> Shot:
    """Camera, base pose and drift for a script. The cube stays inside the frame."""
    view = str(rng.choice(SYNTH_VIEWS, p=[0.4, 0.25, 0.15, 0.2])) if view is None else view
    hfov = math.radians(rng.uniform(55, 82))
    fx = (width / 2) / math.tan(hfov / 2)
    K = (fx, fx, width / 2, height / 2)
    times = frame_times(rng, script.duration, fps, drop_rate)
    probe = np.linspace(0, script.duration, 25)
    for attempt in range(50):
        R0 = view_rotation(rng, view)
        size = math.exp(rng.uniform(math.log(0.12), math.log(0.45)))  # cube / frame height
        if attempt > 25:
            size *= 0.6
        depth = fx * 4.2 / (size * height)
        u, v = rng.uniform(0.3, 0.7) * width, rng.uniform(0.3, 0.7) * height
        t0 = np.array([(u - K[2]) * depth / fx, (v - K[3]) * depth / fx, depth])
        pose = PoseTrack.sample(rng, R0, t0)
        pts = np.vstack([project(CORNERS * 1.2, *pose.at(t), K) for t in probe])
        if pts.min() >= 0 and (pts[:, 0] <= width).all() and (pts[:, 1] <= height).all():
            break
    exposure = math.exp(rng.uniform(math.log(1 / 400), math.log(min(1 / 50, 0.9 / fps))))
    return Shot(script, (width, height), K, pose, times, fps, view, exposure)
