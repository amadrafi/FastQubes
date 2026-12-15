"""Contract between per-frame turn perception and the move decoder.

Camera-aligned axes. A cube's outline is the same under its 24 rotations, and
``mlcube.geometry.canonical_rotation`` picks the pose whose body axes are closest to the
camera's. Axis 0, 1, 2 below are that canonical pose's body axes: the cube axis nearest to
camera x (image right), camera y (image down) and camera z (away from the camera). Layer
-1, 0, +1 is the slice of pieces at that coordinate along the axis, so on axis 1 layer +1 is
the layer at the bottom of the image, and on axis 2 layer -1 is the layer nearest the camera.

Angles and quarter turns are right-handed about the +axis direction. A face turn that is
clockwise when looking at the face from outside (``R``, ``U``, ... in ``mlcube.state.cube``)
is -90 degrees about that face's outward normal. A layer looks the same every 90 degrees, so a
single frame's angle is wrapped to [-pi/4, pi/4); the decoder unwraps it over time.

The axes are camera-relative on purpose: a turn model can read them from pixels alone, without
colours or a full pose. ``mlcube.moves.view`` maps them to the solver's notation for a given
camera placement.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from mlcube.geometry import CUBE_ROTATIONS, canonical_rotation
from mlcube.moves.notation import Move

QUARTER = math.pi / 2


def wrap_angle(angle: float) -> float:
    """Wrap to [-pi/4, pi/4): a layer looks the same every quarter turn."""
    return (angle + math.pi / 4) % QUARTER - math.pi / 4


def to_camera_aligned(
    R: np.ndarray, axis: np.ndarray, layer: int, angle: float
) -> tuple[int, int, float]:
    """A layer turn given in the body frame of pose ``R`` -> (axis, layer, angle) in
    camera-aligned axes. ``axis`` is a unit body axis (the synthetic labels' one-hot
    ``turn["axis"]``); ``angle`` is right-handed about it, in radians.
    """
    _, k = canonical_rotation(np.asarray(R, float))
    # R @ g is the canonical pose, so canonical body coordinates are g.T @ body coordinates.
    a = CUBE_ROTATIONS[k].T @ np.asarray(axis, float)
    i = int(np.argmax(np.abs(a)))
    s = 1 if a[i] > 0 else -1
    return i, s * int(layer), wrap_angle(s * float(angle))


@dataclass(frozen=True)
class TurnEstimate:
    """What one frame shows about the layer caught mid-turn (output of the turn model)."""

    timestamp: float  # seconds
    turning: float  # P(some layer is visibly out of line with the rest)
    axis: int  # 0, 1, 2: camera-aligned axis of the most likely turning layer
    layer: int  # -1, 0, +1
    angle: float  # radians in [-pi/4, pi/4), right-handed about +axis
    confidence: float  # P(axis, layer) of the chosen pair, given that a layer is turning
    axis_layer_probs: np.ndarray | None = None  # (3, 3) P(axis, layer + 1), sums to 1


@dataclass(frozen=True)
class CameraTurn:
    """A completed layer turn in camera-aligned axes, independent of camera placement."""

    axis: int  # 0, 1, 2
    layer: int  # -1, 0, +1
    quarter_turns: int  # signed, right-handed about +axis: -2, -1, +1 or +2
    start: float  # seconds
    end: float


@dataclass(frozen=True)
class TimedMove:
    """A move in the solver's notation with when it happened."""

    move: Move
    start: float  # seconds
    end: float
