"""Learned per-frame turn model: from a crop around the cube, is a layer mid-turn, which
one and at what angle (a ``TurnEstimate``, see ``mlcube.moves.turns`` for the axes).

The network sees only a square crop around the detected box, so it predicts camera-aligned
axes, which need no colours or pose. Outputs (one vector of ``N_OUT`` numbers):

- ``[0]`` turning logit: some layer is visibly out of line (|angle| above ~5 degrees).
- ``[1:10]`` axis x layer logits, class ``3 * axis + layer + 1``.
- ``[10:28]`` per axis-layer class k, (sin 4a, cos 4a) at ``10 + 2k``. A layer looks the
  same every 90 degrees, so a frame's angle lives in [-45, 45) degrees with both ends
  identical; 4a puts that range on a full circle, so the regression has no seam.

Why one angle per class: the angle is the layer's rotation relative to the other two thirds of
the cube, so the same broken seam reads as +a for layer +1 and -a for layer -1 (and near a
canonical-pose boundary, as a turn about another axis with its own sign). A shared angle has to
average the hypotheses the network is unsure between, towards 0; per-class angles keep every
(axis, layer, angle) hypothesis self-consistent, and the estimate takes the most likely one.

Training and inference share ``crop_cube``; training only adds jitter and the 8 flips and
quarter rotations of the crop (``d4_image`` / ``d4_label``), whose effect on the camera-aligned
label is exact. Heavy imports (torch, ultralytics, coremltools) are lazy.
"""

from __future__ import annotations

import math
from pathlib import Path

import cv2
import numpy as np

from mlcube.detection.cube import CubeDetection
from mlcube.moves.turns import TurnEstimate, wrap_angle

INPUT = 160  # network input side, pixels
MARGIN = 1.25  # crop side / longer box side: the whole cube plus a little context
GREY = 114  # fill outside the frame, as in the detector's letterbox
N_OUT = 28  # turning, 9 axis-layer logits, 9 x (sin 4a, cos 4a)
TURNING_DEG = 5.0  # |angle| that counts as visibly turning; the target ramps over +-2 degrees
TURNING_RAMP = 2.0


# --------------------------------------------------------------------------- crops
def square_around(box, margin: float = MARGIN) -> tuple[float, float, float]:
    """(centre x, centre y, side) of the square crop for a box (x1, y1, x2, y2)."""
    x1, y1, x2, y2 = (float(v) for v in box)
    return (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1, 1.0) * margin


def crop_square(image: np.ndarray, cx: float, cy: float, side: float, size: int) -> np.ndarray:
    """``size`` x ``size`` resample of the square (cx, cy, side); outside the image is grey.

    Cuts the integer window, pads what falls outside the image, then resizes with area
    averaging so a large cube is not aliased when it is shrunk.
    """
    x0, y0 = int(math.floor(cx - side / 2)), int(math.floor(cy - side / 2))
    n = max(1, int(math.ceil(side)))
    h, w = image.shape[:2]
    win = image[max(0, y0) : min(h, y0 + n), max(0, x0) : min(w, x0 + n)]
    if win.shape[0] != n or win.shape[1] != n:
        top, left = max(0, -y0), max(0, -x0)
        win = cv2.copyMakeBorder(
            win, top, n - win.shape[0] - top, left, n - win.shape[1] - left,
            cv2.BORDER_CONSTANT, value=(GREY, GREY, GREY),
        )  # fmt: skip
    interp = cv2.INTER_AREA if n > size else cv2.INTER_LINEAR
    return cv2.resize(win, (size, size), interpolation=interp)


def crop_cube(frame: np.ndarray, box, size: int = INPUT, margin: float = MARGIN) -> np.ndarray:
    """The network's input crop (BGR uint8) for a box from a label or a ``CubeDetection``."""
    return crop_square(frame, *square_around(box, margin), size)


# -------------------------------------------------------------------------- labels
def class_index(axis: int, layer: int) -> int:
    return 3 * int(axis) + int(layer) + 1


def class_axis_layer(k: int) -> tuple[int, int]:
    return int(k) // 3, int(k) % 3 - 1


def encode_angle(angle: float) -> tuple[float, float]:
    """(sin 4a, cos 4a): [-45, 45) degrees onto a circle without a seam."""
    return math.sin(4 * angle), math.cos(4 * angle)


def decode_angle(s: float, c: float) -> float:
    return wrap_angle(math.atan2(s, c) / 4)


def turning_target(angle: float) -> float:
    """Soft 'visibly turning' target: 0 below 3 degrees, 1 above 7, linear between."""
    deg = abs(math.degrees(wrap_angle(angle)))
    return float(np.clip((deg - TURNING_DEG + TURNING_RAMP) / (2 * TURNING_RAMP), 0.0, 1.0))


def d4_matrix(k: int) -> np.ndarray:
    """Camera-frame matrix of crop transform ``k`` (0-7): transpose if bit 2, then mirror
    left-right if bit 0, then up-down if bit 1. z (depth) is unchanged."""
    a = np.eye(3)
    if k & 4:
        a = a[[1, 0, 2]]
    if k & 1:
        a = np.diag([-1.0, 1, 1]) @ a
    if k & 2:
        a = np.diag([1.0, -1, 1]) @ a
    return a


def d4_image(image: np.ndarray, k: int) -> np.ndarray:
    if k & 4:
        image = image.transpose(1, 0, 2)
    if k & 1:
        image = image[:, ::-1]
    if k & 2:
        image = image[::-1]
    return np.ascontiguousarray(image)


def d4_label(k: int, axis: int, layer: int, angle: float) -> tuple[int, int, float]:
    """Camera-aligned turn label after crop transform ``k``.

    With A e_axis = s e_new, the layer moves to s * layer, and a rotation about the axis by a
    maps to one about the new axis by det(A) * s * a (a mirror reverses the sense of turning).
    """
    a = d4_matrix(k)
    col = a[:, axis]
    new = int(np.argmax(np.abs(col)))
    s = int(np.sign(col[new]))
    return new, s * int(layer), wrap_angle(float(np.linalg.det(a)) * s * float(angle))


# ------------------------------------------------------------------------- network
def build_net(arch: str = "yolo11n", size: int = INPUT, init: str | Path | None = None):
    """The turn network (torch). ``yolo11n``: YOLO11-nano backbone (layers 0-10), optionally
    initialised from a detector checkpoint such as ``models/cube_det_v3.pt``; ``yolo11n_p4``
    also feeds the head the stride-16 features of layer 6, for finer geometry. ``tiny``: a
    small plain CNN for tests. The head flattens the feature maps, which keeps where in the
    crop the turning layer is (top / bottom / ...)."""
    import torch
    from torch import nn

    def conv(cin, cout, stride):
        return nn.Sequential(
            nn.Conv2d(cin, cout, 3, stride, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU()
        )

    if arch == "tiny":
        backbone = nn.Sequential(
            conv(3, 16, 2), conv(16, 32, 2), conv(32, 64, 2), conv(64, 64, 2), conv(64, 64, 2)
        )
        channels = 64
    elif arch in ("yolo11n", "yolo11n_p4"):
        from ultralytics.nn.tasks import DetectionModel

        backbone = DetectionModel("yolo11n.yaml", nc=1, verbose=False).model[:11]
        channels = 256
        if init:
            ckpt = torch.load(str(init), map_location="cpu", weights_only=False)
            src = (ckpt.get("ema") or ckpt["model"]).float().state_dict()
            n_layers = len(backbone)
            state = {
                k.split(".", 1)[1]: v
                for k, v in src.items()
                if k.startswith("model.") and int(k.split(".")[1]) < n_layers
            }
            backbone.load_state_dict(state)
    else:
        raise ValueError(f"unknown arch {arch!r}")

    def reduce(cin, cout):
        return nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout), nn.SiLU())

    grid = math.ceil(size / 32)
    p4 = arch == "yolo11n_p4"
    width = 64 * grid * grid + (32 * (2 * grid) ** 2 if p4 else 0)

    class TurnNet(nn.Module):
        def __init__(self):
            super().__init__()
            self.backbone = backbone
            self.reduce = reduce(channels, 64)
            if p4:
                self.reduce4 = reduce(128, 32)  # layer 6 of YOLO11n: 128 channels, stride 16
            self.fc = nn.Sequential(
                nn.Flatten(), nn.Linear(width, 256), nn.SiLU(), nn.Dropout(0.2),
                nn.Linear(256, N_OUT),
            )  # fmt: skip

        def forward(self, x):  # x: (B, 3, size, size) RGB in 0..1
            if not p4:
                return self.fc(self.reduce(self.backbone(x)))
            for i, layer in enumerate(self.backbone):
                x = layer(x)
                if i == 6:
                    fine = self.reduce4(x).flatten(1)
            return self.fc(torch.cat([fine, self.reduce(x).flatten(1)], 1))

    return TurnNet()


def to_input(crops_bgr: list[np.ndarray] | np.ndarray) -> np.ndarray:
    """BGR uint8 crops -> (B, 3, H, W) float32 RGB in 0..1, the network's input."""
    batch = np.asarray(crops_bgr)
    if batch.ndim == 3:
        batch = batch[None]
    return np.ascontiguousarray(batch[..., ::-1].transpose(0, 3, 1, 2), np.float32) / 255


def decode_outputs(out: np.ndarray, timestamp: float = 0.0) -> TurnEstimate:
    """One output vector (``N_OUT``) -> TurnEstimate. The angle is the one predicted for the
    most likely axis-layer class."""
    out = np.asarray(out, np.float64).reshape(N_OUT)
    turning = 1 / (1 + math.exp(-float(np.clip(out[0], -50, 50))))
    logits = out[1:10]
    probs = np.exp(logits - logits.max())
    probs /= probs.sum()
    k = int(np.argmax(probs))
    axis, layer = class_axis_layer(k)
    s, c = out[10 + 2 * k], out[11 + 2 * k]
    return TurnEstimate(
        timestamp=float(timestamp), turning=turning, axis=axis, layer=layer,
        angle=decode_angle(s, c), confidence=float(probs[k]),
        axis_layer_probs=probs.reshape(3, 3),
    )  # fmt: skip


class TurnModel:
    """Runs the turn network on a frame: ``.mlpackage`` (Core ML), ``.pt`` (torch, MPS if
    available) or an in-memory torch module (tests)."""

    def __init__(self, source, size: int = INPUT, margin: float = MARGIN, device: str = "auto"):
        self.size, self.margin = size, margin
        self._coreml = self._net = None
        if isinstance(source, (str, Path)):
            path = Path(source)
            if path.suffix == ".mlpackage":
                import coremltools as ct  # imported lazily: only needed with the ml extras

                self._coreml = ct.models.MLModel(str(path))
                meta = self._coreml.user_defined_metadata
                self.size = int(meta.get("size", size))
                self.margin = float(meta.get("margin", margin))
                spec = self._coreml.get_spec().description
                self._input, self._output = spec.input[0].name, spec.output[0].name
                return
            import torch

            ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
            cfg = ckpt["config"]
            self.size, self.margin = int(cfg["size"]), float(cfg["margin"])
            net = build_net(cfg["arch"], self.size)
            net.load_state_dict(ckpt["state_dict"])
        else:
            net = source
        import torch

        if device == "auto":
            device = "mps" if torch.backends.mps.is_available() else "cpu"
        self._device = device
        self._net = net.to(device).eval()

    def raw(self, crops_bgr) -> np.ndarray:
        """(B, N_OUT) network outputs for a batch of crops from ``crop_cube``."""
        x = to_input(crops_bgr)
        if self._coreml is not None:  # exported for batch 1
            run = self._coreml.predict
            return np.concatenate(
                [np.asarray(run({self._input: x[i : i + 1]})[self._output]) for i in range(len(x))]
            ).reshape(len(x), N_OUT)
        import torch

        with torch.no_grad():
            return self._net(torch.from_numpy(x).to(self._device)).float().cpu().numpy()

    def crop(self, frame_bgr: np.ndarray, det: CubeDetection) -> np.ndarray:
        return crop_cube(frame_bgr, det.box, self.size, self.margin)

    def predict(self, frame_bgr: np.ndarray, det: CubeDetection, timestamp: float) -> TurnEstimate:
        return decode_outputs(self.raw(self.crop(frame_bgr, det))[0], timestamp)
