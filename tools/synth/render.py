"""Synthetic cube images with exact labels, rendered with Blender (bpy).

Runs in its own environment because Blender's Python module pins the Python version:

    uv venv --python 3.13 .venv-synth
    uv pip install --python .venv-synth/bin/python bpy numpy opencv-python
    .venv-synth/bin/python tools/synth/render.py --out data/synth/v1 --n 5000

Every sample is a JPEG plus a JSON label holding the camera intrinsics, the cube pose,
the cube state, the layer caught mid-turn (if any), the 8 projected cube corners and the
bounding box. The cube is a stickerless 3x3 built from 26 bevelled pieces; skin-coloured
capsules stand in for fingers. The cube is rendered on a transparent film and composited
over a background image, then blurred / noised like webcam footage.

``--tops`` renders what a detector trained on the samples above lost: one face, often plain and
mostly white or yellow, turned to the camera, with a maker's logo on the white centre and layers
smeared by a fast turn, at the distance of a solve (docs/findings/plain-tops.html). Without it the
samples are the same as before, number by number.

Frames: the cube body frame is x = right, y = up, z = front in piece units (corners at
+-1.5), matching ``mlcube.state.cube``. The camera frame is OpenCV's (x right, y down,
z forward). ``R`` and ``t`` in the label map body to camera.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mlcube.state.cube import _LOOKUP, FACES, SOLVED, apply_move  # noqa: E402

PIECE = 0.97  # piece edge length (pitch is 1.0, so thin gaps show the dark core)
HALF = 1.5
CORNERS = np.array(
    [[x, y, z] for x in (-HALF, HALF) for y in (-HALF, HALF) for z in (-HALF, HALF)], float
)
# Nominal stickerless plastic colours (linear-ish RGB), jittered per sample.
BASE_RGB = {
    "U": (0.95, 0.95, 0.95),  # white
    "R": (0.80, 0.04, 0.05),  # red
    "F": (0.05, 0.60, 0.10),  # green
    "D": (0.95, 0.85, 0.05),  # yellow
    "L": (1.00, 0.28, 0.02),  # orange
    "B": (0.02, 0.15, 0.75),  # blue
}
MOVES = [f + s for f in "URFDLB" for s in ("", "'", "2")]
TO_BLENDER = np.diag([1.0, -1.0, -1.0])  # OpenCV camera frame <-> Blender camera frame
LOGO = 128  # pixels to a side of the logo's image


# ---------------------------------------------------------------- scene setup
def _material(name: str, rgb=(0.5, 0.5, 0.5), roughness=0.35):
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*rgb, 1.0)
    bsdf.inputs["Roughness"].default_value = roughness
    return mat


def _set_colour(mat, rgb, roughness=None) -> None:
    bsdf = mat.node_tree.nodes["Principled BSDF"]
    bsdf.inputs["Base Color"].default_value = (*[float(c) for c in rgb], 1.0)
    if roughness is not None:
        bsdf.inputs["Roughness"].default_value = float(roughness)


class Scene:
    """Builds the Blender scene once; ``render`` re-poses and re-colours it per sample."""

    MAX_FINGERS = 8

    def __init__(self, width: int, height: int, samples: int = 16):
        bpy.ops.wm.read_factory_settings(use_empty=True)
        self.scene = s = bpy.context.scene
        self.w, self.h = width, height
        s.render.engine = "BLENDER_EEVEE"
        s.eevee.taa_render_samples = samples
        s.render.resolution_x, s.render.resolution_y = width, height
        s.render.resolution_percentage = 100
        s.render.film_transparent = True
        s.render.image_settings.file_format = "PNG"
        s.render.image_settings.color_mode = "RGBA"
        s.render.image_settings.compression = 0
        s.view_settings.view_transform = "Standard"  # keep colours saturated like a webcam

        cam_data = bpy.data.cameras.new("cam")
        cam_data.sensor_fit = "HORIZONTAL"
        cam_data.clip_start, cam_data.clip_end = 0.5, 2000
        self.cam = bpy.data.objects.new("cam", cam_data)  # at origin, looking down -Z
        s.collection.objects.link(self.cam)
        s.camera = self.cam

        self.world = bpy.data.worlds.new("world")
        self.world.use_nodes = True
        s.world = self.world

        self.face_mats = {f: _material(f"face_{f}", BASE_RGB[f]) for f in FACES}
        self.core_mat = _material("core", (0.01, 0.01, 0.01), 0.5)
        self.skin_mat = _material("skin", (0.8, 0.55, 0.45), 0.55)

        self.pieces = self._build_pieces()
        self.logo, self.logo_image = self._build_logo()
        self.fingers = self._build_fingers()
        self.palm = self._primitive("palm", "sphere")
        self.lights = [self._light(i) for i in range(3)]

    def _primitive(self, name: str, kind: str):
        if kind == "sphere":
            bpy.ops.mesh.primitive_uv_sphere_add(radius=1.0, segments=24, ring_count=12)
        elif kind == "cylinder":
            bpy.ops.mesh.primitive_cylinder_add(radius=1.0, depth=1.0, vertices=24)
        obj = bpy.context.object
        obj.name = name
        obj.data.materials.append(self.skin_mat)
        for poly in obj.data.polygons:
            poly.use_smooth = True
        return obj

    def _build_pieces(self):
        pieces = []
        for x in (-1, 0, 1):
            for y in (-1, 0, 1):
                for z in (-1, 0, 1):
                    if (x, y, z) == (0, 0, 0):
                        continue
                    bpy.ops.mesh.primitive_cube_add(size=PIECE)
                    obj = bpy.context.object
                    for f in FACES:
                        obj.data.materials.append(self.face_mats[f])
                    obj.data.materials.append(self.core_mat)
                    # Cut-off piece corners leave the diamond-shaped dark gaps seen where
                    # four pieces of a modern speedcube meet; edges themselves stay tight.
                    corner = obj.modifiers.new("corner", "BEVEL")
                    corner.affect, corner.segments = "VERTICES", 3
                    bevel = obj.modifiers.new("bevel", "BEVEL")
                    bevel.width, bevel.segments = 0.09, 4
                    normals = [tuple(int(round(c)) for c in p.normal) for p in obj.data.polygons]
                    pieces.append(((x, y, z), obj, normals))
        return pieces

    def _build_fingers(self):
        return [
            (
                self._primitive(f"finger{i}", "cylinder"),
                self._primitive(f"tip{i}a", "sphere"),
                self._primitive(f"tip{i}b", "sphere"),
            )
            for i in range(self.MAX_FINGERS)
        ]

    def _build_logo(self):
        """A see-through square that carries the logo, just above the white centre."""
        bpy.ops.mesh.primitive_plane_add(size=1.0)
        obj = bpy.context.object
        mat = _material("logo", roughness=0.4)
        nodes, links = mat.node_tree.nodes, mat.node_tree.links
        image = bpy.data.images.new("logo", LOGO, LOGO, alpha=True)
        tex = nodes.new("ShaderNodeTexImage")
        tex.image = image
        bsdf = nodes["Principled BSDF"]
        links.new(tex.outputs["Color"], bsdf.inputs["Base Color"])
        links.new(tex.outputs["Alpha"], bsdf.inputs["Alpha"])
        obj.data.materials.append(mat)
        obj.hide_render = True
        return obj, image

    def _light(self, i: int):
        data = bpy.data.lights.new(f"sun{i}", "SUN")
        obj = bpy.data.objects.new(f"sun{i}", data)
        self.scene.collection.objects.link(obj)
        return obj

    # ------------------------------------------------------------ per sample
    def render(self, sample: dict, path: str) -> np.ndarray:
        """Pose the scene from ``sample`` and return the RGBA render (uint8, BGRA order)."""
        self.setup(sample)
        root_m = root_matrix(sample["R"], sample["t"])
        self.place_pieces(sample, root_m, sample["turn"])
        self.colour_pieces(sample["state"])
        self.place_hands(root_m, sample["fingers"], sample["palm"])
        if not sample.get("sweep"):
            return self.shoot(path)
        # A layer turning while the shutter is open: the mean over the angles it passes.
        # Few samples each, as the mean smooths them (a sample costs a wait for the shadows).
        samples, total = self.scene.eevee.taa_render_samples, 0.0
        self.scene.eevee.taa_render_samples = 4
        for angle in sample["sweep"]:
            self.place_pieces(sample, root_m, {**sample["turn"], "angle": angle})
            layer = self.shoot(path).astype(np.float32)
            layer[..., :3] *= layer[..., 3:] / 255
            total = total + layer / len(sample["sweep"])
        self.scene.eevee.taa_render_samples = samples
        total[..., :3] /= np.maximum(total[..., 3:] / 255, 1e-3)
        return np.clip(total, 0, 255).round().astype(np.uint8)

    def place_pieces(self, sample: dict, root_m, turn: dict | None) -> None:
        """The 26 pieces and the logo, one layer turned."""
        for pos, obj, _ in self.pieces:
            obj.hide_render = not sample["has_cube"]
            local = np.diag([sample["piece_scale"]] * 3 + [1.0])
            local[:3, 3] = pos
            if turn and int(np.dot(pos, turn["axis"])) == turn["layer"]:
                local = _axis_rotation(turn["axis"], turn["angle"]) @ local
            obj.matrix_world = root_m @ Matrix(local.tolist())
        logo = sample.get("logo")
        self.logo.hide_render = not (logo and sample["has_cube"])
        if logo:
            n = np.array([0, 1, 0])  # U, the white centre
            local = np.eye(4)
            local[:3, :3] = _align_z(n) * logo["size"]
            local[:3, 3] = n * (1 + sample["piece_scale"] * PIECE / 2 + 0.006)
            if turn and int(np.dot(n, turn["axis"])) == turn["layer"]:
                local = _axis_rotation(turn["axis"], turn["angle"]) @ local
            self.logo.matrix_world = root_m @ Matrix(local.tolist())

    def setup(self, sample: dict) -> None:
        """Everything but the pose: lens, piece shape, colours, skin, lights."""
        self.cam.data.angle = sample["hfov"]
        for pos, obj, _ in self.pieces:
            centre = sum(map(abs, pos)) == 1
            obj.modifiers["bevel"].width = sample["bevel"]
            obj.modifiers["corner"].width = sample["corner"] * (
                sample.get("round_centre", 1.0) if centre else 1.0
            )
        if sample.get("logo"):
            self.logo_image.pixels.foreach_set(logo_pixels(sample["logo"]).ravel())
            self.logo_image.update()
        for f, rgb in sample["colours"].items():
            _set_colour(self.face_mats[f], rgb, sample["roughness"])
        _set_colour(self.skin_mat, sample["skin"])
        for i, obj in enumerate(self.lights):
            used = i < len(sample["lights"])
            obj.hide_render = not used
            if used:
                direction, strength, colour, angle = sample["lights"][i]
                rot = np.eye(4)
                rot[:3, :3] = _align_z(-np.array(direction))  # suns shine along local -Z
                obj.matrix_world = Matrix(rot.tolist())
                obj.data.energy, obj.data.color, obj.data.angle = strength, colour, angle
        bg = self.world.node_tree.nodes["Background"]
        bg.inputs[0].default_value = (*sample["ambient_colour"], 1.0)
        bg.inputs[1].default_value = sample["ambient"]

    def colour_pieces(self, state: str) -> None:
        """Facelet colours of ``state`` on the pieces at their home positions."""
        for pos, obj, normals in self.pieces:
            for poly, n in zip(obj.data.polygons, normals, strict=True):
                outward = sum(a * b for a, b in zip(pos, n, strict=True)) == 1
                index = FACES.index(state[_LOOKUP[(pos, n)]]) if outward else 6
                if poly.material_index != index:
                    poly.material_index = index

    def place_hands(self, root_m, fingers: list, palm: dict | None) -> None:
        """Finger capsules (a, b, radius) and palm, given in the body frame."""
        for i, (cyl, tip_a, tip_b) in enumerate(self.fingers):
            used = i < len(fingers)
            for obj in (cyl, tip_a, tip_b):
                obj.hide_render = not used
            if not used:
                continue
            a, b, r = fingers[i]
            a, b = np.array(a), np.array(b)
            axis = (b - a) / np.linalg.norm(b - a)
            m = np.eye(4)
            m[:3, :3] = _align_z(axis) @ np.diag([r, r, np.linalg.norm(b - a)])
            m[:3, 3] = (a + b) / 2
            cyl.matrix_world = root_m @ Matrix(m.tolist())
            for obj, p in ((tip_a, a), (tip_b, b)):
                m = np.diag([r, r, r, 1.0])
                m[:3, 3] = p
                obj.matrix_world = root_m @ Matrix(m.tolist())

        self.palm.hide_render = palm is None
        if palm is not None:
            m = np.eye(4)
            m[:3, :3] = np.array(palm["R"]) @ np.diag(palm["scale"])
            m[:3, 3] = palm["centre"]
            self.palm.matrix_world = root_m @ Matrix(m.tolist())

    def shoot(self, path: str) -> np.ndarray:
        """Render the scene as posed to ``path``; RGBA uint8 in BGRA order."""
        self.scene.render.filepath = path
        bpy.ops.render.render(write_still=True)
        return cv2.imread(path, cv2.IMREAD_UNCHANGED)


def root_matrix(R, t) -> Matrix:
    """Body -> Blender world for an OpenCV pose (the camera sits at the world origin)."""
    root = np.eye(4)
    root[:3, :3] = TO_BLENDER @ np.asarray(R)
    root[:3, 3] = TO_BLENDER @ np.asarray(t)
    return Matrix(root.tolist())


def _axis_rotation(axis, angle: float) -> np.ndarray:
    """4x4 right-handed rotation by ``angle`` about a unit axis."""
    k = np.asarray(axis, float)
    kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    m = np.eye(4)
    m[:3, :3] = np.eye(3) + math.sin(angle) * kx + (1 - math.cos(angle)) * kx @ kx
    return m


def _align_z(direction) -> np.ndarray:
    """Rotation matrix whose third column is ``direction``."""
    z = np.asarray(direction, float)
    z = z / np.linalg.norm(z)
    helper = np.array([1.0, 0, 0]) if abs(z[0]) < 0.9 else np.array([0, 1.0, 0])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


# ------------------------------------------------------------- random sample
def random_rotation(rng) -> np.ndarray:
    q = rng.normal(size=4)
    w, x, y, z = q / np.linalg.norm(q)
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


def near_face_on(rng) -> np.ndarray:
    """One face roughly towards the camera, as when looking down at a cube being solved."""
    axes = np.eye(3)[rng.permutation(3)] * rng.choice([-1.0, 1.0], size=(3, 1))
    if np.linalg.det(axes) < 0:
        axes[0] *= -1
    axis = rng.normal(size=3)
    tilt = _axis_rotation(axis / np.linalg.norm(axis), math.radians(rng.uniform(0, 40)))[:3, :3]
    return tilt @ axes


def face_towards(rng, face: str, tilt: float) -> np.ndarray:
    """``face`` towards the camera, turned at random in the picture and tilted by ``tilt``."""
    to_camera = _align_z(-face_normal(face)).T  # its normal -> (0, 0, -1): at the camera
    lean = rng.uniform(0, 2 * math.pi)
    tilted = _axis_rotation([math.cos(lean), math.sin(lean), 0], tilt)
    return (tilted @ _axis_rotation([0, 0, 1], rng.uniform(0, 2 * math.pi)))[:3, :3] @ to_camera


def face_normal(face: str) -> np.ndarray:
    n = np.zeros(3)
    n["RUFLDB".index(face) % 3] = 1 if face in "RUF" else -1
    return n


def project(points_body, R, t, K) -> np.ndarray:
    cam = points_body @ R.T + t
    return np.column_stack(
        [K[0] * cam[:, 0] / cam[:, 2] + K[2], K[1] * cam[:, 1] / cam[:, 2] + K[3]]
    )


def piece_vertices(turn) -> np.ndarray:
    """Corners of all 26 pieces in the body frame, with the turning layer rotated."""
    offs = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * PIECE / 2
    out = []
    for x in (-1, 0, 1):
        for y in (-1, 0, 1):
            for z in (-1, 0, 1):
                if (x, y, z) == (0, 0, 0):
                    continue
                pts = np.array([x, y, z]) + offs
                if turn and int(np.dot((x, y, z), turn["axis"])) == turn["layer"]:
                    pts = pts @ _axis_rotation(turn["axis"], turn["angle"])[:3, :3].T
                out.append(pts)
    return np.vstack(out)


def _jitter_colours(rng) -> dict:
    out = {}
    gain = rng.uniform(0.85, 1.1)
    for f, rgb in BASE_RGB.items():
        hsv = cv2.cvtColor(np.float32([[rgb]]), cv2.COLOR_RGB2HSV)[0, 0]
        hsv[0] = (hsv[0] + rng.normal(0, 5)) % 360
        hsv[1] = np.clip(hsv[1] * rng.uniform(0.6, 1.05), 0, 1)  # down to pastel plastics
        hsv[2] = np.clip(hsv[2] * gain * rng.uniform(0.9, 1.05), 0, 1)
        out[f] = cv2.cvtColor(np.float32([[hsv]]), cv2.COLOR_HSV2RGB)[0, 0].tolist()
    return out


def _piece_shape(rng) -> dict:
    """Either evenly rounded pieces with visible seams, or tight seams with cut corners."""
    if rng.random() < 0.6:  # modern speedcube: almost seamless faces, dark dots at corners
        return {
            "bevel": float(rng.uniform(0.012, 0.05)),
            "corner": float(rng.uniform(0.12, 0.3)),
            "piece_scale": float(rng.uniform(1.012, 1.03)),
        }
    return {"bevel": float(rng.uniform(0.08, 0.26)), "corner": 0.001, "piece_scale": 1.0}


def _fingers(rng, R) -> list:
    """Capsules lying on the cube and leaving towards the bottom / sides of the image."""
    if rng.random() < 0.2:
        return []
    hand = R.T @ np.array([rng.uniform(-0.8, 0.8), 1.0, rng.uniform(-0.3, 0.3)])
    out = []
    for _ in range(int(rng.integers(1, Scene.MAX_FINGERS + 1))):
        n = np.zeros(3)
        n[rng.integers(3)] = rng.choice([-1.0, 1.0])
        tangent = [np.roll(np.abs(n), 1), np.roll(np.abs(n), 2)]
        r = rng.uniform(0.34, 0.5)
        tip = (
            HALF * n + rng.uniform(-HALF, HALF) * tangent[0] + rng.uniform(-HALF, HALF) * tangent[1]
        )
        a = tip + n * r
        d = hand / np.linalg.norm(hand) + rng.normal(0, 0.45, 3)
        d -= min(0.0, d @ n - 0.08) * n  # never dive into the face it rests on
        d /= np.linalg.norm(d)
        out.append((a.tolist(), (a + d * rng.uniform(3.0, 6.0)).tolist(), float(r)))
    return out


def _lights(rng) -> list:
    """1-3 suns from the camera's side: (direction, strength, colour, angular size)."""
    lights = []
    for _ in range(int(rng.integers(1, 4))):
        d = rng.normal(size=3)
        d[2] = abs(d[2]) + 0.3  # light comes from the camera's side of the scene
        d = TO_BLENDER @ (-d / np.linalg.norm(d))
        warm = rng.uniform(-0.12, 0.3)  # up to warm indoor light
        colour = (1.0 + warm, 1.0, 1.0 - warm)
        lights.append(
            (d.tolist(), float(rng.uniform(0.6, 3.0)), colour, float(rng.uniform(0.02, 0.6)))
        )
    return lights


def _palm(rng, R) -> dict | None:
    """Half the time a palm-like ellipsoid below / behind the cube."""
    if rng.random() >= 0.5:
        return None
    centre = R.T @ np.array([rng.uniform(-1.5, 1.5), rng.uniform(1.0, 3.0), rng.uniform(2.0, 3.5)])
    return {
        "centre": centre.tolist(),
        "R": random_rotation(rng).tolist(),
        "scale": [rng.uniform(2.0, 3.5), rng.uniform(2.5, 4.5), rng.uniform(1.0, 1.8)],
    }


def _skin(rng) -> tuple:
    tone = rng.uniform(0.25, 1.0)
    return (0.85 * tone + 0.1, 0.58 * tone + 0.05, 0.45 * tone + 0.03)


def random_sample(rng, width: int, height: int) -> dict:
    hfov = math.radians(rng.uniform(55, 82))
    fx = (width / 2) / math.tan(hfov / 2)
    K = (fx, fx, width / 2, height / 2)
    has_cube = rng.random() > 0.06

    for _ in range(100):
        R = random_rotation(rng) if rng.random() < 0.5 else near_face_on(rng)
        size = math.exp(rng.uniform(math.log(0.06), math.log(0.65)))  # cube height / frame height
        depth = fx * 4.2 / (size * height)
        u, v = rng.uniform(-0.05, 1.05) * width, rng.uniform(-0.05, 1.05) * height
        t = np.array([(u - K[2]) * depth / fx, (v - K[3]) * depth / fx, depth])

        # A solve ends near solved, so those states must be as common as scrambles.
        state = SOLVED
        n_moves = int(rng.choice([0, int(rng.integers(1, 7)), 25], p=[0.2, 0.3, 0.5]))
        if n_moves:
            for m in rng.choice(MOVES, n_moves):
                state = apply_move(state, str(m))
        turn = None
        roll = rng.random()
        if roll < 0.5:
            axis = [0, 0, 0]
            axis[int(rng.integers(3))] = 1
            layer = 0 if roll < 0.08 else int(rng.choice([-1, 1]))
            turn = {
                "axis": axis,
                "layer": layer,
                "angle": float(rng.uniform(-math.pi / 4, math.pi / 4)),
            }

        pts = project(piece_vertices(turn), R, t, K)
        full = np.array([*pts.min(0), *pts.max(0)])
        box = np.array(
            [max(0, full[0]), max(0, full[1]), min(width, full[2]), min(height, full[3])]
        )
        inside = max(0, box[2] - box[0]) * max(0, box[3] - box[1])
        if inside >= 0.6 * (full[2] - full[0]) * (full[3] - full[1]):
            break

    lights = _lights(rng)
    palm = _palm(rng, R)
    skin = _skin(rng)
    tint = rng.uniform(0.9, 1.1, 3)
    return {
        "hfov": hfov, "K": K, "R": R, "t": t, "state": state, "turn": turn,
        "has_cube": bool(has_cube), "bbox": box.tolist(),
        "corners": project(CORNERS, R, t, K).tolist(),
        **_piece_shape(rng),
        "colours": _jitter_colours(rng), "roughness": float(rng.uniform(0.15, 0.6)),
        "fingers": _fingers(rng, R) if has_cube or rng.random() < 0.5 else [],
        "palm": palm, "skin": skin, "lights": lights,
        "ambient": float(rng.uniform(0.15, 0.7)), "ambient_colour": tint.tolist(),
    }  # fmt: skip


def _logo(rng) -> dict:
    colour = [(0.02, 0.12, 0.45), (0.02, 0.02, 0.02), (0.5, 0.03, 0.03), (0.03, 0.25, 0.3)][
        int(rng.choice(4, p=[0.55, 0.25, 0.1, 0.1]))
    ]
    return {
        "size": float(rng.uniform(0.4, 0.75)),
        "colour": [float(c * rng.uniform(0.6, 1.5)) for c in colour],
        "seed": int(rng.integers(1 << 30)),
    }


def logo_pixels(logo: dict) -> np.ndarray:
    """RGBA image (0..1) of an invented mark: strokes, a ring or polygon, or letters."""
    rng = np.random.default_rng(logo["seed"])
    ink = np.zeros((LOGO, LOGO), np.uint8)
    c, r, w = LOGO // 2, int(LOGO * 0.44), int(rng.integers(5, 13))

    def ngon(n, radius):
        a = np.arange(n) * 2 * math.pi / n + rng.uniform(0, math.pi)
        return (c + radius * np.column_stack([np.cos(a), np.sin(a)])).astype(np.int32)

    if rng.random() < 0.25:
        text = "".join(rng.choice(list("GANMOYUQXSDY356"), int(rng.integers(2, 5))))
        scale = 3.4 / len(text) * LOGO / 100
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_DUPLEX, scale, w)
        at = (c - tw // 2, c + th // 2)
        cv2.putText(ink, text, at, cv2.FONT_HERSHEY_DUPLEX, scale, 255, w, cv2.LINE_AA)
    else:
        if rng.random() < 0.7:
            cv2.polylines(ink, [ngon(int(rng.choice([3, 4, 6, 24])), r)], True, 255, w, cv2.LINE_AA)
        for _ in range(int(rng.integers(2, 7))):
            line = (c + rng.uniform(-0.75, 0.75, (int(rng.integers(2, 5)), 2)) * r).astype(np.int32)
            cv2.polylines(ink, [line], bool(rng.random() < 0.3), 255, w, cv2.LINE_AA)
    alpha = ink.astype(np.float32) / 255
    return np.dstack([np.full_like(alpha, v) for v in logo["colour"]] + [alpha])


def top_sample(rng, width: int, height: int) -> dict:
    """``random_sample`` made over into a cube seen from above late in a solve: see ``--tops``."""
    s = random_sample(rng, width, height)
    face = str(rng.choice(list("UDFBRL"), p=[0.44, 0.28, 0.07, 0.07, 0.07, 0.07]))
    axis = np.abs(face_normal(face)).astype(int).tolist()
    top = int(face_normal(face) @ axis)

    state, roll = SOLVED, rng.random()
    if roll < 0.35:  # solved but for the top layer's turn
        state = apply_move(state, face + str(rng.choice(["", "'", "2"])))
    elif roll < 0.6:  # some of the top face wrong
        for m in rng.choice(MOVES, int(rng.integers(1, 5))):
            state = apply_move(state, str(m))
    elif roll < 0.7:
        for m in rng.choice(MOVES, 25):
            state = apply_move(state, str(m))

    turn = sweep = None
    roll = rng.random()
    if roll < 0.55:
        layer = top
        if roll > 0.3:
            axis = np.roll([1, 0, 0], int(rng.integers(3))).tolist()
            layer = int(rng.choice([-1, 0, 1], p=[0.42, 0.16, 0.42]))
        angle = float(rng.uniform(-math.pi / 4, math.pi / 4))
        turn = {"axis": axis, "layer": layer, "angle": angle}
        if rng.random() < 0.45:
            half = math.radians(rng.uniform(8, 45))
            sweep = np.linspace(angle - half, angle + half, 7).tolist()

    K = s["K"]
    for _ in range(100):
        R = face_towards(rng, face, math.radians(rng.uniform(0, 42)))
        size = math.exp(rng.uniform(math.log(0.10), math.log(0.42)))
        depth = K[0] * 4.2 / (size * height)
        u, v = rng.uniform(0.03, 0.97) * width, rng.uniform(0.03, 0.97) * height
        t = np.array([(u - K[2]) * depth / K[0], (v - K[3]) * depth / K[0], depth])
        turns = [{**turn, "angle": a} for a in sweep] if sweep else [turn]
        pts = np.vstack([project(piece_vertices(x), R, t, K) for x in turns])
        full = np.array([*pts.min(0), *pts.max(0)])
        box = np.clip(full, 0, [width, height, width, height])
        if np.prod(box[2:] - box[:2]) >= 0.7 * np.prod(full[2:] - full[:2]):
            break

    colours = s["colours"]
    if rng.random() < 0.6:  # white plastic in warm light, between white and cream
        grey, warm = rng.uniform(0.55, 0.95), rng.uniform(0, 0.28)
        colours = {**colours, "U": [grey, grey * (1 - 0.35 * warm), grey * (1 - warm)]}
    # Mostly pieces that touch: no seams to see, only the dark gaps round the centre.
    tight = rng.random() < 0.65
    scale = rng.uniform(1.026, 1.034) if tight else rng.uniform(1.0, 1.026)
    bevel = rng.uniform(0.006, 0.02) if tight else rng.uniform(0.012, 0.06)
    fingers = [f for f in _fingers(rng, R) if (R @ np.array(f[0]))[2] > -1.3 or rng.random() < 0.3]
    return {
        **s, "has_cube": True, "R": R, "t": t, "state": state, "turn": turn, "sweep": sweep,
        "bbox": box.tolist(), "corners": project(CORNERS, R, t, K).tolist(),
        "bevel": float(bevel), "corner": float(rng.uniform(0.12, 0.28)),
        "round_centre": float(rng.uniform(1.0, 1.6)), "piece_scale": float(scale),
        "colours": colours, "fingers": fingers, "palm": _palm(rng, R),
        "logo": _logo(rng) if rng.random() < 0.75 else None,
    }  # fmt: skip


# ------------------------------------------------------- background + camera look
def procedural_background(rng, width: int, height: int) -> np.ndarray:
    """Gradient plus random coloured shapes, including cube-like and skin-like colours."""
    c0, c1 = rng.uniform(20, 235, 3), rng.uniform(20, 235, 3)
    ramp = np.linspace(0, 1, width)[None, :, None] * rng.uniform(0.2, 1.0)
    img = (c0 * (1 - ramp) + c1 * ramp) * np.ones((height, 1, 1))
    img = np.ascontiguousarray(np.clip(img, 0, 255).astype(np.uint8))
    palette = [(40, 30, 200), (20, 120, 250), (30, 220, 240), (60, 170, 30), (180, 70, 20),
               (240, 240, 240), (120, 160, 220), (30, 30, 30)]  # fmt: skip
    for _ in range(int(rng.integers(3, 25))):
        colour = (
            palette[rng.integers(len(palette))] if rng.random() < 0.6 else rng.uniform(0, 255, 3)
        )
        colour = tuple(float(c) for c in colour)
        x, y = int(rng.uniform(0, width)), int(rng.uniform(0, height))
        s = int(rng.uniform(10, 0.3 * height))
        if rng.random() < 0.5:
            box = cv2.boxPoints(((x, y), (s, s * rng.uniform(0.3, 3)), rng.uniform(0, 180)))
            cv2.fillConvexPoly(img, box.astype(np.int32), colour)
        else:
            cv2.ellipse(img, (x, y), (s, int(s * rng.uniform(0.3, 1))), rng.uniform(0, 180),
                        0, 360, colour, -1)  # fmt: skip
    return cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 6))


def pick_background(rng, files: list[Path], width: int, height: int) -> np.ndarray:
    """Frames of the real setup (any folder named ``real``) are used most often."""
    real = [f for f in files if "real" in f.parts]
    if real and rng.random() < 0.6:
        files = real
    if files and rng.random() < 0.85:
        img = cv2.imread(str(files[rng.integers(len(files))]))
        if img is not None:
            scale = max(width / img.shape[1], height / img.shape[0]) * rng.uniform(1.0, 1.6)
            img = cv2.resize(img, None, fx=scale, fy=scale)
            y = int(rng.integers(0, img.shape[0] - height + 1))
            x = int(rng.integers(0, img.shape[1] - width + 1))
            img = img[y : y + height, x : x + width]
            return img[:, ::-1].copy() if rng.random() < 0.5 else img
    return procedural_background(rng, width, height)


def composite(rng, rgba: np.ndarray, background: np.ndarray) -> np.ndarray:
    """Cube layer over background, with motion blur, defocus, noise and JPEG-like look."""
    layer = rgba.astype(np.float32) / 255
    alpha = layer[..., 3:4]
    premult = np.dstack([layer[..., :3] * alpha, alpha])
    if rng.random() < 0.3:  # motion blur of the moving cube / hands only
        n = int(rng.integers(5, 28))
        kernel = np.zeros((n, n), np.float32)
        kernel[n // 2] = 1 / n
        rot = cv2.getRotationMatrix2D((n / 2 - 0.5, n / 2 - 0.5), rng.uniform(0, 180), 1)
        kernel = cv2.warpAffine(kernel, rot, (n, n))
        premult = cv2.filter2D(premult, -1, kernel / max(kernel.sum(), 1e-6))
    img = premult[..., :3] + background.astype(np.float32) / 255 * (1 - premult[..., 3:4])

    if rng.random() < 0.35:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.5, 2.2))
    img = img * rng.uniform(0.9, 1.1, 3) * rng.uniform(0.55, 1.2)  # white balance, exposure
    img = np.clip(img, 0, 1) ** rng.uniform(0.8, 1.25)
    img = img + rng.normal(0, rng.uniform(0.0, 0.03), img.shape)
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(rng.integers(55, 96))])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


# ---------------------------------------------------------------------- main
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--start", type=int, default=0, help="first sample index (to resume)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--backgrounds", type=Path, default=Path("data/backgrounds"))
    parser.add_argument("--tops", action="store_true", help="plain, mostly white tops with a logo")
    args = parser.parse_args()
    draw = top_sample if args.tops else random_sample

    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.backgrounds.rglob("*") if p.suffix.lower() in {".jpg", ".png"})
    print(f"{len(files)} background images", flush=True)
    scene = Scene(args.width, args.height)
    tmp = str(Path(tempfile.mkdtemp()) / "layer.png")
    # EEVEE compiles shaders lazily and can draw materials black on the first frames.
    warm = random_sample(np.random.default_rng(0), args.width, args.height)
    for _ in range(2):
        scene.render(warm, tmp)

    for i in range(args.start, args.start + args.n):
        rng = np.random.default_rng([args.seed, i])  # each sample reproducible on its own
        sample = draw(rng, args.width, args.height)
        rgba = scene.render(sample, tmp)
        image = composite(rng, rgba, pick_background(rng, files, args.width, args.height))
        name = f"{i:06d}"
        cv2.imwrite(str(args.out / f"{name}.jpg"), image, [cv2.IMWRITE_JPEG_QUALITY, 95])
        label = {
            "image": f"{name}.jpg", "size": [args.width, args.height], "K": list(sample["K"]),
            "has_cube": sample["has_cube"], "R": sample["R"].tolist(), "t": sample["t"].tolist(),
            "state": sample["state"], "turn": sample["turn"], "corners": sample["corners"],
            "bbox": sample["bbox"], "fingers": len(sample["fingers"]),
        }  # fmt: skip
        (args.out / f"{name}.json").write_text(json.dumps(label))
        if (i + 1) % 50 == 0:
            print(f"rendered {i + 1 - args.start}/{args.n}", flush=True)


if __name__ == "__main__":
    main()
