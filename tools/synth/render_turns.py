"""Animated synthetic solves: rendered clips with exact per-frame turn labels.

Runs in the Blender environment, like render.py:

    .venv-synth/bin/python tools/synth/render_turns.py --out data/synth/turns_v1 --n 150

Each sequence is a folder ``seq_<i>/`` with ``seq_<i>.mp4`` and the same ``.json`` sidecar as
recorded clips (so ``VideoFile`` and every pipeline read it like real footage),
``frames.jsonl`` (one label per frame) and ``sequence.json`` (ground truth); formats and the
reader are in ``mlcube.data.turn_sequences``. What moves when, the cube's drift and the hands
come from ``mlcube.data.synth_turns``; scene, materials, backgrounds and the webcam look are
render.py's, but fixed per clip (a real camera does not change white balance every frame).

Motion blur is Blender's own: every frame keys the scene at several instants across its
exposure, so a fast turn smears and a slow one stays sharp. A sequence is reproducible from
``--seed`` and its index alone, so ``--start`` resumes a run.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
import time
from pathlib import Path

import bpy
import cv2
import numpy as np
from mathutils import Matrix

sys.path.insert(0, str(Path(__file__).resolve().parent))
import render  # noqa: E402  (also puts src/ on sys.path)

from mlcube.data.synth_turns import SLOTS, SYNTH_VIEWS, Shot, make_script, make_shot  # noqa: E402
from mlcube.data.turn_sequences import SequenceWriter  # noqa: E402


class AnimatedScene(render.Scene):
    """render.Scene with motion blur: pieces, fingers and palm are keyed across each
    frame's exposure."""

    def __init__(self, width: int, height: int, fps: int, samples: int = 16, steps: int = 1):
        super().__init__(width, height, samples)
        self.fps, self.steps = fps, steps
        s = self.scene
        s.render.fps = fps
        s.render.use_motion_blur = True
        s.render.motion_blur_position = "CENTER"
        s.eevee.motion_blur_steps = steps
        s.eevee.motion_blur_max = max(32, width // 6)  # pixels; fast turns smear far
        bpy.context.preferences.edit.keyframe_new_interpolation_type = "LINEAR"
        self.moving = [obj for _, obj, _ in self.pieces]
        self.moving += [obj for parts in self.fingers for obj in parts] + [self.palm]
        for obj in self.moving:
            obj.rotation_mode = "QUATERNION"
        slot = {pos: k for k, pos in enumerate(map(tuple, SLOTS.tolist()))}
        self.slot_of = [slot[pos] for pos, _, _ in self.pieces]

    def begin(self, appearance: dict) -> None:
        """Start a clip: its look, all pieces shown, no keys left from the last clip."""
        self.setup(appearance)
        for _, obj, _ in self.pieces:
            obj.hide_render = False
        for obj in self.moving:
            if obj.animation_data is not None and obj.animation_data.action is not None:
                bpy.data.actions.remove(obj.animation_data.action)
            obj.animation_data_clear()

    def render_frame(self, shot: Shot, i: int, piece_scale: float, path: str) -> np.ndarray:
        """Key the shutter interval around frame ``i`` and render it. Keys of earlier frames
        stay (the intervals never overlap), which is cheaper than clearing them."""
        t = float(shot.times[i])
        frame = int(round(t * self.fps))
        ref = shot.script.done(t)
        self.colour_pieces(shot.script.states[ref])
        shutter = min(shot.exposure * self.fps, 0.9)  # in frames
        self.scene.render.motion_blur_shutter = shutter
        last: dict[str, object] = {}
        for offset in np.linspace(-shutter / 2, shutter / 2, 2 * self.steps + 1):
            tau = t + offset / self.fps
            R, tvec = shot.pose.at(tau)
            G = shot.script.piece_rotations(tau, ref)
            root_m = render.root_matrix(R, tvec)
            for (pos, obj, _), k in zip(self.pieces, self.slot_of, strict=True):
                local = np.eye(4)
                local[:3, :3] = G[k] * piece_scale
                local[:3, 3] = G[k] @ pos
                obj.matrix_world = root_m @ Matrix(local.tolist())
            self.place_hands(root_m, *shot.hands_at(tau))
            for obj in self.moving:
                if obj.hide_render:
                    continue
                q = obj.rotation_quaternion.copy()
                if obj.name in last:  # interpolate the short way round
                    q.make_compatible(last[obj.name])
                    obj.rotation_quaternion = q
                last[obj.name] = q
                for prop in ("location", "rotation_quaternion", "scale"):
                    obj.keyframe_insert(prop, frame=frame + float(offset))
        self.scene.frame_set(frame)
        return self.shoot(path)


def sample_appearance(rng, shot: Shot) -> dict:
    """render.py's per-sample look (lens, plastic, lights), drawn once per clip."""
    return {
        "hfov": 2 * math.atan(shot.size[0] / 2 / shot.K[0]),
        **render._piece_shape(rng),
        "colours": render._jitter_colours(rng),
        "roughness": float(rng.uniform(0.15, 0.6)),
        "lights": render._lights(rng),
        "skin": render._skin(rng),
        "ambient": float(rng.uniform(0.15, 0.7)),
        "ambient_colour": rng.uniform(0.9, 1.1, 3).tolist(),
    }


def sample_camera_look(rng) -> dict:
    """render.composite's webcam look, drawn once per clip."""
    return {
        "defocus": float(rng.uniform(0.5, 2.2)) if rng.random() < 0.35 else 0.0,
        "gain": (rng.uniform(0.9, 1.1, 3) * rng.uniform(0.55, 1.2)).tolist(),
        "gamma": float(rng.uniform(0.8, 1.25)),
        "noise": float(rng.uniform(0.0, 0.03)),
        "quality": int(rng.integers(55, 96)),
    }


def composite(rng, rgba: np.ndarray, background: np.ndarray, look: dict) -> np.ndarray:
    """Cube layer over the clip's background with its fixed look; fresh sensor noise."""
    layer = rgba.astype(np.float32) / 255
    alpha = layer[..., 3:4]
    img = layer[..., :3] * alpha + background.astype(np.float32) / 255 * (1 - alpha)
    if look["defocus"]:
        img = cv2.GaussianBlur(img, (0, 0), look["defocus"])
    img = np.clip(img * np.float32(look["gain"]), 0, 1) ** look["gamma"]
    img = img + rng.normal(0, look["noise"], img.shape).astype(np.float32)
    img = (np.clip(img, 0, 1) * 255).astype(np.uint8)
    ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, look["quality"]])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--n", type=int, default=10, help="number of sequences")
    parser.add_argument("--start", type=int, default=0, help="first sequence index (to resume)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seconds", type=float, default=6.0, help="approximate clip length")
    parser.add_argument("--fps", type=int, default=60, choices=[30, 40, 60])
    parser.add_argument("--width", type=int, default=1280)
    parser.add_argument("--height", type=int, default=720)
    parser.add_argument("--samples", type=int, default=16, help="EEVEE samples per frame")
    parser.add_argument("--blur-steps", type=int, default=1, help="EEVEE motion-blur steps")
    parser.add_argument("--drop-rate", type=float, default=0.0, help="share of frames dropped")
    parser.add_argument("--backgrounds", type=Path, default=Path("data/backgrounds"))
    parser.add_argument("--moves", help="fixed algorithm instead of random segments")
    parser.add_argument("--tps", type=float, help="fixed turns per second (default 2-12)")
    parser.add_argument("--view", choices=SYNTH_VIEWS, help="fixed camera placement")
    parser.add_argument("--pad", type=float, help="fixed idle seconds before and after")
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in args.backgrounds.rglob("*") if p.suffix.lower() in {".jpg", ".png"})
    print(f"{len(files)} background images", flush=True)
    scene = AnimatedScene(args.width, args.height, args.fps, args.samples, args.blur_steps)
    tmp = str(Path(tempfile.mkdtemp()) / "layer.png")
    # EEVEE compiles shaders lazily and can draw materials black on the first frames.
    warm = render.random_sample(np.random.default_rng(0), args.width, args.height)
    for _ in range(2):
        scene.render(warm, tmp)

    total_frames, started = 0, time.perf_counter()
    for i in range(args.start, args.start + args.n):
        rng = np.random.default_rng([args.seed, i])  # each sequence reproducible on its own
        script = make_script(rng, args.seconds, args.tps, args.moves, pad=args.pad)
        shot = make_shot(rng, script, args.width, args.height, args.fps, args.view, args.drop_rate)
        shot.fingers = render._fingers(rng, shot.pose.R0)
        shot.palm = render._palm(rng, shot.pose.R0)
        appearance = sample_appearance(rng, shot)
        background = render.pick_background(rng, files, args.width, args.height)
        look = sample_camera_look(rng)

        name = f"seq_{i:06d}"
        meta = {"width": args.width, "height": args.height, "requested_fps": args.fps,
                "view": shot.view}  # fmt: skip
        writer = SequenceWriter(args.out / name, name, args.fps, meta)
        scene.begin(appearance)
        t0 = time.perf_counter()
        for k in range(len(shot.times)):
            rgba = scene.render_frame(shot, k, appearance["piece_scale"], tmp)
            writer.add(composite(rng, rgba, background, look), shot.label(k))
        writer.close({**shot.summary(name), "seed": [args.seed, i]})

        n = len(shot.times)
        total_frames += n
        spf = (time.perf_counter() - t0) / n
        print(f"{name}: {len(script.moves)} moves, {script.tps:.1f} tps, {shot.view}, "
              f"{n} frames, {spf:.2f} s/frame", flush=True)  # fmt: skip
    elapsed = time.perf_counter() - started
    spf = elapsed / max(total_frames, 1)
    print(f"{total_frames} frames in {elapsed:.0f} s ({spf:.2f} s/frame)")


if __name__ == "__main__":
    main()
