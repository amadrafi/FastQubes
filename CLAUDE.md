# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Real-time Rubik's cube perception from a webcam for speedcubing analytics: detect the cube, reconstruct its
legal state, track turns in standard notation, then CFOP analytics and replay. Target machine is a MacBook Pro
M2 Pro (16 GB); models run on-device with Core ML. Phases and their exit criteria are in `docs/ROADMAP.md`.
Phase 0 is done. Phase 1 has the box detector (no pose net yet). Phase 2's free-form scan runs live in
`scripts/cube_app.py`. Phase 3's turn pipeline is built end to end, but the turn model only works on
synthetic frames so far. Phase 4 has TPS and move counts. Measured results are written up as
self-contained HTML in `docs/findings/` (same styles across pages).

## Environments

Three separate Python environments, because the stacks pin incompatible versions:

| Env | Python | Used for |
|-----|--------|----------|
| `.venv` | 3.12 | everything in `src/`, `scripts/`, tests, training (torch MPS, ultralytics), Core ML inference |
| `.venv-synth` | 3.13 | `tools/synth/render.py` only (Blender's `bpy` module pins the Python version) |
| export env | 3.12 | `scripts/export_coreml.py`. coremltools 9.0 fails with numpy 2.5; it needs `numpy<2.3`. The script docstring describes a `.venv-export`; that env is not currently present, and `.venv` holds numpy 2.2.6 + coremltools 9.0 |

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,solver,ml]"
```

## Commands

```bash
pytest                                        # all tests (pythonpath=src is set in pyproject)
pytest tests/test_inference.py::test_noisy_readings   # one test
ruff check . && ruff format .                 # lint + format, line length 100
```

Tests need no camera, model or data: they render synthetic faces/frames (`tests/helpers.py`).

Learned-detector loop (each step's flags are in the script docstrings):

```bash
.venv-synth/bin/python tools/synth/render.py --out data/synth/v3 --n 4200          # Blender renders + JSON labels
python tools/synth/to_yolo.py data/synth/v1 data/synth/v2 --negatives data/backgrounds/real --out data/annotated/cube_det_v2
python scripts/train_detector.py data/annotated/cube_det_v3/data.yaml --name cube_det_v3 --weights models/cube_det_v2.pt
python scripts/train_detector.py <same data> --name cube_det_v3 --resume       # after Ctrl+C; may change --batch/--workers
python scripts/export_coreml.py models/cube_det_v3.pt                          # -> models/cube_det_v3.mlpackage
python scripts/evaluate.py data/raw/20261121 --detector learned --model models/cube_det_v3.mlpackage
python scripts/benchmark_training.py <data.yaml> --weights <pt> --batch 16 32 --workers 0 2 4   # training speed
```

Turn-model loop (flags in the script docstrings):

```bash
python scripts/build_turn_dataset.py data/synth/v1 data/synth/v2 data/synth/v3 --out data/annotated/turn_v1 --holdout v2:0.85 v3:0.85
python scripts/train_turn_model.py data/annotated/turn_v1 --name turn_v1 --init models/cube_det_v3.pt --epochs 40
python scripts/export_turn_model.py models/turn_v1.pt                          # -> models/turn_v1.mlpackage
python scripts/probe_turns.py data/raw/20261121/slow_turns_00.mp4 --detector models/cube_det_v3.mlpackage --model models/turn_v1.mlpackage --out runs/turn_v1/probe
.venv-synth/bin/python tools/synth/render_turns.py --out data/synth/turns_v1 --n 150   # animated solves with labels (~3 h)
```

Live tools: `scripts/camera_probe.py` (lists cameras and the frame rate each really delivers),
`record_session.py` (tagged clips), `record_drills.py` (prompted algorithms: real clips whose moves are known),
`detect_cube.py` (overlay, `--model` for the learned detector), `scan_cube.py` (classical six-face scan),
and the main app:

```bash
python scripts/cube_app.py --camera 0 --turn-model models/turn_v1.mlpackage        # scan, then SPACE: track turns
python scripts/cube_app.py --video data/raw/20261121/near_02.mp4 --save out.mp4 --no-window --no-sound
python scripts/cube_app.py --video clip.mp4 --track --turn-model models/turn_v1.mlpackage --solves runs/solves
```

## Architecture

Two detection paths share one output type, `CubeDetection` (`mlcube/detection/cube.py`), so scripts and
`evaluate.py` take either:

- **Classical baseline** (no ML, `docs/CLASSICAL.md`): `detection/cube.py` (HSV colour clusters + `CubeTracker`)
  → `detection/face.py` (LAB-edge quads verified by a 3x3 grid score) → `state/scanner.py` (guided URFDLB scan)
  → `state/inference.py` (`infer_state`: colour likelihoods, Hungarian piece assignment, parity/twist/flip repair
  → most likely *legal* state). It fails at normal solving distance; the state model and inference are kept and
  reused by later phases.
- **Learned path**: synthetic data from Blender (`tools/synth/render.py`, labels include box, 8 projected corners,
  pose, intrinsics, state, mid-turn layer) → YOLO dataset of symlinks (`to_yolo.py`) → YOLO11n fine-tune
  (`train_detector.py`) → Core ML package with NMS built in (`export_coreml.py`, input 640x384) →
  `detection/learned.py` (`LearnedCubeDetector`, letterboxes the frame). Its `DEFAULT_MODEL` points at a file that
  no longer exists; always pass `--model`.

- **Live app** (`ui/app.py` `CubeApp`, driven by `scripts/cube_app.py`; no camera or window code, so tests drive
  it): SCAN → DONE → SOLVE. SCAN: learned box → `detection/face_reader.py` (fits the 3x3 grid from the dark
  junctions inside a face; one face per frame) → `state/accumulator.py` (`ScanAccumulator`: names faces by
  centre colour, aligns repeated readings, solves all 4^6 face rotations from piece constraints, `infer_state`
  on the best few, latches `done` when the margin and evidence are enough). `ui/overlay.py` draws the cube net,
  the completion banner/flash/sound and the moves + TPS panel. SOLVE: `TurnTracking` runs the turn model and
  the decoder per frame; leaving SOLVE gives a `SolveRecord`.
- **Turn pipeline**: `moves/turn_model.py` (`TurnModel`: 160 px crop → `TurnEstimate`, YOLO11n backbone from
  the detector) → `moves/decoder.py` (`TurnDecoder`: HMM over idle/9 layers, angle unwrapped over time →
  `CameraTurn`) → `moves/view.py` (`SolverView` names them `R`, `M2`, ... for where the camera is) →
  `analytics/solve.py` (`SolveRecord`, HTM/QTM/STM/ETM counts, TPS, pauses, `LiveTPS`).
  `moves/simulate.py` makes realistic estimate streams for testing the decoder; `moves/metrics.py` aligns
  decoded and true moves. Ground truth: `tools/synth/render_turns.py` (animated solves; read with
  `data/turn_sequences.py`) and `scripts/record_drills.py`.

Planned (ROADMAP): `CubeObservation` per frame (everything before is perception). `SolveRecord` exists; analytics
and replay depend only on it, so they are testable without vision.

### Conventions that span files

- **Camera-aligned turn axes** (`moves/turns.py`, the contract between turn model, decoder and synthetic labels):
  axis 0/1/2 is the canonical pose's body axis nearest camera x (right) / y (down) / z (away), layer -1/0/+1
  along it, angles right-handed about +axis and wrapped to [-45°, 45°). Convert body-frame labels with
  `to_camera_aligned`. Notation only appears in `SolverView`; the default `facing` view is a webcam on the
  monitor looking at the solver (solver R = image left).
- **Facelets**: Kociemba layout, 54 chars, faces in `URFDLB` order (`mlcube/state/cube.py`); output of
  `infer_state` feeds `kociemba.solve()` directly. Moves are derived from 3D geometry, not hand tables, so all
  notation in `moves/notation.py` (wide, slices, rotations) works.
- **Frames**: cube body frame x=right, y=up, z=front in piece units (corners at ±1.5); camera frame is OpenCV's;
  a pose maps body→camera (`p_cam = R @ p_body + t`). `tools/synth/render.py` runs in `.venv-synth`, where
  `mlcube` is not installed: it puts `src/` on `sys.path` to import `mlcube.state.cube` (so keep that module
  free of heavy dependencies), but redefines the corner/projection geometry itself, which must stay in sync
  with `mlcube/geometry.py`.
  Corner keypoints use `geometry.canonical_rotation` to pick one of the cube's 24 look-alike poses; colours resolve
  the true orientation later.
- **Clips**: `<tag>_<n>.mp4` plus a `.json` sidecar with every frame's capture timestamp. `capture.video.VideoFile`
  has the same `frames()` interface as `capture.webcam.Webcam`, so any pipeline runs on recorded footage.
  `evaluate.py` writes `eval_<detector>.json` next to the clips. Its "found" rate counts any box; there are no
  hand labels yet, so it does not check box position.
- `data/`, `models/`, `runs/` are git-ignored. Record which dataset and settings produced each model:
  `train_detector.py` writes `models/<name>.json` and `runs/<name>/run_record.json`.

### Training on Apple Silicon (Ultralytics quirks handled in `scripts/train_detector.py`)

- Ultralytics forces `workers=0` on MPS. `trainer_with_workers()` restores it; default 2 loader workers, batch 16
  (as fast as 32 in half the GPU memory; batch 48 swaps on 16 GB). See `docs/findings/training-speed.html`.
- Anything building that trainer must run under `if __name__ == "__main__":`: macOS spawns DataLoader workers by
  re-importing the main script.
- On resume, Ultralytics overwrites the base weights with `last.pt` in `args.yaml` and later checkpoints; the
  script's own `run_record.json` is the source of truth.
- Mixed precision is off on MPS (Ultralytics `check_amp`). `close_mosaic=10` means runs of ≤10 epochs never use
  mosaic augmentation.
- Rendering, training, recording and benchmarks compete for the same GPU and 16 GB; run them one at a time.

### Inference

`LearnedCubeDetector` loads the package with Core ML's default compute units; Core ML's compute plan puts
248/250 detector ops on the Neural Engine (FP16), not the Metal GPU. Measured 4.1 ms per 1080p frame.

## Hardware notes

- Camera: use the **"Insta360 Virtual Camera"** entry (true 1080p60). The physical device entry opens but returns no
  frames to OpenCV while Insta360 Link Controller holds it. Indices change when devices are plugged in; check with
  `camera_probe.py`. Lock exposure, white balance and focus (`docs/PHASE0.md`).
- The first camera read after opening fails; capture code retries for up to 3 s.
