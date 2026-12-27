# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## What this is

Real-time Rubik's cube perception from a webcam for speedcubing analytics: detect the cube, reconstruct its
legal state, track turns in standard notation, then CFOP analytics and replay. Target machine is a MacBook Pro
M2 Pro (16 GB); models run on-device with Core ML. Phases and their exit criteria are in `docs/ROADMAP.md`.
Phase 0 is done. Phase 1 has the box detector (no pose net yet). Phase 2's free-form scan runs live in
`scripts/cube_app.py`. Phase 3 reads all moves (wide moves, slices and rotations too): 79% right on fast
real test drills as read (`turn_v6` + `seq_v4`), 91% after healing with the colours seen
(`docs/findings/facing-healing-replay.html`). Real solves: since 0.3.4 all 55 of 26-27 December heal to
solved (0.3.3: 35), none verified and most unsure (`docs/findings/every-sticker.html`). The app
reads with `cube_det_v4` + `turn_v6` + `seq_v5`: live 77% on those clips at 60 fps, 62% on real 30 fps ones
(`docs/design/camera-30fps.md`). Phase 4 has TPS, move
counts and CFOP stages, Phase 5 a replay of past solves. The product is FastQubes, a Mac app
(`native/app`, a Tauri window around the timer's engine `scripts/cube_timer.py`; contract
`docs/design/timer-app.md`); the OpenCV app stays for clip tests. Measured
results are written up as
self-contained HTML in `docs/findings/` (same styles across pages).

## Keep the docs up to date

Documentation is part of the work, not a step after it. Do it without being asked, in the same pull request as the
change and before a release:

- **Something was measured** (a model, a fix, a comparison, speed, resources; also when it did not help): a page in
  `docs/findings/`, or an update of the page it belongs to. Say what was measured on what, how many, against which
  version, what was not tested, and how to repeat it. Copy the styles of the newest page.
- **How something works changed**: its design doc in `docs/design/` (new, or the one that describes it), and the
  architecture, commands and conventions here.
- **Something written is no longer true** ("not known yet", "not built", old numbers, a status): correct it where it
  stands, with the date or a link to the new answer. Search the docs for the thing you changed. This file's first
  section and the status lines of `docs/ROADMAP.md` age fastest.
- **A cause turns out otherwise than first written**: correct it, in the docs and to the owner.
- Numbers only from runs that were made; what is a guess says so. The repository is public: pictures show the cube,
  not faces, rooms or screens, and nothing private.
- In the final message, say which docs were updated, or that none needed it.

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
native/heal/build.sh                          # the Rust part of healing (optional: 5x faster)
(cd web && npm ci && npm run build)           # the timer's page, served from web/dist
```

## Commands

```bash
pytest                                        # all tests (pythonpath=src is set in pyproject)
pytest tests/test_inference.py::test_noisy_readings   # one test
ruff check . && ruff format .                 # lint + format, line length 100
```

```bash
cd web && npm test && npm run dev             # the page: tests; dev server (?mock: fake data)
cd web && npm run window                      # that page in a WebKit window with Apple's glass, as the app shows it
cd native/heal && cargo test --no-default-features && cargo clippy --release
packaging/macos/build_app.sh                  # the whole Mac app -> dist/FastQubes.app (~10 min)
```

Tests need no camera, model or data: they render synthetic faces/frames (`tests/helpers.py`).

Learned-detector loop (each step's flags are in the script docstrings):

```bash
.venv-synth/bin/python tools/synth/render.py --out data/synth/v3 --n 4200          # Blender renders + JSON labels
python tools/synth/to_yolo.py data/synth/v1 data/synth/v2 --negatives data/backgrounds/real --out data/annotated/cube_det_v2
python scripts/train_detector.py data/annotated/cube_det_v3/data.yaml --name cube_det_v3 --weights models/cube_det_v2.pt
python scripts/train_detector.py <same data> --name cube_det_v3 --resume       # after Ctrl+C; may change --batch/--workers
python scripts/export_coreml.py models/cube_det_v3.pt                          # -> models/cube_det_v3.mlpackage
python scripts/evaluate.py data/raw/20261121 --detector learned --model models/cube_det_v4.mlpackage
python scripts/benchmark_training.py <data.yaml> --weights <pt> --batch 16 32 --workers 0 2 4   # training speed
```

Turn-model loop (flags in the script docstrings):

```bash
python scripts/build_turn_dataset.py data/synth/v1 data/synth/v2 data/synth/v3 --sequences data/synth/turns_v1 --sequence-holdout 46 --still near_01 hands_00 hands_02 --still-holdout near_02 hands_01 --labelled slow_turns_03 --clips data/raw/20261121 --out data/annotated/turn_v4
python scripts/train_turn_model.py data/annotated/turn_v4 --name turn_v4 --arch yolo11n_p4 --weights models/turn_v3.pt --epochs 8 --lr 7e-4 --backbone-lr 1.5e-4 --warmup 0.5
python scripts/export_turn_model.py models/turn_v4.pt                          # -> models/turn_v4.mlpackage
python scripts/evaluate_turns.py --model models/turn_v4.mlpackage --sequences data/synth/turns_v1 --first 46 --labelled data/raw/20261121/slow_turns_00.mp4 --still data/raw/20261121/near_02.mp4   # moves right, end to end
python scripts/align_tokens.py data/annotated/seq_v1 --model models/seq_v1.pt   # when each drill move happened, for build_turn_dataset.py --aligned
python scripts/train_turn_model.py data/annotated/turn_v6 --name turn_v6 --arch yolo11n_p4 --weights models/turn_v5.pt --tokens --epochs 10 --lr 1e-3 --backbone-lr 2e-4 --warmup 0.5
python scripts/cache_turn_features.py --model models/turn_v6.pt --out data/annotated/seq_v3 --reverse 16 --fast 8 --labelled slow_turns_03 --still near_01 hands_00 hands_02 hands_03 far_00 far_01 --free fast_turns_00 slow_turns_01 slow_turns_02 near_02 hands_01
python scripts/train_sequence_model.py data/annotated/seq_v3 --name seq_v4 --epochs 14 --splice 0.5 --still-share 0.25 --vote 3   # MPS, minutes; --folds 4 to compare settings
python scripts/export_turn_model.py models/turn_v6.pt --inner                  # the app needs the inner features
python scripts/evaluate_drills.py --turn-model models/turn_v6.mlpackage --sequence-model models/seq_v5.pt   # test clips, live pipeline
python scripts/evaluate_facing.py                                              # how the cube is held, per drill
python scripts/heal_solve.py --simulate 40 --errors 0.1 0.2 0.3 --sightings    # healing on simulated CFOP solves
python scripts/heal_solve.py runs/solves [--write]                             # heal saved solves
.venv-synth/bin/python tools/synth/render_turns.py --out data/synth/turns_v1 --n 150   # animated solves with labels (~3 h)
```

Live tools: `scripts/camera_probe.py` (lists cameras and the frame rate each really delivers),
`record_session.py` (tagged clips), `record_drills.py` (prompted algorithms: real clips whose moves are known),
`detect_cube.py` (overlay, `--model` for the learned detector), `scan_cube.py` (classical six-face scan),
and the apps:

```bash
python scripts/cube_timer.py --camera "Link 2C"      # the timer in the browser (http://127.0.0.1:8765/)
python scripts/cube_timer.py --video clip.mp4 --no-browser --solves /tmp/solves   # a looping clip as camera
python scripts/cube_app.py --camera "Link 2C"        # OpenCV app: scan, SPACE: track turns, SPACE: end; h past solves
python scripts/cube_app.py --video data/raw/20261121/near_02.mp4 --save out.mp4 --no-window --no-sound
python scripts/cube_app.py --video clip.mp4 --track --solves /tmp/solves   # clip solves are saved only with --solves
python scripts/replay_solves.py [runs/solves] [--image out.png --at 5]     # past solves without the camera
```

Release for Homebrew (`brew install amadrafi/tap/fastqubes`; steps in `packaging/homebrew/README.md`):
`scripts/package_models.py` (models zip), `packaging/macos/build_app.sh` (the app with a Python of its own; packages
pinned in `packaging/macos/requirements.txt` from the `app` extra, no PyTorch), `packaging/homebrew/make_cask.py`
(cask: the app into `/Applications`, its quarantine mark taken off, as it is not notarized),
`.github/workflows/release.yml` (built on macOS 15). The landing page is `site/` (static, Cloudflare; `site/README.md`).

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
  on the best few, latches `done` when the margin and evidence are enough). Live, `ui/live.py` (`LiveRunner`) runs camera, analysis and window on separate threads: showing
  a 1080p window blocks ~18 ms, so a single loop halves 60 fps to 30. `ui/overlay.py` draws the cube net,
  the completion banner/flash/sound and the moves + TPS panel. SOLVE: `TurnTracking` runs the move reader and
  `moves/facing.py` (`FacingTracker`: colours on top, ~12 times a second) per frame. Ending SOLVE: the trace is read
  again (`reader.read_trace`), the `SolveRecord` (with the hold at the first move) and its `SolveTrace`
  (`analytics/trace.py`: per-frame probabilities, features, sightings; no images) are saved by
  `analytics/history.py`, and `ui/healer.py` heals it in a spawned process (`moves/heal.py`). One scan is good for
  one solve; n marks the last solve as not solved. REPLAY (h): `ui/replay.py` `HistoryScreen` (Pillow text,
  `ui/cube3d.py` cube), all keys go to it until b/q.
- **Mac app** (`native/app`, Tauri 2, stable Rust): `src/engine.rs` starts and stops the engine (`web/main.py --app`: any
  free port, ends when its stdin closes), `src/main.rs` the window, menu and `fastqubes:` links, `src/glass.rs` switches
  Apple's Liquid Glass on for the page (a private WebKit setting), `src/zoom.rs` the page's size (Cmd + - 0, kept); the page has no access to the app. `FASTQUBES_ENGINE="<shell command>"` runs a checkout's engine in it. Log: `~/Library/Logs/FastQubes/`.
