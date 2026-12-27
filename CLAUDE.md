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
  free port, ends when its stdin closes), `src/main.rs` the window, menu and `fastqubes:` links, `src/zoom.rs` the page's
  size (Cmd + - 0, kept), `src/glass.rs` switches Apple's Liquid Glass on for the page (a private WebKit setting); the page
  has no access to the app. `FASTQUBES_ENGINE="<shell command>"` runs a checkout's engine in it. Log: `~/Library/Logs/FastQubes/`.
- **Timer app** (`docs/design/timer-app.md` is the contract: decisions, HTTP API, JSON, timer rules): `web/`
  (React + TypeScript + Vite: `src/store.ts` state outside React, `useStore(pick)` redraws only on a changed value;
  `actions.ts`, `keys.ts`, `clock.ts`, `solve-model.ts` + `player.ts` the replay, `cube3d.ts` canvas cube built from
  `GET /api/cube`; what changes every frame is drawn past React; components on Base UI (`components/ui.tsx`); `?mock` runs it on fake data) served by `src/mlcube/web/server.py`
  (standard library `ThreadingHTTPServer`: API, server-sent events, MJPEG, video with Range). `web/controller.py`
  `TimerApp` (one `update` per frame, camera-free for tests) runs the timer (`web/timer.py`, pure rules), the scramble
  (`analytics/scramble.py`, kociemba random-state), the start check (`web/check.py`, top face vs scramble) or scan,
  `TurnTracking` + `FacingTracker` during the solve, `web/recorder.py` (1080p H.264 per attempt), saving, healing,
  sessions and averages (`analytics/history.py` `Sessions`, `analytics/stats.py`), CFOP stages (`analytics/cfop.py`).
  The analytics page (key A) averages what `analytics/breakdown.py` says of single solves (stages, pauses, last-layer
  cases, shortest cross) in `web/src/analytics.ts`; it uses only solves whose moves reach solved.
  The 8 / 12 s inspection alerts are WAV clips `web/voice.py` makes once with the Mac's best voice (`say.swift`,
  AVSpeechSynthesizer; browsers' own speech uses old voices that crackle), played with Web Audio.
  The program itself is `web/main.py` (`scripts/cube_timer.py` in a checkout, the `fastqubes` command installed);
  `web/paths.py` says where page, models and solves are in each case. `capture/webcam.py` `CameraSwitch` changes and
  waits for cameras. Python opens the camera, never the page. The server refuses requests other sites make
  (`server.py` `_guard`). `video_gb` (0 in a checkout: keep all) deletes the oldest videos.
  `analytics/transfer.py` copies solves in from another folder.
  Its look is `docs/design/ui-refresh.md`: `light.ts` (the cube's top face, out of focus, behind everything), `look.ts` (light or
  dark, glass, motion: engine settings, as the page's port changes), `moments.ts` (new best, reconstruction ended). Rules:
  the time never moves and nothing animates it; after a stop all else waits two frames (`late.ts`); never `url()` in
  `backdrop-filter` (WebKit drops the whole filter); glass on an empty layer (`.glass::before`); striped = hands still,
  solid = turning; no `<style>` or `style="..."` text (CSP).
  People read "Reconstruct" for healing (page, Settings, landing page, notes); code, API and files say heal.
  `verified` and `unsure` are not shown either: both read "Reconstructed", with short stretches in doubt to check beside the
  video (`analytics/doubts.py`; the answers are saved as `healing["marks"]`, not used by healing yet).
  Healing runs when asked at the top of the solve page or on a solve in the rail (Reconstruct, Retry, Stop: `POST /api/solves/<id>/heal`) or for every
  new solve (setting `heal_mode`: null until the page's `welcome.tsx` has asked) through
  `ui/healer.py` `HealQueue` (first asked first, one worker process; removing a solve kills its worker). A solve
  is healed from the video's moves and from the live ones, both with the video's stickers, and the answer that
  explains more of the video is kept (`heal.explained`); if neither solves, from the live reading alone; a Retry (failed or unsure) also tries
  `healer.RETRIES`; of an unsure solve it keeps a verified result, else the surest.
  All attempts fill one progress bar, which never goes back (`heal_stage`, `_attempt`).
- **Turn pipeline** (`moves/reader.py` is what the app calls; `cube_app.py` uses the newest models by default):
  `moves/turn_model.py` (`TurnModel`: 160 px crops of the current frame and 33 / 67 ms earlier, YOLO11n backbone; call it
  in time order) → inner features → `moves/sequence.py` (small CTC network on numpy, weights from `.pt` or `.npz`; 7 frames of context each way; two quick flicks
  become a double; it knows 60 fps only, so `on_clock` mixes frames in for slower cameras, see
  `docs/design/camera-30fps.md`) → `moves/tokens.py` (54 moves: one, two or three layers about an axis) → `moves/view.py` (`SolverView`:
  notation for where the camera is) → `analytics/solve.py` (`SolveRecord`, HTM/QTM/STM/ETM, TPS, pauses, `LiveTPS`).
  `AngleReader` is the older path (`moves/decoder.py`: HMM + fitted angles), faces and slices only, fails at speed: a
  quarter turn can last 3 frames. `moves/forced.py` and `sequence.align_tokens` time known moves in a clip.
  Ground truth: `scripts/record_drills.py`, and `tools/synth/render_turns.py` (read with `data/turn_sequences.py`).
- **How the cube is held, and healing**: `moves/hold.py` (`Hold`: which scanned centre is up and towards the solver;
  `Hold.orient(scanned)` gives the cube as held, the frame moves apply in; `Sighting`). The scan names faces by
  colour, moves are named by where a layer is held: without the hold, moves cannot be applied to the scan.
  `moves/heal.py` (`heal`): the most likely moves from the scan to solved; beam search both ways scored by the
  trace's probabilities, sightings, CFOP stages, a move prior (`data/cfop.py`: integer cube, OLL/PLL tables,
  simulated solves). Sightings are what make it work: the end state alone is ~65 bits, a 60-move solve's mistakes
  cost more. The reader misses most of a real cross, so whole stages are offered from the cube itself
  (`cfop.cross_solutions`, `cfop.pair_solutions`). The cross is judged at the first pause whose colours a cross
  from the scramble shows (people also stop mid-cross); those colours leave a few cross states, offered whole however
  little was heard (solvers turn the cube mid-cross); the cross colour is the centre opposite the one on top. Tilts and
  looks (the cube turned to see a back slot and back) are ignored, mis-scrambles mended from inspection colours, D, B and
  y missed far more often than other turns (the camera hardly sees them), and long silent gaps may hold whole stages
  (`docs/design/healing-v2.md`, "v4", "v4.1"). Simulated solves miss like real ones with `fake_trace(hidden=HIDDEN)`.
  A video read again gives every sticker in view through the cube's fitted pose (`moves/stickers.py`,
  `docs/design/sticker-pose.md`), and which view the camera really had (`trace.view`).
  A video with a short hole is filled from the live trace (`healer.patched`). A heal is
  ~10-40 s and ~2 GB. Its inner loops are in Rust (`native/heal`, reached through `mlcube/fast.py`): same sums, same
  order, so the same bits as the numpy code beside them, which is the reference (`MLCUBE_HEAL=python`,
  `fast.python_only()`, `tests/test_fast.py`): change both together. `ui/healer.py` `better` decides when healed moves are kept (`record.healed`; `best_moves`).
  `moves/orientation.py` (pose maths) is tested but not used.

Planned (ROADMAP): `CubeObservation` per frame (everything before is perception). `SolveRecord` exists; analytics
and replay depend only on it, so they are testable without vision.

### Conventions that span files

- **Camera-aligned turn axes** (`moves/turns.py`, the contract between turn model, decoder and synthetic labels):
  axis 0/1/2 is the canonical pose's body axis nearest camera x (right) / y (down) / z (away), layer -1/0/+1
  along it, angles right-handed about +axis and wrapped to [-45°, 45°). Convert body-frame labels with
  `to_camera_aligned`. Notation only appears in `SolverView`; the scripts default to `overhead`, this desk's
  setup: the webcam looks down at the hands, solver at the image top, so it sees U and solver R = image left.
- **Real turn labels**: `data/raw/<date>/<clip>.turns.json` (camera turns, labelled by eye and checked by sticker
  tracking). `slow_turns_00` is the test clip: never train on it. Training with real clips of a still cube only
  teaches "real camera = not turning"; always include real clips that do turn.
- **Drill clips**: test clips are `TEST` in `scripts/cache_turn_features.py`: never train on them. Takes whose real number of
  repeats differs from the sidecar are in `REPS`, takes done differently in `ALG`; "ends solved" does not prove it (some
  drills are solved after 3), and 28 drills start scrambled. Voting the top face's colours through the known moves
  (`scripts/evaluate_facing.py`) finds such label errors. `data/raw/30fps` holds the drills filmed at 30 fps under the older
  clips' file names: the training scripts call them `30fps_<name>` (`cache_turn_features.clip_name`), and
  `evaluate_drills.py` scores them only when they are named.
- **Solves**: `runs/solves/solve_<stamp>.json` (`SolveRecord`, format 3: timer time, penalty, scramble, session;
  older formats load) + `.npz` (`SolveTrace`) + `.mp4` (timer attempts), with `sessions.json` and `settings.json`.
  Records without a session are the "Before timer" session (`history.LEGACY`).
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

`LearnedCubeDetector` and `TurnModel` ask for the CPU and Neural Engine; Core ML's compute plan puts
248/250 detector ops and all of the turn model's on the Neural Engine (FP16), not the Metal GPU. Measured on an M2 Pro:
2.8 ms a 1080p frame for the detector, 0.7 ms for the turn model; the engine at 60 fps takes about 65% of one CPU core
and 0.6 GB (`docs/findings/every-sticker.html`).

## Hardware notes

- Camera: open the **Insta360 Link 2C Pro** itself, `--camera "Link 2C"` (it offers 1080p60). The virtual camera
  offers only 30 fps unless Link Controller is running. The physical device returns no frames to OpenCV while Insta360 Link Controller holds it.
  OpenCV numbers cameras by device ID, so ffmpeg's indices can differ; names are safer. Lock exposure, white balance and focus (`docs/PHASE0.md`).
- The first camera read after opening fails; capture code retries for up to 3 s.
