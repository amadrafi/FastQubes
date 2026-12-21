# ML-Cube

Real-time Rubik's cube perception from a webcam, built for speedcubers.

ML-Cube watches a cube through an HD webcam, detects it, reconstructs its state, recognises every turn in standard notation, and turns the recorded solves into feedback on where a cuber is fast, where they are slow, and how to improve.

Models run on-device with **Apple Core ML** (target: MacBook Pro M2, Neural Engine).

---

## Roadmap

| Phase | Goal | Status |
|------|------|--------|
| 0. Foundations | Clip recording, replayable evaluation, ML environment | Done |
| 1. Learned detection + pose | Find the cube at any size and angle; Core ML models trained on synthetic data | Box detector done; pose net next |
| 2. Face reconstruction | Free-form scan to a full legal state | Live app working on recorded clips |
| 3. Turn tracking | Timestamped moves in standard notation, solved detection | 79% of moves right on fast drills as read, 91% after healing with the colours seen; whole solves next |
| 4. CFOP analytics | Cross / F2L / OLL / PLL split with times, TPS and pauses | TPS, move counts, pauses, CFOP stages done; browser timer with scrambles, inspection, sessions, averages |
| 5. Replay viewer | Rewatch a solve on a digital cube with a stage timeline | In the browser timer: video, animated cube, moves as read vs healed, CFOP stages |
| 6. Native app | SwiftUI + Core ML macOS app | Planned |

A classical (no-ML) detector and guided scan exist as the baseline ([`docs/CLASSICAL.md`](docs/CLASSICAL.md)).

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for more detail.

---

## Project structure

```
ML-Cube/
├── src/mlcube/
│   ├── capture/      # Webcam streaming, clip recording and playback
│   ├── detection/    # cube.py (whole-cube detector + tracker), face.py (3x3 face finder)
│   ├── state/        # cube.py (54-facelet model + moves), inference.py (legal-state
│   │                 #   inference), scanner.py (guided 6-face scan)
│   ├── moves/        # Move notation and turn detection
│   ├── analytics/    # Solve segmentation and training insights
│   └── viz.py        # Live overlays and debug drawing
├── scripts/          # CLI entry points (preview, dataset capture, export)
├── tests/            # pytest suite
├── data/             # Datasets (contents git-ignored)
│   ├── raw/          #   captured frames / video
│   ├── annotated/    #   labelled data
│   └── splits/       #   train / val / test lists
├── models/           # Trained weights and .mlpackage exports (git-ignored)
├── notebooks/        # Exploration and experiments
└── docs/             # Design notes and roadmap
```

---

## Getting started

Requirements: macOS on Apple Silicon, Python 3.11+, a webcam.

```bash
# 1. Create the environment (Python 3.12) and install everything
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,solver,ml]"
source .venv/bin/activate

# 2. List cameras with the frame rate each really delivers
python scripts/camera_probe.py

# 3. Run the tests
pytest
```

### The cube timer

```bash
python scripts/cube_timer.py --camera "Link 2C"    # opens http://127.0.0.1:8765/ in the browser
```

A csTimer-style timer: WCA random-state scrambles, hold space to start, any key to stop, optional
15 s inspection with WCA penalties, sessions, +2 / DNF, best and ao5 / ao12 / ao50 / ao100. The
camera checks the scramble, tracks every solve and records it at 1080p; click a solve to see the
video next to the 3D cube, the moves and the CFOP stages, and press Heal there to correct its moves
(a few minutes; Retry after a failed one, Stop to end it). Settings: gear button; keys: `?`.

### Record clips and measure a detector

```bash
python scripts/record_session.py --camera 0 --tag near
python scripts/evaluate.py data/raw/<date> --detector classical
```

See [`docs/PHASE0.md`](docs/PHASE0.md) for camera setup and which clips to record.

### Classical baseline: live cube detection overlay

```bash
python scripts/detect_cube.py          # add --debug to start with the debug view
```

Draws a box around the cube whenever one is in frame, at any angle.
Keys: `d` debug view (colour-class mask + why each region was accepted or rejected) ·
`p` save the raw frame to `data/raw/debug/` · `q` quit.

### Classical baseline: scan a cube

```bash
pip install -e ".[solver]"      # optional: prints a kociemba solution after the scan
python scripts/scan_cube.py
```

Follow the on-screen hint for each face (order U R F D L B). Keys:
`SPACE` capture face (once the status says STABLE) · `s` skip face (inferred) · `g` toggle guide box ·
`d` debug view · `p` save frame · `r` reset · `q` quit.

When all six faces are in, it prints the raw readings, the most likely **legal** state
(Kociemba 54-char string), any stickers corrected or filled in from constraints, and
which stickers are worth double-checking. See [`docs/CLASSICAL.md`](docs/CLASSICAL.md) for how it works.

To collect training frames for the detector:

```bash
python scripts/capture_dataset.py --camera 0 --out data/raw/session_01
# press SPACE to save a frame, q to quit
```

> On first run macOS will ask for camera permission for your terminal app.

---

## Cube notation

Moves follow WCA / Singmaster notation:

| Notation | Meaning |
|---------|---------|
| `R L U D F B` | Quarter turn of that face, clockwise as seen looking at the face |
| `R'` | Counter-clockwise (prime) |
| `R2` | Half turn |
| `r` / `Rw` | Wide turn (face + adjacent middle slice) |
| `M E S` | Middle slices |
| `x y z` | Whole-cube rotations |

The `mlcube.moves.notation` module parses, inverts and formats these.

---

## Tech stack

- **OpenCV** – camera capture and image processing
- **Core ML / coremltools** – on-device inference on the M2 Neural Engine
- **PyTorch / Ultralytics** – training the detector before export to Core ML
- **NumPy / SciPy** – geometry, state maths, piece assignment
- **kociemba** (optional) – two-phase solver for checking scanned states
- **pytest, ruff** – testing and linting

---

## Development workflow

```bash
ruff check .          # lint
ruff format .         # format
pytest                # test
```

Large files (datasets, `.mlpackage`, `.pt` weights) are git-ignored. If you need to version models later, consider Git LFS or DVC.

---

## License

Copyright (C) 2026 amadrafi

This program is free software: you can redistribute it and/or modify it under the terms of the
GNU Affero General Public License, version 3, as published by the Free Software Foundation
(`AGPL-3.0-only`, the full text is in [LICENSE](LICENSE)). It is distributed in the hope that it
will be useful, but WITHOUT ANY WARRANTY; without even the implied warranty of MERCHANTABILITY or
FITNESS FOR A PARTICULAR PURPOSE. Anyone who distributes the program, changed or not, or lets
people use a changed version over a network, must offer them its complete source under the same
license.

Versions up to and including commit `734e343` (21 December 2026) were released under the MIT
License; those versions stay available under it.

The models are trained with [Ultralytics](https://github.com/ultralytics/ultralytics) (AGPL-3.0)
and the solver uses [kociemba](https://github.com/muodov/kociemba) (GPL-2.0), each under its own
license.
