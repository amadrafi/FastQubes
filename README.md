# FastQubes

The speedcubing timer that helps you get faster. Open source, runs locally, Mac only for now.

[![A recorded solve in FastQubes: the hands, the cube, the timeline and the moves](site/public/demo.jpg)](https://cube.amadrafi.dev)

## Install

```bash
brew install amadrafi/tap/fastqubes
```

It needs a Mac with Apple silicon, macOS 15 or newer, a webcam and about 1.3 GB of space. FastQubes is
then in your Applications folder. `brew upgrade` updates it. Everything stays on your Mac: no account,
nothing is uploaded.

The app has no paid Apple certificate. macOS would refuse to open it as an app from the internet, so
the installer takes that mark off this one app, after checking that it is the file released here.

Put the webcam above the desk, tilted down at your hands; 60 frames a second is best. The camera, its
position and how many videos to keep are in Settings.

## What it does

A csTimer-style timer: WCA random-state scrambles, hold space to start, any key to stop, optional
15 s inspection with WCA penalties, sessions, +2 / DNF, best and ao5 / ao12 / ao50 / ao100. The
camera checks the scramble and records every solve. Click a solve to see its video next to a 3D cube,
the moves, and the time of each CFOP stage. Analytics (key A) shows where your average solve goes: turning
and pausing by stage, recognition, your slowest OLL and PLL cases. Reconstruct corrects the moves with the colours the camera saw
(about 2 minutes a solve on average): every new solve or only the ones you pick, all on your Mac. Where the
moves could also be others, it plays you the moment and asks. Light and dark, with Apple's Liquid Glass on a new macOS. Keys: `?`.

**It still gets moves wrong.** On fast practice drills it reads 79% of moves right, and 91% after
reconstruction. Those tests used one desk and one cube, so yours may differ. It asks you about the moments it is not sure of.

## Contributing

Ideas, fixes and features are welcome: open an [issue](https://github.com/amadrafi/FastQubes/issues)
or a pull request. The setup is under [Development](#development); run `ruff check .` and `pytest`
before you send one.

---

## Development

Requirements: macOS on Apple silicon, [uv](https://docs.astral.sh/uv/), a webcam.

```bash
uv venv --python 3.12 .venv
uv pip install --python .venv/bin/python -e ".[dev,solver,ml]"
source .venv/bin/activate
(cd web && npm ci && npm run build)                # the page (Node 22 or newer)
native/heal/build.sh                               # healing in Rust, 5 times faster (optional)

# the trained models are not in git: they come with each release
gh release download -R amadrafi/FastQubes -p "fastqubes-models-*.zip"
unzip fastqubes-models-*.zip -d models

pytest                                             # needs no camera and no models
python scripts/camera_probe.py                     # cameras, and the frame rate each delivers
python scripts/cube_timer.py --camera "Link 2C"    # the timer, http://127.0.0.1:8765/
packaging/macos/build_app.sh                       # the Mac app, in dist/
```

The Mac app is a window ([`native/app/`](native/app/), Tauri) around the timer's page (`web/`, React)
and its engine (`src/mlcube/web/`, Python); [`site/`](site/) is the landing page and
[`packaging/homebrew/`](packaging/homebrew/) the release. How the timer works is in
[`docs/design/timer-app.md`](docs/design/timer-app.md).

### Project structure

```
src/mlcube/
  capture/      webcam, clip recording and playback
  detection/    finding the cube and reading its faces
  state/        the cube's state, scans, most likely legal state
  moves/        turns, notation, how the cube is held, healing
  analytics/    solves, sessions, averages, CFOP stages
  web/          the timer: server, rules, recorder, settings
  ui/           the older OpenCV app and the replay
web/            the timer's page (React)
native/         the Mac app's window and healing's inner loops (Rust)
site/           the landing page
packaging/      building the Mac app, the Homebrew release
scripts/        command line tools: apps, recording, training, evaluation
tools/synth/    Blender renders to train on
tests/          pytest suite
docs/           design notes, measured results, roadmap
data/ models/   not in git
```

### Roadmap

| Phase | Goal | Status |
|------|------|--------|
| 0. Foundations | Clip recording, replayable evaluation, ML environment | Done |
| 1. Learned detection + pose | Find the cube at any size and angle; Core ML models trained on synthetic data | Box detector done; pose net next |
| 2. Face reconstruction | Free-form scan to a full legal state | Live app working on recorded clips |
| 3. Turn tracking | Timestamped moves in standard notation, solved detection | 79% of moves right on fast drills as read, 91% after reconstruction with the colours seen; whole solves next |
| 4. CFOP analytics | Cross / F2L / OLL / PLL split with times, TPS and pauses | TPS, move counts, pauses, CFOP stages done; timer with scrambles, inspection, sessions, averages |
| 5. Replay viewer | Rewatch a solve on a digital cube with a stage timeline | In the timer: video, animated cube, moves as read vs reconstructed, CFOP stages |
| 6. Native app | A Mac app of its own, models on the Neural Engine | Window, engine and installer done |

A classical (no-ML) detector and guided scan exist as the baseline ([`docs/CLASSICAL.md`](docs/CLASSICAL.md)).

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for more detail.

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

### Cube notation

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

### Tech stack

- **OpenCV** – camera capture and image processing
- **Core ML / coremltools** – on-device inference on the Neural Engine
- **PyTorch / Ultralytics** – training the detector before export to Core ML
- **NumPy / SciPy** – geometry, state maths, piece assignment
- **kociemba** – two-phase solver: scrambles, and checking scanned states
- **pytest, ruff** – testing and linting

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
