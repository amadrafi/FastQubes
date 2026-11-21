# ML-Cube

Real-time Rubik's cube perception from a webcam, built for speedcubers.

ML-Cube watches a cube through an HD webcam, detects it, reconstructs its state, recognises every turn in standard notation, and turns the recorded solves into feedback on where a cuber is fast, where they are slow, and how to improve.

Models run on-device with **Apple Core ML** (target: MacBook Pro M2, Neural Engine).

---

## Roadmap

| Stage | Goal | Status |
|------|------|--------|
| 1. Cube detection | Locate the cube in each webcam frame (bounding box / keypoints) in real time | Planned |
| 2. State reconstruction | Classify visible facelet colours and infer hidden ones from piece constraints; must work on **stickerless** cubes | Planned |
| 3. Turn detection | Recognise moves in standard notation (`R U R' U'`, wide moves, slices, rotations) | Planned |
| 4. Solve analytics | Split solves into phases (e.g. Cross / F2L / OLL / PLL), measure TPS, pauses and recognition time | Planned |
| 5. Training tool | Show users where they are fast or slow and suggest what to practise | Planned |

See [`docs/ROADMAP.md`](docs/ROADMAP.md) for more detail.

---

## Project structure

```
ML-Cube/
├── src/mlcube/
│   ├── capture/      # Webcam access and frame streaming
│   ├── detection/    # Cube detector (Core ML inference wrapper)
│   ├── state/        # Facelet colour classification + cube state model
│   ├── moves/        # Move notation and turn detection
│   └── analytics/    # Solve segmentation and training insights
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
# 1. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate

# 2. Install the package with dev tools
pip install -e ".[dev]"

# 3. Check the webcam works (press q to quit)
python scripts/webcam_preview.py --camera 0

# 4. Run the tests
pytest
```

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
- **NumPy** – geometry and state maths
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

TBD.
