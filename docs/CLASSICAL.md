# Classical baseline: cube detection and state scan

No training data or ML model is needed. It works on stickerless and stickered cubes.

```
webcam frame ─► cube detection ─► face detection ─► 3x3 colour sample ─► scanner buffer ─► 6 faces ─► legal-state inference
              detection/cube.py   detection/face.py                      state/scanner.py            state/inference.py
```

## 0. Whole-cube detection (`mlcube.detection.cube`)

Finds the cube at any angle and drives the live overlay (`scripts/detect_cube.py`).

1. The frame is downscaled to 640 px wide. Each pixel is labelled red, orange, yellow, green, blue or white in HSV, or left unlabelled if it isn't a cube colour.
2. Nearby coloured pixels are grouped by dilation into regions. White patches are attached to a region only when they touch it and are no bigger than it, so a white face counts but a white wall doesn't.
3. A region counts as a cube when it is big enough, reasonably solid, not too elongated, and has at least **two colour groups**. Red and orange count as one "warm" group, so a hand can't pass.
4. `CubeTracker` smooths the box, needs 2 frames in a row before showing it, and holds it for 6 frames after it's lost.

The cube region then guides face finding: quads are searched inside it, and its outline is added as a candidate, because a face held flat to the camera *is* the cube outline.

**Debugging on real footage:** press `d` to show the colour-class mask, each region's verdict (`ok`, `small`, `sparse`, `1 colour group` …) and each face candidate's rejection reason. Press `p` to save the raw frame to `data/raw/debug/` for tuning.

## 1. Face detection (`mlcube.detection.face`)

1. **Proposals.** Run Canny on each LAB channel separately and OR the results together. Grayscale edges alone miss colour-only boundaries, for example a blue face on a dark background. Contours are then reduced to roughly square quadrilaterals. Rounded stickerless corners are handled with `minAreaRect`, and quads touching the frame border are rejected.
2. **Verification (grid score).** Each quad is warped flat to 300×300 and split into 3×3 cells, with 25% trimmed off each cell's edges. A real face has cells that are each internally uniform. The detector requires at least 6 cells with LAB std below 18, a median std below 12, and some colour contrast between cells (or a single saturated or bright colour, i.e. a solved face). The colour-contrast check stops plain walls from passing as faces.
3. **Guide-box fallback** (`g` key). This samples a fixed centred square instead of using proposals, for difficult lighting or backgrounds.

Cells that fail the uniformity check (a finger, glare) are marked as not seen rather than guessed.

## 2. Scanning (`mlcube.state.scanner.FaceScanner`)

- The last 8 frames are buffered. A face can only be captured once at least 6 of them contain a detection.
- Each cell's colour is the median over the frames where it was uniform. A cell that was occluded in most frames is marked unseen.
- Faces are scanned in URFDLB order using the on-screen orientation hints, so each 3×3 grid lines up with the Kociemba facelet layout.
- A face can be skipped (`s`); all nine of its stickers are then inferred.

## 3. Legal-state inference (`mlcube.state.inference.infer_state`)

A cube is 8 corners and 12 edges, each with a fixed set of colours and a fixed chirality, subject to three invariants:
corner twist ≡ 0 (mod 3), edge flip ≡ 0 (mod 2), and corner permutation parity = edge permutation parity.

1. **Colour model.** Reference colours come from the seen centres and are refined with k-means. Each reading gets a Gaussian likelihood under each colour, combined with a confusion model: red↔orange and white↔yellow mix-ups are cheap explanations, anything else is expensive. Unseen stickers get a uniform prior.
2. **Piece assignment.** Every (slot, piece, orientation) combination is scored, and the Hungarian algorithm finds the best assignment for corners and for edges.
3. **Invariant repair.** If the parities disagree, the cheapest single swap fixes it. The cheapest 1–2 orientation changes fix the twist and flip sums.

The output is the most likely legal 54-character state, ready for `kociemba.solve()`. It also lists which stickers were corrected, which were filled in, and which near-ties are worth a rescan.

## Cube model (`mlcube.state.cube`)

This is a 54-facelet model whose move permutations are derived from 3D geometry. It supports face turns, wide moves, slices and rotations, and the tests check it against the inference piece tables and the kociemba solver. Phase 3 (turn detection) will reuse it.

## Tests

`tests/test_face_detection.py` renders synthetic stickerless faces in perspective. `tests/test_inference.py` covers scrambles with noise, occluded stickers, a skipped face and a misread sticker. `tests/test_scanner.py` runs a full scan end to end.

## Known limitations

- The corner ordering assumes the face is held roughly upright (not near 45°).
- A scan only gives a static state. Live tracking comes in Stage 2/3.
