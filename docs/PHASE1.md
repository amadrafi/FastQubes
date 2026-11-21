# Phase 1: classical cube detection and state scan

No training data or ML model is needed. It works on stickerless and stickered cubes.

```
webcam frame ─► face detection ─► 3x3 colour sample ─► scanner buffer ─► 6 faces ─► legal-state inference
              detection/face.py                        state/scanner.py            state/inference.py
```

## 1. Face detection (`mlcube.detection.face`)

1. **Proposals.** Run Canny on each LAB channel separately and OR the results together. Grayscale edges alone miss colour-only boundaries, for example a blue face on a dark background. Contours are then reduced to roughly square quadrilaterals. Rounded stickerless corners are handled with `minAreaRect`, and quads touching the frame border are rejected.
2. **Verification (grid score).** Each quad is warped flat to 300×300 and split into 3×3 cells, with 22% trimmed off each cell's edges. A real face has cells that are each internally uniform. The detector requires at least 7 cells with LAB std below 14 and a median std below 10. The largest quad that passes is the face.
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
