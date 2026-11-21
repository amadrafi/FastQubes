# Roadmap

## Stage 1 — Cube detection + state scan ✅ v1 (classical)
Implemented without ML — see [PHASE1.md](PHASE1.md). Remaining ideas:
- Handle faces held at ~45° (corner ordering assumes roughly upright).
- Use the scan's colour references for live tracking in later stages.

### Learned detector (optional upgrade)
- Capture a varied dataset (lighting, backgrounds, hands, angles, scrambled vs solved, stickered + stickerless).
- Label bounding boxes (and optionally the visible corner keypoints for pose).
- Train a small detector (e.g. YOLO-nano class) and export to Core ML.
- Target: real-time (≥30 FPS) on M2 at 720p/1080p input.

## Stage 2 — Live state tracking
(Colour classification and legal-state inference already shipped in Stage 1.)
- Rectify each visible face from the detected pose into a 3×3 facelet grid.
- Classify facelet colours robustly under varying lighting (stickerless plastic differs from stickers).
- Infer unseen facelets probabilistically using cube constraints: each corner/edge is a valid piece, each colour appears 9 times, piece parity/orientation rules.
- Track state over time so faces seen earlier remain known.

## Stage 3 — Turn detection
- Detect which layer moved and by how much (90°/180°, direction) between frames.
- Distinguish face turns from whole-cube rotations and wide/slice moves.
- Validate moves against the tracked state; output a timestamped move sequence.

## Stage 4 — Solve analytics
- Detect solve start/end.
- Segment into phases (Cross, F2L pairs, OLL, PLL — CFOP first; other methods later).
- Metrics: phase times, TPS, pauses/lookahead gaps, recognition time, move count vs optimal.

## Stage 5 — Speedcubing training tool
- Per-user history and trends.
- Highlight slow cases (e.g. specific OLL/PLL algorithms) and suggest drills.
- Compare execution against reference algorithms.
