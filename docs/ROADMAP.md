# Roadmap

Goal: a camera watches a speedsolve, tracks the cube, reconstructs its legal state, tracks every
turn, detects solved, splits the solve into Cross / F2L / OLL / PLL with timings, and replays it
on a digital cube. Models run on Core ML. The app is Python for now, with a Swift port later.

## Architecture

```
camera 1080p60 -> cube detector -> crop -> pose/keypoint net -> facelet observations
   -> state estimator (legal state) -> move decoder -> SolveRecord -> CFOP analytics + 3D replay
```

Two fixed interfaces keep the phases independent:

1. `CubeObservation` (per frame): cube box, 3D pose, per-visible-facelet colour probabilities,
   turning-layer estimate, timestamp. Everything before it is perception, everything after is logic.
2. `SolveRecord` (per solve): start state, timestamped moves, orientation track, video path.
   Analytics and replay depend only on this, so they are built and tested without any vision.

Live and after-solve tracking share one move decoder (a beam search over legal move sequences).
Live mode runs it with a short delay; after-solve mode runs it over the whole recording with the
extra constraint that the final state is solved.

## Phase 0: Foundations — done
Recording, replayable evaluation, ML environment. See [PHASE0.md](PHASE0.md).
Exit: baseline numbers for the classical detector on recorded clips.

## Phase 1: Learned cube detection and pose
Fixes detection of a cube that is small in frame.
- Synthetic data generator (Blender, headless): random scrambles, pose, distance, mid-turn layers,
  lighting, backgrounds, finger-like occluders, top-down camera. Labels are free: box, the 8
  projected cube corners, visibility, facelet colours, turning layer and angle.
- Stage A: YOLO-nano box detector on the full frame.
- Stage B: keypoint network on a 256 px crop predicting the 8 cube corners; pose from PnP.
  Corner labels are geometry-only; which face is which colour is resolved in Phase 2.
- Real-data loop: correct 200-500 auto-labelled frames from recorded clips, fine-tune.
- Core ML export, run through `coremltools` behind the existing `CubeDetection` type.

Exit: cube found in >= 98% of frames down to about 10% of frame height on held-out real clips;
projected facelet centres land on the right sticker; >= 60 fps on Core ML.

## Phase 2: Face reconstruction and legal state
- Project every visible face's 3x3 grid from the pose and sample each facelet.
- Per-session colour calibration from the centres (`estimate_refs`, `colour_logp`).
- `state/accumulator.py` replaces the key-press scan: turn the cube around freely, evidence for
  all 54 facelets accumulates, `infer_state` gives the legal state, the scan ends by itself.
- Scramble prior: the app generates the scramble, so the expected state is known and only confirmed.

Exit: 20 real scrambles reconstructed correctly from a free-form scan in under about 5 s each.

Status: `state/accumulator.py` and the live app (`scripts/cube_app.py`) work: synthetic scans finish in about
3 s, and recorded clips reconstruct. Faces are read one per frame with a classical grid fit inside the learned
box, not yet from a projected pose. Not yet measured against 20 real scrambles with ground truth.

## Phase 3: Turn tracking and solved detection
- Whole-cube rotations come from the pose track.
- Per-frame move evidence: the pose net's turning-layer output, plus how well visible colours
  match the state predicted after each candidate move.
- `moves/decoder.py`: beam search from the known start state; every hypothesis is legal by
  construction; solved is `state == SOLVED` up to orientation.
- Ground truth: prompted algorithm drills, synthetic animated solves, and the check that
  scramble + decoded moves must end solved.

Exit: full real solves decoded with >= 99% of moves right at normal speed in after-solve mode.
Live mode is kept if it stays close to that, otherwise after-solve becomes the default.

Status: moves are read as a sequence (`moves/sequence.py`, trained with CTC on drills whose move order is known),
from the turn model's features. All 54 kinds of move: faces, slices, wide moves, rotations. 72% of moves right on
13 fast real test clips, 100% on R U R' U' at 11-12 TPS; slices a third, rotations 2 of 18
(`docs/findings/sequence-model.html`). Then (`docs/findings/facing-healing-replay.html`): `seq_v4` (reversed and
spliced clips, a move prior) 79% as read; the colours on top give how the cube is held (`moves/facing.py`) and
checkpoints, and healing from the scanned state to solved (`moves/heal.py`, the beam search above) gives 91% of moves
on 7 test drills. Whole real solves (`docs/findings/every-sticker.html`): since version 0.3.4 all 55 of 26 and 27 December, at
30 and 60 fps and from two cameras, heal to solved; none is verified. Next: calibrate the confidence again, train the turn
model on cameras at an angle, then healed solves as training data.

## Phase 4: Solve sessions and CFOP analytics
- `SolveRecord`, solve start and end.
- Stage predicates on states: cross done, F2L pairs solved (0-4), OLL done, PLL done.
- Time and move count per stage and per F2L pair, turns per second, recognition pauses.
- Testable without vision, so it can be built alongside Phase 3.

Status: `analytics/solve.py` has `SolveRecord` (JSON), HTM/QTM/STM/ETM counts, TPS, pauses and `LiveTPS`; every
solve is saved when it ends (`analytics/history.py`). `data/cfop.py` has stage predicates on states (used by
healing); `analytics/cfop.py` splits each solve into cross, F2L pairs, OLL, PLL. The browser timer
(`scripts/cube_timer.py`, `docs/design/timer-app.md`) has WCA random-state scrambles, inspection with WCA penalties,
sessions, +2/DNF and WCA averages; every solve is tracked, recorded at 1080p and healed.

## Phase 5: Replay viewer
3D cube replaying a `SolveRecord` at real timing, timeline with CFOP stage bands, scrubbing,
recorded video side by side, per-stage time table.

Status: in the app (h) and `scripts/replay_solves.py`: list of solves, 3D cube at real timing, moves as read and
healed side by side, timeline with pauses, solved or not (`ui/replay.py`). The browser timer's solve page adds the
video in sync, CFOP stage bands and a stage table.

## Phase 6: Native Mac app
Built with Tauri around the Python engine rather than in SwiftUI (`native/app`): the camera, models and
timer already kept up with 60 fps, and rewriting them would have risked accuracy. Models run on the
Neural Engine, healing's inner loops in Rust on the performance cores. The `SolveRecord` format carries over.

## Earlier work
The classical (no-ML) detector and guided six-face scan are described in [CLASSICAL.md](CLASSICAL.md).
They remain as the baseline; the state model and legal-state inference are reused unchanged.
