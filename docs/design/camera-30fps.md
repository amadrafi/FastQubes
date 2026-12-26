# 30 fps cameras

A user reports that solves from a 30 fps camera cannot be reconstructed (26 December 2026). The cube is
found; the turns are not read. This says why, and what to do.

## Answer

Mostly our implementation. The sequence model counts frames, not time, and has only ever seen 60 a
second. At 30 every turn passes it at double speed. Putting the frames back on a 60 Hz clock before the
sequence model, with no new training, recovers most of the loss. What is left is a real limit of 30 fps:
fewer moves read right than at 60, but enough for some solves to be reconstructed.

## Measured

Before the fix was built, with a prototype. Existing 60 fps recordings with every other frame thrown away. `seq_v4`, moves read with the prior
(`reader.read_trace`). "Fixed" mixes a frame between each two before the sequence model.

| Moves right | 60 fps | 30 as shipped | 30 fixed |
|---|---|---|---|
| 13 test drills (347 moves, both halves of the frames) | 75.8% | 29.4% | 67.9% |
| R U R' U' at 8.9 TPS (`sexy_02`) | 100% | 8% | 83% |
| 5 real solves, against their healed moves (292 moves) | 74.0% | 37.7% | 51.4% |
| 9 test drills, 1/30 s shutter imitated (323 moves) | - | 31.6% | 61.3% |

The healed moves were found from the 60 fps reading with the same model, which favours that column.

Whole solves reconstructed to solved:

| | 60 fps | 30 as shipped | 30 fixed |
|---|---|---|---|
| 16 solves, from the live reading | 13 | 2 | 8 |
| ... of those, 80% sure or more | 8 | 1 | 4 |
| 2 solves read again from their video (what Reconstruct does first) | 2 | 0 | 2 |

None is verified, at any frame rate: "to solved" means the moves found solve the cube, not that they are proven right.

## Why

1. **The sequence model's window is in frames** (`moves/sequence.py`, `BLOCKS`: 7 to either side). That is
   0.12 s at 60 fps and 0.23 s at 30. A turn it learned as 4 frames arrives as 2. This is the main cause.
2. **Other numbers are frames too.** `JOIN = 12` (0.2 s) joins two flicks into a double; in `read_trace` it is
   0.4 s at 30, so two separate turns can become one. `FPS = 60` sets the live delay (`reader._joined`) and the padding.
   In `moves/offline.py`, `STILL_NEAR = 8` drops stickers for twice as long and `STILL_MOTION` compares frames
   twice as far apart, so fewer colours reach healing (450 sightings against 629 when fixed, one solve).
3. **Healing gets too little to work with.** It is written for about 35% of moves read wrong, not over 60%.

Not the cause: the detector, the colours on top (12 a second), or the turn model. Its earlier frames are
chosen by time (33 and 67 ms), which at 30 fps are exactly the last two frames.

## What stays hard

A fast quarter turn is visibly under way for 50-75 ms (median of the hand-labelled drills; the shortest
43 ms). At 60 fps that is 3-4 frames, at 30 fps 1.5-2. One picture of a layer half way does not say which way it turns.
The errors on the test drills show it (347 moves, 60 fps -> 30 fixed): wrong direction 12 -> 31,
missed 28 -> 47. A 30 fps shutter may also stay open longer in dim light; imitated, that costs about 6 points more.

So 30 fps will stay behind 60. Below about 20 fps a whole turn can fall between two frames, and at 3 fps
(if a camera really delivers that) several do: that cannot be fixed by reading better.

## Plan

### 1. Read on a 60 Hz clock: done, 26 December 2026

- `moves/sequence.py`: `on_clock` says which frames to mix in between which, `mix` does it, and
  `SequenceDecoder` does the same as frames arrive. Holes over 0.1 s stay holes.
- **Switched on by the camera's usual rate** (median gap of the last 31 over 22 ms), not gap by gap: at 60 fps
  that costs 3 points (75.8% -> 72.9%), as uneven timestamps look like lost frames.
- `moves/offline.py` `clocked`: the same for a video read again. Mixed frames show no colours, and `motion` is
  shared out among the steps.
- `ui/healer.py` `off_clock`: solves saved at 30 fps by version 0.3.1 or older are read again from their video, or
  from the live trace's features, when Retry or Reconstruct is asked for.
- `covers` still calls more than 0.1 s without a frame a hole (three frames at 30); the live trace fills it.

Checked:

| | before | now |
|---|---|---|
| 60 fps: 88 recordings, moves and probabilities | - | the same, bit for bit |
| Test drills, live pipeline, every other frame, read again | 29% | 67% |
| ... with a 1/30 s shutter imitated | 32% (9 of the 13 drills) | 63% |
| 40 fps (two of three frames), fast test drills | 63% | 73% |
| 2 solves as 30 fps files through the app's stages: same moves as at 60 | failed; 88% | 97%; 97% |

**What it costs:** slow, careful turning. `slow_turns_00`, really filmed at about 40 fps with turns of about 180 ms (in
solving: about 60), went from 25 of 30 turns right to 20. The network knows quick turns best, and reading that clip too fast
happened to help. At solving speed the clock wins clearly, so it stays; step 5 should add slow turns.

### 2. Keep measuring it: partly done

`scripts/evaluate_drills.py --every 2 [--shutter]` reads the test clips as a 30 fps camera. Still to do: the same
for whole solves in `scripts/heal_solve.py`.

### 3. Tell healing what 30 fps gets wrong

`Settings` for traces from slow cameras: a likelier wrong direction (`direction`, now 0.02) and missed
move (`burst`), fitted on training drills at 30 fps. It uses the colours to repair just the errors 30 fps adds. No new
model, so it comes before training.

### 4. Get 60 fps where the camera has it

Many webcams give 60 only at 720p, and we always ask for 1080p. When 1080p delivers about 30, try 1280x720 at 60
and keep it if it really arrives. Not tested yet: it needs such a camera, and a check that a cube at 720p reads as well.
Show the measured rate beside the camera in Settings, and suggest more light.

### 5. Train for 30 fps

- **Sequence model**: tried once with `seq_v4`'s recipe and half the versions at 30. Little gain on drills
  (67.9% -> 68.0% at 30; 75.8% -> 77.2% at 60), more on real solves (51.4% -> 56.2%), and with blur
  61.3% -> 63.8%. At 60 it fell from 74.0% to 69.9% against the healed solves, so it needs folds and a second look before it ships.
- **Turn model**: the larger chance, as the direction is lost there. Train with an imitated 1/30 s shutter; for
  reading again from video, also show it the *next* frame.
- **Real 30 fps clips**: record the drills at 30 on another camera. Everything above is made from one 60 fps
  camera, one desk and one cube.

## Not known yet

- The user's camera: model, measured rate, light, angle. One of their solves (`.json`, `.npz`, `.mp4`) would show
  whether this is all of it.
- Whether imitated 30 fps matches a real 30 fps webcam (compression, shutter, rolling shutter). The clips of 21
  November really ran at 33-40 fps, but none of them shows turning at solving speed with known moves.
