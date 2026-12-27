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

### 3. Tell healing what 30 fps gets wrong: tried, does not help (26 December 2026)

The idea: `Settings` of their own for slow cameras, with a likelier wrong direction and missed move. Nothing was built in.

- **The settings already allow for it.** The rates that make the true moves of 19 training drills most likely, read by
  networks that had not seen them: `direction` 0.024 at 30 fps (0.009 at 60) where the setting is 0.02, `burst` 0.011 (0.009)
  where it is 0.03. On held-out drills the fitted rates gained 0.014 nats a move at 30, nothing at 60.
- **Whole solves do not change.** The owner's 11 real 30 fps solves (their gaps are 33.3 ms) and 22 older ones thinned to 30,
  read by 0.3.2 or as it reads:

| Settings | 11 real, from video | 11 real, live | 22 thinned, live |
|---|---|---|---|
| as they are | 2 | 5 | 8 |
| fitted to 30 fps | 2 | 5 | 9 |
| looser (`direction` 0.04, `burst` 0.045, `pause` 0.06) | 2 | 5 | 8 |
| checkpoints trusted less (0.9 / 0.8 / 0.7) | 1 | 2 | - |
| lists and beam 2-3 times as long | 3 | 5 | - |

  The one solve more of the longer search was 3% sure, in twice the time.
- **So the reading has to get better**, not what healing makes of it.

Seen on the way, not explained: on the 11 real solves the video read again healed 2 and the live reading 5, those 2 among
them, though the video reads the test drills better (30 fps: 72% right with 8 versions, 67% with one). The app tries both, so nothing is
lost, but it keeps the video's answer when that solves, however unsure. Worth a look: the video's colours.

### 4. Get 60 fps where the camera has it

Many webcams give 60 only at 720p, and we always ask for 1080p. When 1080p delivers about 30, try 1280x720 at 60
and keep it if it really arrives. Not tested yet: it needs such a camera, and a check that a cube at 720p reads as well.
Show the measured rate beside the camera in Settings, and suggest more light.

### 5. Train for 30 fps

- **Sequence model**: tried once with `seq_v4`'s recipe and half the versions at 30. Little gain on drills
  (67.9% -> 68.0% at 30; 75.8% -> 77.2% at 60), more on real solves (51.4% -> 56.2%), and with blur
  61.3% -> 63.8%. At 60 it fell from 74.0% to 69.9% against the healed solves, so it needs folds and a second look before it ships.
  Whole solves, live: the 11 real ones 5 as before, the 22 thinned ones 8 -> 11 (4 more, 1 lost in all: could be luck).
- **Turn model**: the larger chance, as the direction is lost there. Train with an imitated 1/30 s shutter; for
  reading again from video, also show it the *next* frame.
- **Real 30 fps clips**: recorded on 26 December 2026, 20 drills in `data/raw/30fps` (all at 33.3 ms, no lost frames).
  Results below.

#### What the real clips say (26 December 2026)

As 0.3.2 reads them, 65% of 736 moves are right, on clean cube boxes (see the detector below). Of the errors, 139 are a
wrong direction or amount and 93 a missed move.

Sequence networks trained without the algorithms they are scored on (4 folds, one network each):

| Trained on | real 30 fps | older drills thinned to 30 | older drills at 60 |
|---|---|---|---|
| `seq_v4`'s recipe | 55.3% | 59.1% | 68.8% |
| ... half the versions at an imitated 30 | 55.2% | 61.5% | 67.2% |
| ... with the real clips | **63.3%** | 67.2% | 71.1% |
| ... with both | 62.8% | 67.6% | 71.3% |

**The real clips help, imitated 30 fps does not** (+8.0 points on real 30 fps, 95% range +4.9 to +11.2 over the algorithms).

A candidate (3 networks, the real clips, no imitation; the algorithms kept for testing left out) against `seq_v4`:

| | `seq_v4` | candidate |
|---|---|---|
| Test algorithms, real 30 fps (228 moves) | 57.0% | 64.5% |
| Test clips thinned to 30 | 66.4% | 68.0% |
| Test clips at 60 | 74.6% | 77.5% |
| Solves reconstructed: 22 thinned, live | 8 | 15 |
| ... the 11 real 30 fps ones, live | 5 | 4 |
| ... the 22 at 60 fps | 17 | 17 (the same 17) |
| ... of those at least 80% sure | 8 | 3 |

**Not shipped at first**: the real 30 fps solves do not gain (one 94% sure as before; the ones that changed were under 20% sure), and
at 60 fps it is less sure of the same answers (86-100% the same moves).

**Then the turn model too** (`turn_v7`: `turn_v6`'s data and 15 of the clips, 1,505 frames of them each counted 4 times, on
clean boxes; 6 epochs from `turn_v6`), with a sequence model trained on its features. The test algorithms were in neither.

| | `turn_v6` + `seq_v4` (0.3.2) | `turn_v6` + candidate | `turn_v7` + its own |
|---|---|---|---|
| Test algorithms, real 30 fps (228 moves) | 57.0% | 64.5% | 63.6% |
| Test clips thinned to 30 (347, both halves) | 66.4% | 68.0% | 69.5% |
| Test clips at 60 (347) | 74.6% | 77.5% | 80.4% |
| Solves from video, one version: 11 real 30 fps | 5 | 5 | 6 |
| ... 15 thinned to 30 | 3 | 8 | 7 |
| ... the same 15 at 60 | 10 | 12 | 12 |

(Read from the video with one version of the crop for all three, so these counts differ from the live ones above. The new
solves of the 11 real ones are 2-5% sure, so they count for nothing.)

- **The new turn model adds nothing at 30 fps**; it reads the older clips at 60 a little better, but reconstructs no more
  solves. Not worth a new turn model by itself.
- **The sequence model alone gives nearly all of the gain**, and is one small file to change. It is the one to consider shipping.
  First check it the way the app reads: 8 versions from the video, then the live trace, at 60 fps above all, because live it was less sure.
- **The 11 real solves stay at 5-6 whatever reads them.** What stops them was not known then (it is now: `docs/design/sticker-pose.md`). They are read worse than thinned ones only if
  something else differs. The detector on the plain last layer was one candidate; it is not that (next section).

#### The new detector and the candidate, as the app reads (26 December 2026)

`cube_det_v4` (`docs/findings/plain-tops.html`) and the candidate sequence model (`turn_v6` stays), each alone and together, through the app's
own stages: 8 versions from the video, then the live trace. All 13 real 30 fps solves and all 30 older 60 fps ones with a
video. The fallback uses the live trace as it was recorded, so with the old detector's boxes.

| | today | candidate | `cube_det_v4` | both |
|---|---|---|---|---|
| 13 real 30 fps solves reconstructed | 5 | 6 | 5 | 6 |
| 30 solves at 60 fps reconstructed | 22 | 24 | 22 | 24 |
| ... at least 10% / 50% / 80% sure | 13 / 6 / 1 | 17 / 5 / 1 | 16 / 8 / 3 | 20 / 6 / 1 |
| Live, test algorithms, real 30 fps (228 moves) | 52.6% | - | - | 62.3% |
| Live, older test clips at 60 (347 moves) | 73.5% | - | - | 77.2% |

- **Together they do no harm at 60 fps** and read live better at both rates. Over all 43 solves 27 -> 30 (4 won, 1 lost that was 1% sure): could be luck.
- **Real 30 fps solves are still not fixed.** 8 of the 13 fail with today's models and 6 of those in all four columns, so
  the lost cube was not the reason. What the candidate wins there is under 10% sure. The next thing to find out is what is different in those
  (found on 27 December, next section).
- The app keeps a video answer that solves, however unsure. With the candidate alone `154445` kept one under 1% sure where
  the live trace gave 65% before. Trying the live trace too when the video's answer is unsure looks worthwhile.

**Built in**: `cube_det_v4` and the candidate, as `seq_v5`, from version 0.3.3 on.

#### Why real 30 fps solves still failed (27 December 2026)

Not the moves alone: healing got too few of the colours the video shows. Read through the cube's pose, and kept wherever
the picture is still, they take 29 of 29 real 30 fps solves to solved where 0.3.3 takes 13, with the same models (version 0.3.4;
`docs/design/sticker-pose.md`, `docs/findings/every-sticker.html`). The app now also heals from the live moves each time
and keeps the answer that explains more of the video, which settles the point about `154445` above.

The clips in the training scripts:

- **Names collided**: `TEST`, `REPS`, `ALG` and the cache's files go by the clip's name without its folder. The clips of
  `data/raw/30fps` are now called `30fps_<name>` there (`clip_name`).
- **`jperm_00` holds 5 repeats**, not 6 (likelihood, and by eye). The other 19 hold 6.
- Keep `tperm`, `uaperm`, `oll_h`, `fat_antisune` and `y` for testing: no training clip has them.
- `data/annotated/seq_30fps` (not in git) has the features, clean boxes, candidate and scripts of this trial.

#### The detector loses a plain top, white worst of all

With white on top `cube_det_v3` finds nothing, or only the logo on the centre, in up to 46% of a clip's frames (`y_00`; `jperm`
32%, `sledge` 28%, `tperm` 26%). With yellow on top 0-2%, and 0% in seven older clips checked. In the owner's 13
30 fps solves it loses 1-4% of the frames in all, but 4-27% in the last tenth, never longer than 7 frames. The last layer there is
yellow: the lost frames show a top that is all or nearly all yellow, often smeared by a U turn. So any plain top is hard. A lower
threshold (0.05 instead of 0.35) brings back about half of them. It is no matter of frame rate, and needs the detector trained with such frames.

## Not known yet

- The user's camera: model, measured rate, light, angle (0.3.4 no longer depends on the angle as much). One of their solves (`.json`, `.npz`, `.mp4`) would show
  whether this is all of it.
- Whether imitated 30 fps matches a real 30 fps webcam (compression, shutter, rolling shutter). The clips of 21
  November really ran at 33-40 fps, but none of them shows turning at solving speed with known moves.
