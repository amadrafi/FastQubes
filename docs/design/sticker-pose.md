# Every sticker in view: reading the cube through its pose

The owner, 27 December 2026: 30 fps solves reconstruct badly, and so do solves filmed with the
MacBook's own camera, from another angle. Longer processing is fine; what counts is that nearly every
solve is reconstructed. This says why they failed and what version 0.3.4 does about it.

## Why they failed

1. **Clear pictures were thrown away.** This is the main cause. Stickers were left out wherever the sequence model thought
   a move might be near, and where it is unsure, that is everywhere: of five sharp frames of a still cube
   (`20261227_165259`, 4.30-4.44 s) one sticker was left. At the desk at 30 fps 4.2 of the top's 9 stickers were kept per look; now 8.8.
2. **The side was read badly.** It was cut out as a straight strip between the top face and the detector's box, which is
   wrong as soon as the cube is turned in the picture. Reading it right adds less than first thought: 1.2-1.3 side stickers a look
   became 1.3-1.8, as fingers cover most of it.
3. **One lost moment ends it.** In six failed solves healing followed the cube, lost it at one point,
   mostly in the cross, and never came back: every later picture contradicted what it thought.
4. **The move model knows one angle.** On the built-in camera 12% of the moves heard were F, 5-7% at
   the desk: turns of the top, seen at 45 degrees. The 8 flips and quarter turns of a video read again are
   real views only for a camera straight above; at an angle they can make the right move less likely
   (a U read at 0.65 live was at 0.20 from the video).

More search does not help: lists and beam 3 to 4 times as long solved 0 of 6 failed solves, from the
video or the live reading.

## What changed

- **`moves/stickers.py`**: the cube's pose is fitted to the corners of the face seen best and to the box
  (Levenberg-Marquardt from the two poses a square in perspective allows, about 2 ms). Every cell of
  every other face towards the camera is read where the pose puts it.
- **The solve's own colours**: while the cube still shows the scramble its stickers are known, so each
  colour is learned from this video.
- **Stillness from the picture**: a sticker counts when it reads alike for 25 ms. The move model has no say.
- **The camera's view from the picture**: the main face leans up when it is the top, down when it is the
  back. When that is clear (a sine over 0.3) it goes before the setting; `trace.view` says so.
- **`moves/heal.py` 4.2**: such traces (`trace.stickers == "pose"`) are healed from every side's
  stickers, not only the top and the back. Older traces heal as before.
- **`ui/healer.py`**: a solve is healed from the moves read from the video and from those read live, both
  against the video's stickers. The answer that explains more of the video's still pictures is kept
  (`heal.explained`), then the surer one. When it explains less than 97% (`FITS`), the solve is healed two
  ways more: with healing 4.0's assumptions, and from calm pictures only. Videos read by older versions are read again when
  Reconstruct or Retry is asked for.

## Measured

Stickers, on 39 drills at 60 fps whose moves are known, 0.15 s or more from any move:

| | strip (0.3.3) | pose |
|---|---|---|
| top stickers right | 97.9% | 99.4% |
| side stickers right | 90.7% | 95.3% |
| side stickers per look | 0.77 | 1.08 |
| hold right | 82% | 83% |

(The 20 drills at 30 fps are left out: their truth is unsure, both readings contradict it alike.)

The owner's 55 real solves of 26 and 27 December with a video, each read once with the same models and healed by
the app's own stage with 0.3.3's stickers and with these. "Explained" is the share of a solve's still pictures
whose every sticker the answer accounts for, over the solves both take to solved:

| | 0.3.3 | now |
|---|---|---|
| 29 at 30 fps (4 of them on the built-in camera): to solved | 13 | 29 |
| ... explained | 93.0% | 95.7% (9 better, 0 worse) |
| 26 at 60 fps: to solved | 22 | 26 |
| ... explained | 94.4% | 96.3% (8 better, 0 worse) |

(Better or worse: by over 1 point.) The pictures explained are those the solves were healed from, so this says that
the answers fit, not that they are right. Two solves stay under 90% (`154219` 85%, `154408`): their answers are
probably wrong in part. None is verified; 7 of the 55 are 50% sure or more. Healing took 88 s (median, at most 226 s,
three at a time), reading the video again 14-40 s.

Which part does it: one healing of each of the 29 solves at 30 fps, from the video's moves, with only the stickers changed:

| Healing is given | Solved |
|---|---|
| 0.3.3's stickers | 7 |
| every side through the pose, only where the move model hears nothing (`calm`) | 22 |
| the top alone, in every still picture | 27 |
| every side, in every still picture | 28 |

A wrong scramble never heals: 30 attempts on 15 solves with another solve's scramble, none solved (with the
prototype of this).

## What is not solved

- **"Solved" is not "right".** Healed moves still differ from what was done here and there, and may be
  spelled otherwise (`U2 Dw'` for `U y`). No real solve has moves known for certain to check against.
- **Confidence is low**, though the answers explain most of the video: it was calibrated on fewer,
  poorer checkpoints. It needs fitting again (`scripts/heal_solve.py --fit`) before it can be trusted
  or a real solve verified.
- **The move model** has never been trained on a camera at an angle. That is the next larger step.
