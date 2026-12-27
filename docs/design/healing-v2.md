# Healing v2: every timed solve, right and verified

Goal (owner, 19 December 2026): every solve tracked correctly from timer start to solved, close to
100% of solves, fully automatic. Decisions: the owner does nothing beyond solving normally (no
labelling, no confirming, no smart cube); one camera; healing may take any time, in a background
queue; it never asks. A cube with a twisted corner (a physically impossible state) may fail.

## Why healing fails today (14 real solves of 19 December, old app, seq_v4)

- Healing changed 22 to 39 of each ~60 moves: the reader gets about 35% wrong on real solves
  (about 21% on drills). Many repairs then reach solved; healing finds one at 14-57% sure.
- Mistakes are systematic: missed U (29) and R (20), mostly inside fast triggers; missed rotations
  (y 9, x 6); U2 read for U (12), R2 for R'; Rw' read as L' (from above they look alike).
- Colour sightings are plentiful (about 8 a second, never more than 1.3 s apart), but only the top
  face is read as stickers and the hold is often unsure (front hidden by the fingers).
- Timed solves (`scripts/cube_timer.py`) now save the attempt's 1080p video: the first, of 19
  December, could not be healed either.

## Plan

1. **Read again from the video** (`moves/offline.py`). After a solve, offline: every frame in the 8
   flips and quarter turns of the crop, probabilities averaged; colours of every visible sticker on
   every frame (top face and the visible side), not 12 a second; per-frame motion, for the still
   moments. Output: a `SolveTrace` with `source="video"`.
2. **Heal between checkpoints** (`moves/heal.py`). Still moments with clear colours are checkpoints:
   the state there must match every sticker seen. Between two checkpoints there are few moves, so
   the possibilities can be searched exhaustively; at OLL and PLL the top face identifies the case.
   The chain runs from the checked scramble to solved.
3. **Verify** (`heal.verify`). A heal is verified when it starts at the checked start state, ends
   solved, contradicts no checkpoint, and beats the best different explanation by a wide margin.
4. **Learn from verified solves** (self-training). Verified solves become training data for the
   reader (features and move tokens), so it learns real solves, not drills; with the better reader
   all solves are read and healed again. Repeat as solves accumulate.
5. **Queue** in the timer app: a solve goes read again -> healed -> verified / unsure / failed,
   one at a time, surviving restarts. Since 21 December only when asked for on its page (Heal,
   Retry, Heal again): a heal takes minutes and gigabytes.

## Truth without the owner

- Drills (`data/raw/20261216`): real video with known moves; `TEST` clips only for measuring.
- Verified real solves; every fifth (by time) is held out of training as the real test set.
- An independent audit: an agent checks a sample of healed solves against the video frames.

The measure that counts: share of real solves whose healed moves are exactly right (audit), and
share verified. Per-move accuracy on drills must not get worse.

## Contracts

- `Sighting.facelets` (`moves/hold.py`): (54, 6) log-probabilities of every sticker seen, in
  Kociemba order of the cube as held, NaN rows for stickers not seen. `up_logp` stays.
- `SolveTrace` (`analytics/trace.py`): `source` ("live" / "video"), `tta` (versions averaged),
  `motion` ((n,) per frame).
- `moves.offline.reread(record: SolveRecord, folder: Path, tta: int = 8) -> SolveTrace`: from
  `record.video` (in `folder`) and `record.video_start`; times on the record's clock. Saved by the
  queue as `<stem>.video.npz`; healing prefers it to the live trace when it covers the solve
  without a hole over 0.1 s (`healer.covers`): an encoder that fell behind keeps few frames.
- `moves.heal.heal(record, trace, settings=None) -> Healing | None` keeps its API; `Healing` adds
  `verified: bool` and `verification: dict` (checkpoints used, stickers checked, contradictions,
  margin to the runner-up). `moves.heal.verify(record, trace, moves) -> dict` the same check for
  any move list.
- Record status: `record.healing["status"]`: `verified`, `unsure` (healed but not verified),
  `failed` (no healing reaches solved), with `models`, `source` and healing's `version`, so a
  solve is re-healed when they change. `queued`, `reading`, `healing` live only in the queue
  (`ui/healer.py` `HealQueue`, `runs/solves/queue.json`), so a re-queued solve keeps showing its
  last result. The queue's worker (nice +10) is paused while an attempt is timed.
- Video frame times: `<stem>.frames.npy` (float64 capture time of each written frame; gaps are
  dropped frames), used by `reread` when present. `history.delete` removes `.npz`, `.mp4`,
  `.video.npz`, `.frames.npy`.
- Self-training: `scripts/self_train.py`; a model it approves gets `"approved"` in its json and
  the timer app switches to it (re-queueing everything).
- Training data from verified solves: `data/annotated/real_v<k>/<stem>.npz` in the format of
  `scripts/cache_turn_features.py` (x: features, y: camera-aligned tokens, times, test flag).

## v4: healing by CFOP stages (20 December 2026)

Why v2/v3 failed on real timed solves (the 6 of 20 December, frames checked by eye): the cross.
It is planned in inspection and done in one fast go; the reader heard about 3 of its 6-9 moves.
A gap could hold at most two missed moves and each cost about 8 nats, so no reading of the cross
was listed, the search lost the cube in the first second and every later checkpoint looked
misread. More search (a 5x beam) cannot fix that.

What v4 adds (`moves/heal.py` VERSION 4.0, `data/cfop.py`):

- **Stages offered whole.** For the best states with no cross yet: every cross within 3 turns of
  the fewest (`cfop.cross_solutions`, 4-edge depth-first search with a distance table, fewer
  extra turns when there would be over 100 000); for states between cross and last pair: every
  pair insert made of short triggers after a turn of the top, maybe after a y
  (`cfop.pair_solutions`, the simulator's grammar, one insert more from a turn that finds
  none). They come from the cube, not from what was heard. Each is aligned to the next 4 s
  (`_align_many`, up to `WIDE` = 4 missed moves per gap) and the best `stage_keep` kept, ranked
  by reading plus `shown_weight` times how well their end state shows the clearest checkpoint
  in reach (`_shown`).
- **The rest of an offered sequence** is offered again from the state its first moves lead to
  (`_remember`, `_continue`), so a stage split over stretches is searched whole whatever rank
  its path has (OLL and PLL too).
- **The cross is judged at its end.** From the first move to the first real pause (still for
  `pause_still` s), checkpoints are dropped (few sightings, often mid-move) and the reading is
  trusted less (`cross_temper`, `cross_miss`); at real pauses a state without its cross costs
  `no_cross` nats.
- **Tilts** (`tilts`): the top colour seen changes and comes back within `tilt` s with no layer
  turn heard; their sightings are dropped and x/z heard in them made unlikely.
- **Mis-scrambles** (`mended_start`): when the colours seen before the first move contradict the
  scrambled state (the start check said mismatch, started anyway), the scramble with one move
  done otherwise (or two moves left out or turned another amount) that shows them is the start;
  `verification["mended"]` and the note say what was done otherwise.
- **The best solved pass is kept**: a wider pass can lose what a narrower one found.
- **Memory**: the beams pruned as they go (`_best_of`, `_match_chunks`): a heal took 5.5-7.7 GB
  at its peak, now about 2 GB, with the same answers.

## v4.1: what real solves do that the simulator did not (20 December 2026)

v4 healed 13 of the 30 solves of the night of 19 December to solved (none verified) and 27 of
30 simulated solves. The gap was the simulator: it solves, misses moves and is seen the way v4
expects. What the real solves showed, and what changed (`moves/heal.py`, `data/cfop.py`,
`ui/healer.py`):

- **The cross is judged at the first pause a cross explains**, not the first pause: people stop
  mid-cross to look (8 of the 30 did, after 1-3 moves). The candidates are still moments of at
  least `cross_still` (0.15 s; a solver who goes straight on to the first pair stops for less than
  other pauses) with `cross_facelets` stickers, late enough for the fewest turns at `cross_tps`.
  A cross within `cross_extra` of the fewest (up to `cross_most` of them), maybe with a turn of
  the top after it, must show their colours within `cross_fit`; the states that do are the only
  crosses offered from the start, and offered whole however little was heard (`cross_read`: they
  are lifted alike to at most that far below the best reading). The stretch up to that pause is
  one stretch (`_whole_cross`), its checkpoint counts for more (`cross_garbage`).
- **The cross colour comes from the cube** (`cross_colour`): the centre opposite the one on top
  through the middle of the solve. Two of the 30 were solved with a yellow cross; v4 offered
  white crosses only.
- **Looks** (`_looks`, part of `tilts`): the cube turned about the vertical to see a back slot
  and turned back. The top's stickers are seen turned a quarter, then exactly as before within
  `look` seconds, with nothing but turns of the top or the cube heard: those sightings are
  dropped and the turns heard made unlikely. 9 of the 36 real solves have some. The reader
  hears a tilt as turns of layers (R, L', Lw), which made v4 take it for a real change: now up to
  two heard in a tilt of at most `tilt` seconds are the tilt itself (made unlikely, not ruled
  out), and any number in a quick one whose top is seen exactly as before.
- **Layers the camera hardly sees.** On 19 real solves that healed, the healed moves against the
  heard ones: D was heard right 2 times in 29, B 0 in 7, y 0 in 37 (U, R, L, F: 70-79%). A missed
  move is now `hidden` (2) times likelier to be one of those than the drills said (`_missed`; 4
  lost a real solve that 1 and 2 heal),
  and the simulator can miss them as often (`cfop.HIDDEN`, `fake_trace(hidden=...)`): simulated
  solves then fail as real ones do, in the cross and in last layers with D turns.
- **Dark gaps** (`Settings.dark`): a gap of half a second or more without a trace (hands over the
  cube, a turn facing the solver) may hold up to `WIDE` (8) moves of an offered stage, each
  further one missed with `dark_second`. In a stretch with one, two pairs are offered one after
  the other (`_chained`, from the `chain_first` first inserts that fit best).
- **Pair inserts as people make them.** v4 offered a turn of the cube, then one or two short
  inserts. Of the 72 pair inserts of the healed real solves, 20 were of that form; people also
  turn the cube (y, or the bottom two layers, Dw) between the two inserts of a pair
  (`cfop.BETWEEN`), which brings it to 47. The rest are mostly three inserts or wide-move inserts.
- **Videos with a hole.** An encoder that fell behind for a moment left 6 of the 30 videos with a
  hole of 0.3-0.6 s, and the whole video's better reading was thrown away for the live one. The
  hole is now filled from the live trace (`healer.patched`, at most a quarter of the solve), and
  a solve that does not heal so is healed again from the live trace alone (`heal_stage`): of the
  6, the filled video healed one the live trace did not, the live trace two the filled video
  did not.

What did not help: 4 times the beam and stage offers for 10 states (two real failures still
failed, at 3-4 times the time), and starting from every scramble with one or two moves done
otherwise that still shows what inspection saw (no such start reached solved).

Results (VERSION 4.1, seed 1, errors 0.25, video sightings; real solves healed from their files
with the app's settings):

| | v4 + cross pause | now |
|---|---|---|
| real, night of 19 December (30) | 13 to solved | 14 to solved (+002201, +003002, -002623) |
| real, 20 December (6) | 6 | 6 |
| simulated (10) | 10, all exact | 10, all exact |
| simulated, D/B/y missed as on real solves (10) | 7, 6 exact (first changes, `hidden` 1) | 9, 8 exact |
| verified but wrong | 0 | 0 |

None verified. A heal takes about 2.5 min (was 2), at most 2.8 GB. Real solves that fail are
borderline: small changes of settings flip a few either way (002623 heals with `hidden` 1 or 4,
not 2), so the evidence there is thin. What the reader does not hear (D, B, whole-cube turns, a
tilt heard as turns of layers) is now the largest cause; healing cannot always make up for it.

## Healing on request, retries, stopping (21 December 2026)

The timer app no longer queues solves itself: a heal takes minutes and ~2-3 GB, so it runs when
asked for on the solve's page (Heal; Retry after `failed` or `unsure`; Heal again when healed with older
models; Stop / Cancel). `queue.json` is version 2 (asked-for solves only; a version 1 file is
dropped). Deleting a solve, marking it DNF or Stop kills its worker process at once (SIGKILL,
also while stopped for an attempt); the next solve starts in a new worker.

Measured on the 16 real solves that 4.1 does not heal from their videos: the live reading heals
6 (000218, 001847, 002030, 002820, 003547, 003637), healing 4.0's assumptions (`hidden` 1, no
chained pairs, no dark gaps, no cross colour from the cube, no looks) 1 (002623, from the live
trace after the patched video failed), 7 in all, every one unsure. The live reading took
70-290 s a solve, 4.0's assumptions 90-720 s. So every heal whose video does not reach solved is
healed again from the live reading (`heal_stage`; before, only videos with holes were), about 6
more of the 30 of 19 December, at 1-5 min more for those that fail. The same healing of the same
trace gives the same answer, so a Retry heals as usual (newer code, models or learned algorithms
may change it) and then tries `ui.healer.RETRIES`: healing 4.0's assumptions, video then live. A Retry of an `unsure` solve
makes every attempt until one is verified (since 28 December 2026 all attempts fill one progress bar), else keeps the most confident (the usual healing when
none beats it).

## v4.2: every sticker the video shows (27 December 2026)

A video read again gives the stickers of every face in view, through the cube's fitted pose, wherever the picture is still
(`moves/stickers.py`, `trace.stickers == "pose"`); healing uses them all, on every side. Its search and weights are those
of 4.1, and older traces heal as before. `Settings.calm` goes back to sightings where the reader heard nothing.
`heal.explained` says how much of the video's still pictures an answer accounts for, and `heal_stage` keeps the answer that
explains most, trying 4.0's assumptions and calm pictures too when that is under 97%. All 55 real solves of 26 and 27
December reach solved (4.1: 35), none verified: the calibration of confidence is still that of 4.1's sparser checkpoints.
Why, and the numbers: `docs/design/sticker-pose.md`.
