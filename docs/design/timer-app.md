# Timer app: design and contract

The cube timer the owner asked for on 19 December 2026: a csTimer-like timer with scrambles,
inspection and sessions, whose solves are also tracked by the camera (moves, healing, replay).
This file is the contract between the parts; change it first when an interface changes.

## What the owner decided

| Question | Decision |
|---|---|
| App type | A Mac app (since 0.2.0; a browser page before): `native/app` (Tauri) shows the page in a window and runs the engine, Python with camera, models, healing and a local web server. The old OpenCV app (`scripts/cube_app.py`) stays for clip tests. |
| Start state | A setting: `scramble` (default): taken from the generated scramble, checked against the top face the camera reads; a scan is asked for only when it does not match. `scan`: scan all six faces every solve, warn if the scan differs from the scramble. |
| Video | Every solve saved at full 1080p, H.264, kept until the solve is deleted. |
| Stopping | Space bar (any key), as csTimer. |
| Steps | CFOP stages: cross, F2L pairs 1-4, OLL, PLL; time, moves and TPS per stage; bands on the timeline. |
| Timer features | Averages (best, mean, ao5, ao12, ao50, ao100), penalties (+2, DNF), delete solves, sessions. |
| Inspection | Setting on/off (default off). When on: WCA penalties (+2 after 15 s, DNF after 17 s), spoken alerts at 8 and 12 s, big countdown. |
| Scrambles | WCA random-state, a flat picture of the scrambled cube, next / previous. |
| During a solve | Setting: `camera` (live camera + timer + live moves, default), `timer` (only the running time), `small_camera` (big timer, small camera in a corner). |
| Hold time | Setting, default 0.3 s. |
| Input | Mouse for everything, and keyboard shortcuts kept. |

## Processes and threads

The engine is one Python process. In a checkout `scripts/cube_timer.py --camera "Link 2C"` runs it
and opens the browser at `http://127.0.0.1:8765/`. The Mac app runs it with `--app`: on any free
port, told on a line `page <address>`; the app's window then opens that address. The engine ends
when its standard input is closed, so it never outlives the app. The page has no access to the app:
it asks by opening `fastqubes:import`, `fastqubes:restart` or `fastqubes:log`, says how it looks with
`fastqubes:look-<chosen>-<shown>` (`look-system-dark`; the window's own top follows), and hears from the
menu as page events (`fastqubes:settings`, `fastqubes:shortcuts`, `fastqubes:import` with a folder).

The app's View menu shows the page larger or smaller, as a browser does: Cmd + and Cmd - from 75% to
250%, Cmd 0 for the usual size (`native/app/src/zoom.rs`). Everything grows, not only the text, and
stays sharp. The size is kept in the app's settings folder. The page is laid out for the room that is
left, so at large sizes in a small window it takes its narrow form. Cmd = counts as Cmd +: a menu item has
one shortcut, so a script the app puts into the page asks for it (`fastqubes:zoom-in`). In a browser
the same keys are the browser's own.

Threads and processes of the engine:

- capture thread: every camera frame (1080p60) into a queue (as `ui/live.py`);
- analysis thread: `TimerApp.update(frame, t)` for every frame, in order;
- video thread: frames of the current attempt to `cv2.VideoWriter` (`CAP_FFMPEG`, fourcc `avc1`:
  H.264 that browsers play, hardware encoder, 5.2 ms a 1080p frame) at 20 Mbit/s (OpenCV's
  default is 63 Mbit/s), about 50 MB per 20 s;
- HTTP server threads (`http.server.ThreadingHTTPServer`, standard library only: no web framework
  is installed and none is to be);
- healing in a spawned process (`ui/healer.py`, as now).

Times are the capture clock (frame timestamps, `time.monotonic()` based) everywhere in Python.
The official solve time is measured in Python between the release that starts the timer and the
key press that stops it, on `time.monotonic()` when the key event arrives (localhost: ~1 ms).

## Timer rules (`mlcube/web/timer.py`, pure, no I/O)

Phases: `idle`, `inspecting`, `holding`, `ready`, `running`, `stopped`.

- Without inspection: press in `idle`/`stopped` -> `holding`; held for `hold_time` -> `ready`
  (the display turns green); release in `ready` -> `running` (timer starts at the release);
  release in `holding` -> back to where it was.
- With inspection: press + release in `idle`/`stopped` -> `inspecting` (countdown from 15 starts at
  the release). Press during inspection -> `holding` (inspection keeps counting); `ready` after
  `hold_time`; release in `ready` -> `running`. Inspection used is recorded. Starting after 15 s
  is +2, after 17 s DNF; when 17 s pass the attempt is still run and saved as DNF.
- `running`: any key press (or a click on the timer) -> `stopped`; the time is final.
- Escape: cancels `inspecting`/`holding`/`ready` back to `idle`; ignored while `running`; in
  `idle`/`stopped` it starts the start-state check (or scan) again.
- After a stop the phase stays `stopped` (the time stays on screen) until the next press; a scan
  asked for then shows through `check`, not the phase (`scanning` comes only from `idle`).
- Alerts at 8 and 12 s of inspection are spoken once each: clips made at start with the best English
  voice installed on the Mac (`web/voice.py`: `say.swift`, AVSpeechSynthesizer, which reaches the
  enhanced and Siri voices; cached in `~/Library/Caches/mlcube/voice`; `--voice` names another),
  played with Web Audio once a key or the mouse was pressed on the page. Without them the page
  falls back to `speechSynthesis`, whose Mac voices are old: Firefox's super-compact Samantha
  crackles.

## Start state

Faces are named by centre colour, Western scheme (`state/accumulator.py` `WESTERN`): U white,
R red, F green, D yellow, L orange, B blue. A scramble is applied in the WCA orientation (white
up, green front), so its state is `apply_sequence(SOLVED, scramble)` in that naming.

- `scramble` mode: in `idle` the facing tracker reads the top face. The check (`web/check.py`,
  `facing.top_fit`) compares it with the scramble state's top face in each of the 24 holds. `ok`
  when a hold fits clearly; `mismatch` when confident readings of one face on top keep fitting
  none for over 1.5 s (a side turn seen, or a one-colour top, starts it over, so scrambling does
  not trigger it; a failed face must fit 3 times running to clear): the page then asks for a scan
  (`scan` phase of the old app: `ScanAccumulator`), and the scanned state is that solve's start.
  The timer may be started unchecked; the record says so. Only the top face is read, so a wrong
  scramble that differs in the top or bottom layer turn, or in stickers not on top, is not caught.
  Measured on drills: right state `ok` in 113 of 119 still moments (median 0.2 s), one side turn
  off `mismatch` in 837 of 950 (median 1.6 s), 3 false `ok`.
- `scan` mode: each attempt starts with a scan; when done it is compared with the scramble
  (equal, or which pieces differ) and the scanned state is the start.

## Data

`runs/solves/` (git-ignored):

- `solve_<stamp>.json` (`SolveRecord`, format 3), `solve_<stamp>.npz` (`SolveTrace`),
  `solve_<stamp>.mp4` (video of the whole attempt, from inspection or hold start to stop);
- `sessions.json`: `{"current": id, "sessions": [{"id", "name", "created"}]}`; ids `s1`, `s2`, ...;
  `legacy` ("Before timer", records without a session) can be selected or deleted, not renamed;
  deleting the last session makes a new "Main";
- `settings.json`: the settings below.

`SolveRecord` fields added in format 3 (`analytics/solve.py`):

| Field | Meaning |
|---|---|
| `time` | official time in seconds (timer start to stop), without the penalty; None for tracked-only solves |
| `penalty` | `""`, `"+2"` or `"DNF"` |
| `scramble` | scramble text |
| `session` | session id; records without one belong to `legacy` ("Before timer") |
| `inspection` | seconds of inspection used, or None |
| `video_start` | capture time of the video's first frame (seek = t - video_start) |
| `start_check` | `{"mode": "scramble"/"scan", "status": "ok"/"mismatch"/"unchecked", "note": str}` |

`start`/`end` are the timer start and stop when timed. `video` is the file name next to the record.
A manual DNF sets `solved = False` (no healing; a healing under way or queued is ended); a DNF
from inspection keeps `solved`.

Settings (`settings.json`, defaults): `{"inspection": false, "hold_time": 0.3,
"start_mode": "scramble", "solve_display": "camera", "camera": null, "view": "overhead",
"video_gb": 0, "heal_mode": null, "theme": "system", "glass": true, "reduce_motion": false}`. `camera` is a name (null: the first one); `camera` and `view`
cannot be changed during a solve. `video_gb`: the oldest videos are deleted above it (0: all are kept; a newly
installed app starts with 5). `heal_mode`: `"auto"` queues every new solve for healing, `"manual"` only
what the person asks for; null: not asked yet, which works as manual, and the page shows its welcome
screen (`web/src/components/welcome.tsx`) in place of the app until its Continue has saved a choice.
`theme` (`system`, `light`, `dark`), `glass` (false: solid panels) and `reduce_motion` (true: always; false:
as the Mac says) are how the page looks (`web/src/look.ts`); the engine keeps them, as the page's port, and with it what a
browser would keep, changes with every start.
`live.camera_error` in the snapshot says why there is no picture.

## HTTP API

All JSON. Solve ids are the record file's stem (`solve_20261219_160501`).

| Method, path | Body / answer |
|---|---|
| `GET /` and `/static/...` | the page (`web/dist`, built from `web/`) |
| `GET /api/state` | the state snapshot (below) |
| `GET /api/events` | Server-sent events: `state` (snapshot, on change, at most 30 a second; at least every 2 s), `solves` (`{"session": id}` when the list or a solve changed: refetch) |
| `GET /camera.mjpg?page=<id>&stream=<n>` | MJPEG stream of the camera, 960 px wide, ~30 fps, cube box drawn. A page has one stream: a new one ends its last (WebKit keeps the stream of a removed image, and with its 6 connections to a server used up, no other request gets through). Without `page`: ends when its reader leaves |
| `POST /api/camera/stop` | `{"page", "stream"}` -> `{"ok": true}`: ends that stream, not a newer one of the page |
| `POST /api/input` | `{"action": "press" / "release" / "escape"}`: keyboard space or a mouse press on the timer |
| `POST /api/scramble` | `{"action": "next" / "prev"}` |
| `GET /api/settings`, `POST /api/settings` | the settings; POST takes any subset |
| `GET /api/sessions` | `{"current": id, "sessions": [{"id", "name", "count"}]}` |
| `POST /api/sessions` | `{"name"}` -> new session, made current |
| `POST /api/sessions/<id>` | `{"name"}` rename, or `{"current": true}` |
| `POST /api/import` | `{"folder": path}` -> `{"added", "already", "unreadable", "videos", "kept_all"}`: copies in the solves of another folder (`analytics/transfer.py`): nothing here is overwritten, the folder is not changed, sessions go by name; `kept_all`: `video_gb` was set to 0, as the videos would not have fitted |
| `GET /api/storage` | `{"folder": path, "bytes", "video_bytes"}`: where the solves are and the space their files take, of it the videos' |
| `POST /api/storage/open` | shows that folder in Finder (no body: no other folder can be asked for) -> `{"ok": true}` |
| `DELETE /api/sessions/<id>` | delete a session and its solves (the page confirms first) |
| `GET /api/solves?session=<id>` | `{"solves": [summary, ...] newest first, "stats": stats}` |
| `GET /api/solves/<id>` | detail (below) |
| `POST /api/solves/<id>` | `{"penalty": "" / "+2" / "DNF"}` |
| `POST /api/solves/<id>/heal` | `{"action": "start"}` (default; the page's Reconstruct, Retry, Reconstruct again) or `{"action": "stop"}` (Stop, Cancel) -> detail; 400 when it cannot be healed or healing is off |
| `POST /api/solves/<id>/marks` | `{"start", "mark": "right" / "wrong" / ""}`: what the person said of a moment in doubt (`doubts` below, by its `start`) -> detail; 400 when there is no such moment |
| `DELETE /api/solves/<id>` | delete record, trace, video and its place in the healing queue (a healing under way is ended) |
| `GET /api/analytics?session=<id>` | the analytics page's solves (below) |
| `GET /api/cube` | the cube model for the page's 3D cube (below) |
| `GET /api/voice` | `{"ready": true, "voice": name, "clips": {"8": url, "12": url}}`, or `{"ready": false}` (with `making` or `error`): the spoken alerts |
| `GET /api/cameras` | `{"cameras": [name], "name": the open one or null}`; empty for a clip |
| `GET /api/voice/<key>.wav` | an alert's clip (16-bit WAV) |
| `GET /video/<file>` | the video, with HTTP Range support (seeking needs it) |

Other web sites are kept out (`server.py` `Handler._guard`): 403 unless `Host` is this server's
(`127.0.0.1` or `localhost` with its port) and `Origin` / `Sec-Fetch-Site`, when sent, say the
request came from its own page; only the page itself may be opened by a link from elsewhere. A
body over 64 KiB is 413. Every answer has a Content-Security-Policy that runs only this server's
files, so the page can have no inline script or `style="..."` text.

State snapshot:

```json
{
  "phase": "idle | scanning | inspecting | holding | ready | running | stopped",
  "timer": {"elapsed": 12.345, "inspection": 4.2, "inspection_penalty": "", "result": null},
  "scramble": {"text": "R U2 ...", "state": "<54 facelets>", "can_prev": true},
  "check": {"mode": "scramble", "status": "waiting | ok | mismatch | scanning | unchecked",
            "note": "top face matches", "scan": null},
  "live": {"moves": ["R", "U'"], "tps": 6.1, "up": "yellow", "front": null,
           "fps": 60.0, "camera": "ok"},
  "last_solve": "solve_20261219_160501",
  "healing": ["solve_20261219_160501"],
  "settings": {"inspection": false, "hold_time": 0.3, "start_mode": "scramble",
               "solve_display": "camera"},
  "session": "s1"
}
```

Also sent: `live.dropped` (frames dropped), `live.ms` (stage times), `errors` (list of strings),
`check.scan.done`. `timer.inspection` counts seconds used, upwards. `timer.elapsed` is the time at
the moment the snapshot was made; the page runs its own clock from
there between snapshots and shows the final `timer.result` (`{"time", "penalty"}`) once stopped.
`check.scan`, while scanning: `{"facelets": [54 colour hex or null], "faces": {"U": 3, ...},
"message": "show the red face"}`.

**People read "Reconstruct" and "reconstruction"; the code, the API and the saved files say heal
and healing.** They are the same thing. New text on the page, in Settings, in notes the server
sends and on the landing page uses the first.

Healing (`docs/design/healing-v2.md`): `TimerApp(queue=HealQueue)`; the snapshot has `queue`
(`HealQueue.snapshot()`, null without healing); each summary has `status` (`queued`, `reading`,
`healing`, `verified`, `unsure`, `failed`; null: never healed).

A solve is healed when asked for (a heal takes minutes and ~2-3 GB): Reconstruct, at the top of the solve page and on a solve in the list under the pointer; Retry after `failed` or `unsure`, Reconstruct again when it was healed with older models (`heal_stale`). `healAction` (`web/src/format.ts`) says which, for both.
With `heal_mode` `"auto"` each new solve is queued as it is saved, except a DNF; older solves are not.
Asking queues it, first asked first; `queue.json` keeps what was asked across a restart (a
version 1 file, filled by the app itself, is not taken). A solve with a video is healed
twice, from the moves read again from it and from those read live, both with the colours the video
shows; when neither explains 97% of the video, in two more ways (`ui.healer.OTHERWISE`). The answer
that explains most of the video is kept. When none reaches solved it is
healed from the live reading alone. A Retry heals as usual and, when that fails again, tries
`ui.healer.RETRIES` in turn (healing 4.0's assumptions, video then live); the same healing of the
same trace gives the same answer. A Retry of an `unsure` solve (the page says Reconstruct again) makes
every attempt until one is verified, else keeps the most confident. However many attempts there are,
they fill one bar, which never goes back: each gets a share of what is left, by the attempts known to
come (`heal_stage`), and once there is an answer the step is `verifying`, "Check" on the page, and stays so. Stop / Cancel, a delete or a manual DNF take the solve out: its worker
process is killed at once (SIGKILL, even while stopped for an attempt) and the next solve starts
in a new one; nothing of it is written.

```json
"queue": {
  "length": 3,
  "current": "solve_20261219_160501",
  "stage": "reading",
  "paused": false,
  "progress": {"stage": "reading", "step": "reading", "stages": ["reading", "healing"],
               "fraction": 0.42, "overall": 0.21, "text": "frame 756 of 1800",
               "elapsed": 37.2, "left": 151},
  "queued": [{"id": "solve_20261219_160324", "position": 1, "wait": 151},
             {"id": "solve_20261217_130000", "position": 2, "wait": 391}]
}
```

- `length`: solves in the queue, the one worked on included; `current`, `stage` (`reading` /
  `healing`): the one worked on, null when nothing runs (paused before it started, or empty).
- `paused`: something waits and an attempt is under way (the worker is stopped meanwhile).
- `progress` (null when nothing runs): `stage`; `step` is `reading`, `healing` or `verifying`
  (the healing text starts with "verifying": there is an answer, and it is checked or a better one
  looked for; the step never goes back); `stages`: this solve's
  stages in this turn (`["healing"]` when its video has no reading to do); `fraction`: of the
  stage, from the worker (`moves.offline.reread` / `moves.heal.heal` `progress` callbacks,
  `ui.healer.Progress`: a few reports a second, never back); `overall`: of the solve, time spent
  over time spent and left, never back; `text`: the stage's own words ("frame 756 of 1800",
  "pass 2 of 3 · stretch 41 of 96", "verifying"), for the log and for looking into it: the page does
  not show them; `elapsed`: seconds worked on the solve (both
  stages, time stopped for attempts not counted); `left`: rough seconds to its end (the stage at
  its rate so far, blended with how long stages usually take: the median of the last 20, at first
  the records' `healing.seconds` or 120 s; plus a healing while reading).
- `queued`: the other solves in the order they will be worked on (first asked first),
  `position` 1 = next, `wait`: rough seconds until it starts.

`progress.elapsed`, `progress.left`, `progress.overall` and `queued[].wait` move with the clock: a
change in them alone sends no `state` event (`server.QUEUE_VOLATILE`); the worker's reports do.

Solve summary: `{"id", "when" (ISO), "session", "time", "penalty", "moves" (STM, best moves),
"tps" (STM over the official time),
"solved" (moves reach solved), "healed" (bool), "healing" (in progress), "video" (bool),
"can_heal" (healing is on and the solve can be healed), "heal_stale" (healed with other models than
the current ones)}`.

Stats: `{"count", "best", "worst", "mean", "ao5", "ao12", "ao50", "ao100", "best_ao5",
"best_ao12", "best_ao50", "best_ao100"}`, seconds or `"DNF"` or null. WCA rules: an average of n
drops the best and worst 5% rounded up (one each for ao5 and ao12); a DNF counts as the worst;
more DNFs than dropped makes the average DNF; +2 counts as time + 2. Mean is over non-DNF solves;
`count` includes DNFs; with only DNFs, best and worst are "DNF" and mean is null.

Solve detail: the summary plus `record` (`SolveRecord.to_dict()`), `held_state` (54 facelets as
held before the first move), `moves` (best moves: `[{"move", "start", "end"}]` relative to the
timer start), `read` (moves as read, same form), `changes` (healing's kept / changed / added /
removed list), `outcome` (`{"solved", "out_of_place"}`), `stages` (below), `stats`
(`SolveStats`: STM/ETM/HTM/QTM, TPS, pauses), `video` (URL or null), `video_offset` (seconds
from the video's start to the timer start), `video_frames` (when the video's frames were taken: `{"count",
"marks": [[frame, seconds from the timer start]]}`, straight lines between the marks, within 0.01 s; null
without `<stem>.frames.npy`), `scramble`, `start_check`, `heal_why_not` (why it cannot
be healed, or null), `doubts` (below).

Doubts (`analytics/doubts.py`; null unless the healed moves are shown): `{"moments": [{"start", "end", "first",
"last", "mark"}], "wide"}`. The stretches whose moves could also have been others
(`healing.verification.unsure`): those of at most 4 moves and 3 s are `moments`, which the page asks about one by
one beside the video ("Is this what you did?"), `first` to `last` being their moves and `mark` the answer (`"right"`,
`"wrong"`, null); `wide` is the share of the moves in longer ones. The answers are saved in the record as
`healing.marks` (`[{"start", "end", "mark"}]`, capture times) and go when the solve is healed again.

**`verified` and `unsure` are the engine's words**, for training and the queue. People read "Reconstructed" for both,
with the moments to check when there are any, and "Could not be reconstructed" when no answer was found or taken.

Stages (`analytics/cfop.py`, from the held start state and the best moves): `[{"name": "Cross" /
"F2L 1" .. "F2L 4" / "OLL" / "PLL", "start", "end", "moves", "tps", "recognition"}]`, times
relative to the timer start; `recognition` is the pause before the stage's first move; `range`
the stage's move indices. Each stage starts where the previous one ended (Cross at 0); tps is moves
over that whole span. Skips and pairs solved together are stages with 0 moves (`start == end`,
`tps` null). The final AUF is PLL's. Cross colour is found, not assumed. Absent (null) when the
moves do not reach solved.

The replay (`web/src/player.ts`, `solve-model.ts`) starts at the video's first frame, so with the inspection when the
solve had one; rewinding goes there too. The timeline shows the inspection as a section of its own before the
stages, at most 18% wide, and the cube's turns in it have their own row among the moves. The clock of the replay runs on every
frame drawn and keeps to the video, whose file plays evenly even where frames were dropped (0.5 s in the worst of 68
solves): `video_frames` puts its pictures back in time. Without a video it starts 0.25 s before the first move.

Analytics (`GET /api/analytics`): `{"session", "solves": [...], "cases": {"oll": {"21": picture},
"pll": {"T": picture}}}`: the session's timed solves, oldest first, `{"id", "when", "time",
"penalty", "status", "inspection", "can_heal", "ao5", "ao12", "parts"}`; `ao5` and `ao12` are the
averages ending at that solve (null, seconds or `"DNF"`). `parts` (`analytics/breakdown.py`) is
what the solve was made of, null when its moves do not reach solved: `{"stages": [{"start", "end",
"look", "moves"}] (seven, Cross to PLL), "pauses": [[start, end]], "oll", "pll", "cross_best",
"rotations"}`, seconds from the timer start. `look` is the stage's recognition, null for a stage
without moves. A pause is over 0.3 s of the solve with no turn under way, whatever order healing
left the moves in. `oll` ("1" to "57") and `pll` ("Aa" to "Z") are the cases, read off the cube at
the end of F2L and of OLL, `"skip"` when there was none; `cross_best` is the fewest face turns the
cross needed. A picture is the case from above, letters for colours: `{"U": 9, "B", "L", "R", "F":
3 each}`, `.` where OLL does not care. The server sends single solves; the page averages the ones
picked (`web/src/analytics.ts`): last 12, 25, 50 ... or all.

Cube model (`GET /api/cube`): `{"faces": "URFDLB", "colours": {"U": "#ffffff", ...},
"positions": [[x, y, z] x 54], "normals": [[x, y, z] x 54], "moves": {"R": {"axis": [1, 0, 0],
"layers": [1], "perm": [54 ints]}, ...}}` for every base in `state/cube.py` `_MOVE_AXES`
(faces, wide, slices, rotations). `perm` is `move_permutation(base)` (`new[perm[i]] = old[i]`
for one clockwise quarter turn); positions and normals are `_POS` and `_NRM` (x right, y up,
z front, piece units). A clockwise quarter turn is -90 degrees about `axis`.

## Who builds what

| Part | Files |
|---|---|
| Web page | `web/` (React + TypeScript: `src/store.ts` state, `actions.ts` requests, `keys.ts` input, `clock.ts` the timer's text, `solve-model.ts` and `player.ts` the replay, `analytics.ts` the analytics page's averages, `look.ts` and `light.ts` its look, `moments.ts` what gets a reaction, `components/` on Base UI; `mock/` for `?mock`) |
| Mac app | `native/app` (window, menu, engine), `packaging/macos/build_app.sh` |
| Server and timer | `src/mlcube/web/` (`server.py`, `timer.py`, `controller.py`, `recorder.py`, `settings.py`), `scripts/cube_timer.py` |
| Scrambles, stats, sessions, CFOP stages, what solves are made of | `src/mlcube/analytics/scramble.py`, `stats.py`, `cfop.py`, `breakdown.py`, sessions in `analytics/history.py` |
| Contract, record format, integration, docs | lead |
