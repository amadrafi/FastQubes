# How the page looks

The look of the FastQubes page (`web/`), asked for on 27 December 2026 ("snappy (with animations), liquid glass
renders, smooth transitions, feedback animations"), first made as a prototype, then moved over. What the page asks of the
engine is in `timer-app.md`.

```bash
cd web && npm run dev        # http://127.0.0.1:5173/static/?mock: fake data; &theme=light, &glass=solid, &still, &welcome, &ends=failed
npm run window               # beside it: the same page in a WebKit window with Apple's own glass, as the app has it
```

| | |
|---|---|
| ![Timer](img/ui-refresh-idle-dark.jpg) | ![Ready](img/ui-refresh-ready.jpg) |
| ![Running](img/ui-refresh-running.jpg) | ![New best](img/ui-refresh-new-best.jpg) |
| ![Reconstructing](img/ui-refresh-reconstructing-light.jpg) | ![Checking moments](img/ui-refresh-check-moves.jpg) |
| ![Settings](img/ui-refresh-settings-light.jpg) | ![Stages of a solve](img/ui-refresh-stages.jpg) |
| ![Analytics](img/ui-refresh-analytics.jpg) | |

## The idea

- **The room is lit by the cube.** Behind everything is the scramble's top face, as large as the window and out of
  focus. It gives the glass something to bend and speaks to the corner of the eye: red while holding, green when
  ready, out during the solve, a yellow wave for a new best. On a solve's page it is the top face of the replay.
- **The time never moves.** It stands in one place and size through idle, holding, inspection, running and stopped;
  what is around it comes and goes. No animation touches it, and after a stop everything else waits two frames.
- **Every colour is a sticker's and means one thing**: red hold and DNF, green go and done, yellow best, orange +2 and
  trouble, blue a reconstruction at work. All else is ink on glass.

| Moment | What answers |
|---|---|
| Hold, ready | the light and the time turn red, then green; a bar fills for exactly the hold time |
| Start | the panels leave, the camera card grows to the window, the time gets a slab of glass |
| Stop | the time, then the panels, the new row, averages whose digits roll |
| New best | a yellow wave through the light, "New best" and by how much |
| +2, DNF | the switch slides and takes the colour; averages and "New best" follow |
| To a solve and back | the time travels from its row, or from the timer, into the page's title |
| Reconstruct ends | the found moves drop into place one after another; elsewhere, a toast with Open |

## Glass: what WebKit can show

Tried in a WKWebView, the engine of the Tauri window (macOS 27.2.1, Safari 27.2):

- `backdrop-filter: url(#...)` (SVG refraction): `CSS.supports` says yes, but the **whole filter is dropped**, a
  `blur()` in the same list included. It must never be in the list.
- `backdrop-filter: blur() saturate()`: works. With a tint and a drawn rim this is the look in any browser.
- `-apple-visual-effect: -apple-system-glass-material`: Apple's own Liquid Glass, which does bend what is behind its
  edge. It needs `useSystemAppearance`, a private setting of `WKPreferences`, set by the window (`native/app/src/glass.rs`);
  without it the page falls back by itself (`@supports`). Private means it can go away with a macOS update, and it would not pass the App
  Store; FastQubes is not sold there. Around moving children the material grows past its panel, so it sits on an
  empty layer of its own (`.glass::before`).

There is a third make, solid, for `prefers-reduced-transparency` and in Settings.

What View Transitions take needs a size of its own: `.main` had none, as all in it is `position: fixed`, and the page was
empty on the way from one screen to another.

## Shown larger

⌘+ in the Mac app (`native/app/src/zoom.rs`) leaves the page less room: 880 x 552 of its pixels at 150% in the usual window,
304 x 211 at 250% in the least one. Under 640 px Settings has its subjects as icons on top and headers wrap; under 420 px of
height the camera's card goes and the time stays. The time's size is worked out in `web/src/time-size.ts`: when the page is
zoomed, WebKit takes a font size in `vw`, `vh` or `cqw` from the window as it is without the zoom, so the time was drawn 1.5
times too large at 150% and lay over "New best" and the hint. No font size may be in those units. Checked on fake data at 75%,
100%, 150% and 250%, windows of 1320 x 828 and 760 x 528; in the app's window Apple's glass stays on through the steps.

## What it is made of

| | Licence | Why |
|---|---|---|
| [Base UI](https://base-ui.com) 1.10.0 (`@base-ui/react`) | MIT | Dialogs, menus, selects, sliders, switches, tabs, toasts and tooltips without a look of their own: focus, keys and screen readers are done, the styling is ours. The only new package (with its own `@floating-ui`, MIT). |
| View Transitions, `linear()` springs, `@supports` | the browser's | Animation runs beside the page's script, not in it, and adds nothing to download. |
| Rolling digits, the light, the sliding thumbs | ours | A few lines each. |

Not taken: NumberFlow (MIT) writes a `<style>` element, which the engine's Content-Security-Policy forbids; a
JavaScript animation library, as the browser does all that is used here; fonts, as the Mac's own has the wide digits.

Size, minified (gzip), without the mock: 552 KB (181 KB), before 316 KB (99 KB). Base UI's parts are at most 307 KB (99 KB) of that. All of it comes from the Mac itself. CSS is
46 KB instead of 38.

## Measured

`web/window/measure.js`, 27 December 2026, on the prototype, M2 Pro, window 1320 x 828, built pages, the camera's MJPEG (960 px,
30 fps) moving behind the glass, one run each. The Mac was busy with other work (load average 26). "Core" is the page's
own process.

| | Running, fps | Longest gap | Core, running | Longest gap at the stop |
|---|---|---|---|---|
| Page before (0.3.4) | 60.0 | 18 ms | 15% | 19 ms |
| New page, Apple's glass | 60.0 | 18 ms | 14% | 39 ms |
| New page, CSS glass | 60.0 | 18 ms | 14% | 64 ms, before the change below |
| New page, solid | 60.0 | 18 ms | 14% | 60 ms, before the change below |

The stop had a gap of 40-64 ms while the panels came back. They now come two frames later: over four stops the frame
that first shows the final time took 16-20 ms (before: 17-21 ms), and the longest frame after it 30-42 ms (18-25 ms).

With the engine running beside it (a 1080p60 clip as the camera, the detector and turn models at work; the finished page,
Apple's glass, load average 16): 59.6 fps while running, 99% of the frames within 18 ms, one of 60 ms; 23 ms at most at
the stop; the page's process 12% of a core.

**Not measured: what the glass costs the window server and the GPU.** The window was off-screen, and there macOS does not
draw the blur. That needs a visible window: `swift window/main.swift <address> window/measure.js visible`,
with Activity Monitor's GPU history beside it. Also not tried: a real camera, VoiceOver, an older macOS.

Text on glass, on the pictures taken with Apple's glass: main text 6.7:1 or more, second text 4.6:1 or more, the faintest
4.0:1 at worst, on the selected row in the dark, which has since got the second colour. Checked by eye at 760 x 528,
1000 x 640, 1320 x 828 and 1920 x 1080, light and dark, with reduced motion and solid panels.

## Reconstruction

- **One bar** in three steps: read the video, work out the moves, check. It never goes back, however many attempts the
  engine makes (before, each started the bar again). Tried on a real solve reconstructed again, the longest kind with seven
  attempts: the share grew through the 100 s that were watched, and the step went to "Check" after 36 s and stayed.
- **"Reconstructed"**, not "verified" or "not verified": those are the engine's own test, and nothing a person can act on.
- **Moments to check**: where the moves could also be others, the page asks "Is this what you did?" with the video at half
  speed, over and over, and the moves large. Yes (Y), No (N). The answers are saved with the solve.

Which moments: on the 22 solves of 27 December reconstructed by healing 4.2 there are 196 such stretches, the middle one 2
moves and 0.3 s long. Those of at most 4 moves and 3 s are asked about: 0 to 9 a solve. In a few solves most moves lie in
longer stretches; those say so ("In long stretches the camera saw too little ...") when it is over a third of the moves.
No wording rests on the confidence score, which is being reworked. The answers are not used yet: healing again around
moves known to be right or wrong would be the next step.

## Recognition and execution

Asked for on 27 December, for OLL and PLL on each solve. A solve's page has every stage with its recognition (the stop
before its first turn), its execution (the rest) and their sum; OLL and PLL also say which case it was and what they
usually take in the session. A click goes to that stage in the replay. The cross has no recognition: it follows the start.
Analytics tells the last layer the same way: the averages of OLL and PLL, and each case met, slowest first by
recognition, execution or total. The average is over the solves that had to do the step: skips are left out.

In every bar striped is hands still and solid is turning, as the inspection is on the timeline, so charts need no colours
of their own; the best solve is yellow, a DNF red. The times chart is also read with the arrow keys, and Enter opens the
solve.

All of it is in what the engine sends today: `stages` of a solve, and the cases from `GET /api/analytics`, which the solve's
page asks for too. The mock's cases are made up, so a case there need not match the cube beside it.

## Checked

The page's tests and the engine's; the page on fake data at 760 x 528 to 1920 x 1080, light, dark, solid and with reduced
motion; on this branch's engine with a clip as camera and copies of three real solves: a timed solve, replay with its video,
checking a moment (saved in the record), a reconstruction's progress; and the Tauri window: Apple's glass is on, and the
window follows light, dark and the Mac's setting. All off-screen on one Mac (M2 Pro, macOS 27.2.1).
