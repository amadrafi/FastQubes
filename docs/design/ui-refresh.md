# UI refresh: prototype

A prototype of a new look for the FastQubes page, asked for on 27 December 2026 ("snappy (with animations), liquid
glass renders, smooth transitions, feedback animations"). It is there to look at and decide on. The shipping page
(`web/src`) is unchanged; the prototype is `web/prototype`, on the branch `ui-refresh-prototype`.

```bash
cd web && npm ci
npm run prototype            # http://127.0.0.1:5210/, on fake data; no camera, engine or models
npm run prototype:window     # beside it: the same page in a WebKit window with Apple's own glass
npm run prototype:build && npm run prototype:preview   # the built page under the engine's CSP, port 5211
```

The purple tab at the right edge is the prototype's own: it brings up a new best, penalties and the ways a
reconstruction ends, and switches light and dark, glass and motion. `?welcome` shows the welcome screen.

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
  edge. It needs `useSystemAppearance`, a private setting of `WKPreferences`, set by the window; without it the page
  falls back by itself (`@supports`). Private means it can go away with a macOS update, and it would not pass the App
  Store; FastQubes is not sold there. Around moving children the material grows past its panel, so it sits on an
  empty layer of its own (`.glass::before`).

There is a third make, solid, for `prefers-reduced-transparency` and in Settings.

## What it is made of

| | Licence | Why |
|---|---|---|
| [Base UI](https://base-ui.com) 1.10.0 (`@base-ui/react`) | MIT | Dialogs, menus, selects, sliders, switches, tabs, toasts and tooltips without a look of their own: focus, keys and screen readers are done, the styling is ours. The only new package (with its own `@floating-ui`, MIT). |
| View Transitions, `linear()` springs, `@supports` | the browser's | Animation runs beside the page's script, not in it, and adds nothing to download. |
| Rolling digits, the light, the sliding thumbs | ours | A few lines each. |

Not taken: NumberFlow (MIT) writes a `<style>` element, which the engine's Content-Security-Policy forbids; a
JavaScript animation library, as the browser does all that is used here; fonts, as the Mac's own has the wide digits.

Size, minified (gzip), without the mock: the shipping page 316 KB (99 KB), the prototype 559 KB (about 181 KB). Base UI's parts are at most 307 KB (99 KB) of that. All of it comes from the Mac itself. CSS is
46 KB instead of 38.

## Measured

`web/prototype/window/measure.js`, 27 December 2026, M2 Pro, window 1320 x 828, built pages, the camera's MJPEG (960 px,
30 fps) moving behind the glass, one run each. The Mac was busy with other work (load average 26). "Core" is the page's
own process.

| | Running, fps | Longest gap | Core, running | Longest gap at the stop |
|---|---|---|---|---|
| Shipping page | 60.0 | 18 ms | 15% | 19 ms |
| Prototype, Apple's glass | 60.0 | 18 ms | 14% | 39 ms |
| Prototype, CSS glass | 60.0 | 18 ms | 14% | 64 ms, before the change below |
| Prototype, solid | 60.0 | 18 ms | 14% | 60 ms, before the change below |

The stop had a gap of 40-64 ms while the panels came back. They now come two frames later: over four stops the frame
that first shows the final time took 16-20 ms (shipping page 17-21 ms), and the longest frame after it 30-42 ms (18-25 ms).

**Not measured: what the glass costs the window server and the GPU.** The window was off-screen, and there macOS does not
draw the blur. That needs a visible window: `swift prototype/window/main.swift <address> prototype/window/measure.js visible`,
with Activity Monitor's GPU history beside it. Also not tried: a real camera and engine beside it, VoiceOver, an older macOS.

Text on glass, on the pictures taken with Apple's glass: main text 6.7:1 or more, second text 4.6:1 or more, the faintest
4.0:1 at worst, on the selected row in the dark, which has since got the second colour. Checked by eye at 760 x 528,
1000 x 640, 1320 x 828 and 1920 x 1080, light and dark, with reduced motion and solid panels.

## Two things that work differently

### One bar for a reconstruction

Read the video, work out the moves, check: one bar that never goes back, with the time left. Attempts are not shown. The
fake data already sends it so; the engine does not. It needs, in `ui/healer.py`:

- `Progress` for the whole job, not for each attempt: a share for reading, one for the first attempt, one for all that
  follow. Later attempts are "check" once there is an answer, so that the step never goes back either. As their number is
  not known (2 to 5), the last share should be filled by what is expected and never reach its end early.
- `HealQueue.snapshot`: `step` and `overall` from that; the page no longer reads `text`. Then `timer-app.md` and
  `tests/test_healer.py`.

### "Reconstructed", and moments to check

"Verified" and "unsure" are the engine's own test, and nothing a person can act on. People read:

- **Reconstructed**, and how many moves were found or corrected.
- With moments in doubt (`healing.verification.unsure`): **Check 3 moments**. Each repeats at half speed, video and cube
  side by side, with its moves large: "Is this what you did?" Yes (Y) or No (N). Then "Reconstructed and checked by you",
  or the moves said to be wrong stay marked.
- **Could not be reconstructed**, with Retry, when no answer was found or it was not kept.

The saved statuses stay. The answers are kept in the browser here; the engine would have to save them with the solve (say
`POST /api/solves/<id>/marks`), and could later heal again around moves known to be right or wrong. Not decided: whether a
poorly fitting answer looks different. The confidence score is being reworked, so no wording rests on a percentage.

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
page asks for too. A field for them in the solve's detail would spare that. The mock's cases are made up, so in the
prototype a case need not match the cube beside it.

## Moving the real page over

1. The engine's progress and the wording above, in the page as it looks today. Useful alone.
2. Colours, type and glass as tokens in `app.css`, with a solid fallback; light mode with an Appearance setting. The Tauri
   window is fixed to dark today (`native/app/src/main.rs`), and would set `useSystemAppearance`.
3. Base UI under dialogs, toasts, menus and Settings: `store.ts`, `actions.ts` and `keys.ts` stay as they are, which the
   prototype shows, as it runs on them unchanged.
4. The timer: the new layout, the light, the feedback. Measure on screen with camera and engine running before it ships.
5. The solve page, with stages and checking; the marks in the engine.
6. Analytics, then the old styles go.

`web/prototype/playback/` holds copies of `player.ts` and `solve-model.ts` from the branch `playback-inspection` (the
inspection on the timeline, the video from its start). Delete them once that is in `main`. The videos in the prototype
are drawn (`desk.ts`), not filmed.
