// How a solve is reconstructed ("healing" in the code and the app): a cube solves while the moves
// the camera read are put right beside it. It is a real solve, played at the speed it was done.
// The page itself holds the last picture (the healed moves and the solved cube), so it reads the
// same without this file or without motion.

// ---- the solve ---------------------------------------------------------------------------------
// MOVES: [as read, healed]. null as read: a move that was missed; null healed: one never made.
// TIMES: when each healed move began, in seconds. Facelets are in Kociemba's order, U R F D L B.

const MOVES = [
  ['U', 'U'], ['L', 'L2'], ["F'", "F'"], ["R'", "R'"], ['F', 'F'], ["R'", "R'"], ["U'", "U'"],
  ['U2', 'U2'], ['R', 'R'], ['U2', 'U2'], ["R'", "R'"], ['U', 'U'], ['R', 'R'], ['U', null],
  ["L'", "L'"], ["U'", "U'"], ['L', 'L'], ['U2', 'U2'], ['R', 'R'], ['U', 'U'], ["R'", "R'"],
  ['U', 'U'], ["L'", "L'"], ['U2', 'U2'], ['L', 'L'], ['U2', "U'"], [null, "y'"], ['R', 'R'],
  ['U', 'U'], ["R'", "R'"], ['U', 'U'], ['U', 'U'], ["L'", "L'"], ['U2', 'U'], ['L', 'L'],
  ['U2', 'U2'], ["Rw'", "L'"], ['U2', 'U'], ['L', 'L'], ['U', 'U'], ['Fw', 'Fw'], ['R', 'R'],
  ['U', 'U'], ["R'", "R'"], ["U'", "U'"], ['R', 'R'], ['U', 'U'], ["R'", "R'"], ["U'", "U'"],
  ["Fw'", "Fw'"], ['U', 'U'],
];
const TIMES = [
  0.0, 0.2, 0.744, 0.9, 1.028, 2.662, 2.772, 3.044, 3.244, 3.299, 3.572, 3.644, 3.728, 4.562,
  4.962, 5.044, 5.244, 5.411, 5.543, 5.644, 6.099, 6.228, 6.312, 6.474, 6.572, 6.739, 6.963,
  7.062, 7.144, 7.745, 8.328, 8.662, 8.812, 8.943, 9.112, 9.343, 9.462, 9.612, 10.043, 10.612,
  10.828, 10.928, 10.999, 11.11, 11.21, 11.299, 11.399, 11.472, 11.6, 12.21,
];
const START = 'FFBDDRLUDBFLBLRRLFURLBFDRUBBLUFUBDULULFLRRRDDUURDBFDBF';
const END = 12.27;
const STEPS = [0, 5, 13, 20, 29, 38, 49]; // healed moves before each step: cross, four pairs, OLL, PLL

const INTRO = 1100; // ms: the moves as read, before the first turn
const MARK = 380; // a wrong move is marked before it is put right
const GONE = 420; // a move never made is struck out
const REST = 3600; // the solved cube stays
const FADE = 420; // and fades out before it starts over

// ---- the cube ------------------------------------------------------------------------------------
// x right, y up, z to the front; pieces at -1, 0, 1.

const COLOURS = { U: '#ffffff', R: '#c3202f', F: '#12a150', D: '#ffd21e', L: '#ff6a13', B: '#1257d0' };
const NORMAL = { U: [0, 1, 0], R: [1, 0, 0], F: [0, 0, 1], D: [0, -1, 0], L: [-1, 0, 0], B: [0, 0, -1] };
const SPOT = {
  U: (a, b) => [a, 1, -b],
  R: (a, b) => [1, b, -a],
  F: (a, b) => [a, b, 1],
  D: (a, b) => [a, -1, b],
  L: (a, b) => [-1, b, a],
  B: (a, b) => [-a, b, -1],
};
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

/** v turned about the unit axis k by an angle, right-handed. */
function spin(v, k, angle) {
  if (!angle) return v;
  const c = Math.cos(angle), s = Math.sin(angle), d = dot(k, v) * (1 - c);
  return [
    v[0] * c + (k[1] * v[2] - k[2] * v[1]) * s + k[0] * d,
    v[1] * c + (k[2] * v[0] - k[0] * v[2]) * s + k[1] * d,
    v[2] * c + (k[0] * v[1] - k[1] * v[0]) * s + k[2] * d,
  ];
}

const STICKERS = [...'URFDLB'].flatMap((f) => Array.from({ length: 9 }, (_, i) => (
  { at: SPOT[f]((i % 3) - 1, 1 - Math.floor(i / 3)), normal: NORMAL[f] })));
const INDEX = new Map(STICKERS.map((s, i) => [`${s.at}|${s.normal}`, i]));

function parse(move) {
  const base = move.replace(/['2]/, '');
  return {
    axis: NORMAL[{ x: 'R', y: 'U', z: 'F' }[base] || base[0]],
    layers: 'xyz'.includes(base) ? [-1, 0, 1] : base.endsWith('w') ? [0, 1] : [1],
    angle: (move.endsWith("'") ? 1 : move.endsWith('2') ? -2 : -1) * Math.PI / 2, // clockwise is negative
  };
}

function turned(state, { axis, layers, angle }) {
  const out = [...state], whole = (v) => v.map((x) => Math.round(x) || 0); // || 0: no -0
  STICKERS.forEach((s, i) => {
    if (!layers.includes(dot(s.at, axis))) return;
    out[INDEX.get(`${whole(spin(s.at, axis, angle))}|${whole(spin(s.normal, axis, angle))}`)] = state[i];
  });
  return out.join('');
}

// Seen from the corner between the top, front and right faces.
const project = (v) => `${((v[0] - v[2]) * 86.6).toFixed(1)},${((v[0] + v[2]) * 50 - v[1] * 100).toFixed(1)}`;
const AXES = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
const square = (c, u, v, a, b) => [[1, 1], [1, -1], [-1, -1], [-1, 1]]
  .map(([x, y]) => c.map((q, i) => q + u[i] * a * x + v[i] * b * y));

/** The polygons of the cube, back to front, with a move done in part (0 to 1). */
export function draw(state, move, part) {
  const axis = move ? move.axis : NORMAL.U, along = axis.map(Math.abs), sign = dot(axis, along), out = [];
  for (const slice of [-1, 0, 1]) { // along the axis, the far one first: they never overlap wrongly
    const angle = move && move.layers.includes(slice * sign) ? move.angle * part : 0;
    const seen = (n) => spin(n, axis, angle).reduce((a, b) => a + b) > 1e-6;
    const put = (corners, fill, width) => out.push({ points: corners.map((v) => project(spin(v, axis, angle))).join(' '), fill, width });
    for (const n of Object.values(NORMAL)) { // the black plastic, also where the cube opens
      if (!seen(n)) continue;
      const cap = dot(n, along) !== 0, [u, v] = AXES.filter((a) => !dot(a, n));
      const half = (a) => (!cap && dot(a, along) ? 0.5 : 1.5);
      put(square(along.map((x, i) => x * slice + n[i] * (cap ? 0.5 : 1.5)), u, v, half(u), half(v)), '#101010', 14);
    }
    STICKERS.forEach((s, i) => {
      if (dot(s.at, along) !== slice || !seen(s.normal)) return;
      const [u, v] = AXES.filter((a) => !dot(a, s.normal));
      put(square(s.at.map((x, k) => x + s.normal[k] * 0.5), u, v, 0.4, 0.4), COLOURS[state[i]], 9);
    });
  }
  return out;
}

// ---- what happens when ---------------------------------------------------------------------------

/** For every move: when it is looked at (from), put right (fix), turned (turn, ms) and over (to). */
export const PLAN = (() => {
  let at = INTRO, state = START, n = 0;
  const steps = MOVES.map(([read, healed]) => {
    const step = { from: at, before: state, clock: TIMES[n], next: TIMES[n], move: null, kind: '' };
    step.row = STEPS.findLastIndex((first) => n >= first);
    if (read !== healed) step.kind = read === null ? 'added' : healed === null ? 'removed' : 'changed';
    if (step.kind && read !== null) at += MARK;
    step.fix = at;
    if (healed === null) at += GONE;
    else {
      const gap = Math.max(60, ((TIMES[n + 1] ?? END) - TIMES[n]) * 1000);
      step.move = parse(healed);
      step.turn = at;
      step.ms = Math.min(300, Math.max(120, gap * 0.9)); // the fastest turns are slowed to be seen
      state = turned(state, step.move);
      n += 1;
      step.next = TIMES[n] ?? END;
      at += Math.min(900, Math.max(step.ms + 10, gap)) + (step.kind ? 160 : 0); // long pauses are cut
    }
    step.to = at;
    return step;
  });
  return { steps, solved: at, end: at + REST + FADE, state };
})();

// ---- the page --------------------------------------------------------------------------------------

function start() {
  const $ = (id) => document.getElementById(id);
  const box = $('heal'), svg = $('heal-cube'), button = $('heal-button');
  const still = window.matchMedia('(prefers-reduced-motion: reduce)');
  const rows = [...box.querySelectorAll('.step')], tiles = [...box.querySelectorAll('.move')];
  let time = PLAN.solved, before = null, frame = 0, inView = false;
  let paused = still.matches;

  const set = (el, name) => { if (el.className !== name) el.className = name; }; // only what changed
  const say = (el, text) => { if (el.textContent !== text) el.textContent = text; };

  function show(t) {
    const done = t >= PLAN.solved, now = done ? MOVES.length : t < INTRO ? -1 : PLAN.steps.findIndex((s) => t < s.to);
    const step = PLAN.steps[now], count = { changed: 0, added: 0, removed: 0 };
    MOVES.forEach(([read, healed], k) => {
      const { kind, fix } = PLAN.steps[k], fixed = kind && t >= fix;
      if (fixed) count[kind] += 1;
      tiles[k].hidden = read === null && !fixed;
      say(tiles[k], (fixed && healed) || read || healed);
      const where = k < now ? ' past' : k > now ? '' : kind && !fixed ? ' wrong' : kind === 'removed' ? '' : ' now';
      set(tiles[k], `move${where}${fixed ? ` ${kind}` : ''}`);
    });
    rows.forEach((row, k) => set(row, step && step.row === k ? 'step on' : 'step'));
    for (const kind of Object.keys(count)) say($(`heal-${kind}`), String(count[kind]));
    say($('heal-title'), done ? 'Reconstruction' : count.changed ? 'Reconstructing' : 'Moves as first read');

    const ran = step && step.move ? Math.max(0, (t - step.turn) / (step.to - step.turn)) : 0;
    say($('heal-clock'), (done ? END : step ? step.clock + (step.next - step.clock) * ran : 0).toFixed(2));
    const part = step && step.move ? Math.min(1, Math.max(0, (t - step.turn) / step.ms)) : 0;
    const polygons = draw(done ? PLAN.state : step ? step.before : START, part ? step.move : null, part * part * (3 - 2 * part));
    while (svg.children.length < polygons.length) svg.append(document.createElementNS('http://www.w3.org/2000/svg', 'polygon'));
    while (svg.children.length > polygons.length) svg.lastChild.remove();
    polygons.forEach(({ points, fill, width }, i) => {
      const p = svg.children[i];
      p.setAttribute('points', points);
      p.setAttribute('fill', fill);
      p.setAttribute('stroke', fill);
      p.setAttribute('stroke-width', width);
    });
    box.classList.toggle('solved', done);
    box.classList.toggle('fade', t > PLAN.end - FADE);
  }

  function tick(now) {
    if (before !== null) time += Math.min(60, now - before); // a tab that was away goes on, no jump
    before = now;
    if (time >= PLAN.end) time = 0;
    show(time);
    frame = requestAnimationFrame(tick);
  }

  /** Runs only while it can be seen and is not paused. */
  function follow() {
    cancelAnimationFrame(frame);
    before = null;
    if (!paused && inView) frame = requestAnimationFrame(tick);
    button.classList.toggle('playing', !paused);
    button.setAttribute('aria-label', paused ? 'Play the animation' : 'Pause the animation');
  }

  button.addEventListener('click', () => {
    paused = !paused;
    if (!paused && time >= PLAN.solved) time = 0;
    follow();
  });
  still.addEventListener('change', () => {
    paused = still.matches;
    if (paused) show((time = PLAN.solved));
    follow();
  });
  new IntersectionObserver(([entry]) => {
    if (entry.isIntersecting && !inView && !paused && time >= PLAN.solved) time = 0;
    inView = entry.isIntersecting;
    follow();
  }, { threshold: 0.25 }).observe(box);
}

if (typeof document !== 'undefined') start();
