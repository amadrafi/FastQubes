// The cube timer page: rail (sessions, stats, solves), timer view, solve page, dialogs, keys.
// The server owns the timer (docs/design/timer-app.md "Timer rules"); this page sends key and
// mouse presses and draws the snapshots it gets back, running its own clock in between.

import { CubeModel, PALETTE } from './cube3d.js';
import { SolvePage } from './solve.js';
import {
  api, closeTopModal, confirmDialog, fmt, fmtNum, fmtResult, h, HEAL_STATES, icon, isTyping,
  modalOpen, openModal, passOf, pct, place, progressBar, progressRing, promptDialog, queueInfo,
  roughly, sentence, STEP_LABEL, toast,
} from './ui.js';

if (new URLSearchParams(location.search).has('mock')) await import('./mock.js');

const CAMERA_URL = window.MLCUBE_MOCK?.camera || '/camera.mjpg';
const $ = (id) => document.getElementById(id);

const S = {
  snap: null, // last state snapshot
  cube: null, // CubeModel
  sessions: { current: null, sessions: [] },
  solves: [],
  stats: null,
  page: null, // SolvePage while one is open
  route: { view: 'timer', id: null },
};

// ---- local clocks ---------------------------------------------------------------------------
// The server's elapsed times are taken at snapshot time; the page runs the clock from there.
// Anchors are performance.now() at which the clock read zero; they only move forward when the
// server says the page is behind, so the display never steps back.
const clock = { run: null, insp: null, spoke8: false, spoke12: false };

function syncClocks(snap) {
  const now = performance.now();
  const t = snap.timer || {};
  if (snap.phase === 'running' && typeof t.elapsed === 'number') {
    const anchor = now - t.elapsed * 1000;
    if (clock.run === null || anchor < clock.run || anchor - clock.run > 150) clock.run = anchor;
  } else clock.run = null;
  if (typeof t.inspection === 'number' && ['inspecting', 'holding', 'ready'].includes(snap.phase)) {
    const anchor = now - t.inspection * 1000;
    if (clock.insp === null || anchor < clock.insp || anchor - clock.insp > 150) clock.insp = anchor;
    if (t.inspection < 1) clock.spoke8 = clock.spoke12 = false;
  } else {
    clock.insp = null;
    clock.spoke8 = clock.spoke12 = false;
  }
}

// ---- spoken alerts --------------------------------------------------------------------------
// Clips the server made with the Mac's best voice (mlcube/web/voice.py), decoded once and played
// with Web Audio. Without them the browser speaks, with the voice it picks: on macOS that is an
// old one (Firefox's Samantha crackles).

const voice = { ctx: null, clips: null, loading: false, tried: -Infinity };

function wakeAudio() {
  // Browsers let a page make sound only once a key or the mouse was pressed on it.
  try {
    voice.ctx ||= new AudioContext();
    if (voice.ctx.state === 'suspended') voice.ctx.resume();
  } catch {
    return; // no Web Audio: the browser speaks
  }
  loadVoice();
}

async function loadVoice() {
  const now = performance.now();
  if (!voice.ctx || voice.clips || voice.loading || now - voice.tried < 5000) return;
  voice.loading = true;
  voice.tried = now;
  try {
    const info = await api('GET', '/api/voice');
    if (!info.ready) return; // being made, or cannot be: asked again on a later press
    const clips = {};
    for (const [key, url] of Object.entries(info.clips)) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: ${res.status}`);
      clips[key] = await voice.ctx.decodeAudioData(await res.arrayBuffer());
    }
    voice.clips = clips;
  } catch {
    /* the browser speaks instead */
  } finally {
    voice.loading = false;
  }
}

function alertAt(key, text) {
  const clip = voice.clips?.[key];
  if (clip && voice.ctx.state === 'running') {
    const src = voice.ctx.createBufferSource();
    src.buffer = clip;
    src.connect(voice.ctx.destination);
    src.start();
    return;
  }
  speak(text);
  loadVoice();
}

function speak(text) {
  try {
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.05;
    if (speechSynthesis.speaking) speechSynthesis.cancel();
    speechSynthesis.speak(u);
  } catch {
    /* no speech on this browser */
  }
}

// ---- input to the timer ---------------------------------------------------------------------

let pressOut = false; // a press was sent and its release not yet

function send(action) {
  if (action === 'press') pressOut = true;
  if (action === 'release' || action === 'escape') pressOut = false;
  api('POST', '/api/input', { action }).catch(() => toast('The timer server did not answer', 'bad'));
}

function phase() {
  return S.snap?.phase || 'idle';
}

function inFocus() {
  const p = phase();
  const insp = typeof S.snap?.timer?.inspection === 'number';
  return p === 'running' || p === 'inspecting' || (insp && (p === 'holding' || p === 'ready'));
}

// ---- snapshot -------------------------------------------------------------------------------

function onSnapshot(snap) {
  const prev = S.snap;
  S.snap = snap;
  syncClocks(snap);
  if (!prev || prev.session !== snap.session) loadSessions().then(loadSolves);
  if (!prev || prev.scramble?.text !== snap.scramble?.text || prev.scramble?.state !== snap.scramble?.state) renderScramble();
  renderPhase();
  renderCheck();
  renderLive();
  renderLastActions();
  renderHealing(prev);
}

function renderPhase() {
  const body = document.body;
  const p = phase();
  body.dataset.phase = p;
  body.dataset.display = S.snap?.settings?.solve_display || 'camera';
  body.classList.toggle('focus', S.route.view === 'timer' && inFocus());
  const idle = p === 'idle' || p === 'stopped';
  $('scr-prev').disabled = !idle || !S.snap?.scramble?.can_prev;
  $('scr-next').disabled = !idle;
}

function renderScramble() {
  const scr = S.snap?.scramble || {};
  $('scramble').textContent = scr.text || '';
  $('scramble').title = scr.text ? 'Scramble (WCA orientation: white top, green front)' : '';
  drawNet($('net'), scr.state);
}

// A flat net: U above F; L, F, R, B across; D below F (Kociemba order, faces row-major).
function drawNet(svg, state, colourOf = (c) => PALETTE[c]) {
  const size = 15, gap = 2, faceGap = 4;
  const step = size + gap, face = 3 * step - gap + faceGap;
  const at = { U: [1, 0], L: [0, 1], F: [1, 1], R: [2, 1], B: [3, 1], D: [1, 2] };
  const order = 'URFDLB';
  const parts = [];
  for (let f = 0; f < 6; f++) {
    const [fx, fy] = at[order[f]];
    for (let i = 0; i < 9; i++) {
      const x = fx * face + (i % 3) * step, y = fy * face + Math.floor(i / 3) * step;
      const c = state ? state[f * 9 + i] : null;
      const fill = c ? colourOf(c) : null;
      parts.push(`<rect x="${x}" y="${y}" width="${size}" height="${size}" rx="2.5" class="${fill ? '' : 'empty'}" ${fill ? `fill="${fill}"` : ''}/>`);
    }
  }
  const w = 4 * face - faceGap, ht = 3 * face - faceGap;
  svg.setAttribute('viewBox', `0 0 ${w} ${ht}`);
  svg.innerHTML = parts.join('');
}

const CHECK_TEXT = {
  waiting: ['Checking the start state', 'Show the top face to the camera.'],
  ok: ['Start state checked', 'The top face matches the scramble.'],
  mismatch: ['Does not match the scramble', 'Scan the cube: show all six faces to the camera.'],
  scanning: ['Scanning the cube', 'Show each face to the camera.'],
  unchecked: ['Start state not checked', 'The solve will be saved as unchecked.'],
};

let checkKey = '';

function renderCheck() {
  const card = $('check-card');
  const check = S.snap?.check || {};
  const live = S.snap?.live || {};
  const p = phase();
  const idle = p === 'idle' || p === 'stopped' || p === 'scanning';
  // Snapshots come up to 30 a second; rebuild only on a change (keeps hover and clicks).
  const key = JSON.stringify([check, live.up, live.front, idle]);
  if (key === checkKey) return;
  checkKey = key;
  const status = check.status || 'unchecked';
  const [title, fallback] = CHECK_TEXT[status] || [status, ''];
  const mode = check.mode === 'scan' ? 'Scan each solve' : 'Scramble, checked by camera';
  const glyph = { ok: 'check', mismatch: 'warn', unchecked: 'x' }[status];
  // Escape while waiting makes the server start the check (or the scan) again.
  const again = idle
    ? h('button', { class: 'btn ghost small', title: 'Start the check again (Esc)', onclick: () => send('escape') }, status === 'scanning' ? 'Restart scan' : 'Check again')
    : null;
  const parts = [
    h('div', { class: 'check-head' },
      h('span', { class: `check-icon ${status}` }, glyph ? icon(glyph, 14) : h('span', { class: 'spin' })),
      h('span', { class: 'check-title' }, title),
      again),
    h('p', { class: 'check-note' }, sentence(check.note) || fallback),
  ];
  if (status === 'scanning' && check.scan) {
    const scan = check.scan;
    const svg = document.createElementNS('http://www.w3.org/2000/svg', 'svg');
    svg.classList.add('net', 'scan-net');
    svg.setAttribute('role', 'img');
    svg.setAttribute('aria-label', 'Faces scanned so far');
    drawNet(svg, scan.facelets ? scan.facelets.map((c) => c || '') : null, (c) => c || null);
    const faces = scan.faces || {};
    const seen = Object.values(faces).filter((n) => n > 0).length;
    parts.push(
      svg,
      h('div', { class: 'scan-progress' },
        h('span', {}, `${seen} of 6 faces seen`),
        h('span', { class: 'scan-faces' }, ...'URFDLB'.split('').map((f) =>
          h('span', { class: `scan-face ${faces[f] ? 'seen' : ''}`, title: `${f}: ${faces[f] || 0} readings`, style: { '--c': PALETTE[f] } })))),
    );
  }
  const facing = [];
  if (live.up) facing.push(h('span', { class: 'swatch', style: { background: colourName(live.up) } }), `${live.up} on top`);
  if (live.front) facing.push(h('span', { class: 'swatch', style: { background: colourName(live.front) } }), `${live.front} in front`);
  parts.push(h('div', { class: 'check-foot' },
    h('span', {}, mode),
    facing.length ? h('span', { class: 'facing' }, ...facing) : null));
  card.dataset.status = status;
  card.replaceChildren(...parts);
}

const NAMED = { white: 'U', red: 'R', green: 'F', yellow: 'D', orange: 'L', blue: 'B' };
function colourName(name) {
  return PALETTE[NAMED[name]] || PALETTE[name] || '#666';
}

function renderLive() {
  const live = S.snap?.live || {};
  const moves = live.moves || [];
  const box = $('live-moves');
  const shown = moves.slice(-28);
  box.replaceChildren(...shown.map((m, i) => h('span', { class: i === shown.length - 1 ? 'mv last' : 'mv' }, m)));
  $('live-tps').replaceChildren(h('b', {}, fmtNum(live.tps, 1)), ' TPS');
  $('live-count').textContent = moves.length ? `${moves.length} moves` : '';
  const badge = $('camera-badge');
  const ok = !live.camera || live.camera === 'ok';
  badge.classList.toggle('bad', !ok);
  const fps = live.fps ? `${Math.round(live.fps)} fps` : '';
  badge.textContent = ok ? fps : [fps, live.camera === 'slow' ? 'quick turns may be missed' : `camera ${live.camera}`].filter(Boolean).join(' · ');
  const down = live.camera_error || '';
  $('camera-card').classList.toggle('down', !!down);
  $('camera-off').textContent = down || 'Camera not available. Trying again…';
  for (const err of S.snap?.errors || []) {
    if (seenErrors.has(err)) continue;
    seenErrors.add(err);
    toast(String(err), 'bad');
  }
}

const seenErrors = new Set();

function lastSummary() {
  const id = S.snap?.last_solve;
  return id ? S.solves.find((s) => s.id === id) : null;
}

function renderLastActions() {
  const box = $('last-actions');
  const id = S.snap?.last_solve;
  if (phase() !== 'stopped' || !id) {
    box.replaceChildren();
    box.hidden = true;
    return;
  }
  box.hidden = false;
  const summary = lastSummary();
  const pen = summary ? summary.penalty : S.snap?.timer?.result?.penalty || '';
  if (box.dataset.id === id && box.dataset.pen === pen && box.childElementCount) return;
  box.dataset.id = id;
  box.dataset.pen = pen;
  box.replaceChildren(
    penaltyControl(pen, (p) => setPenalty(id, p)),
    h('button', { class: 'btn', onclick: () => go(`#/solve/${id}`), title: 'Open this solve' }, 'Replay', icon('arrow-right', 14)),
    h('button', { class: 'btn icon-only ghost', onclick: () => deleteSolve(id), title: 'Delete this solve (Ctrl+Z)', 'aria-label': 'Delete this solve' }, icon('trash')),
  );
}

function penaltyControl(current, onPick) {
  const opts = [['', 'OK'], ['+2', '+2'], ['DNF', 'DNF']];
  return h('div', { class: 'seg', role: 'group', 'aria-label': 'Penalty' },
    ...opts.map(([value, label]) => h('button', {
      class: current === value ? 'on' : '',
      'aria-pressed': current === value ? 'true' : 'false',
      title: { '': 'No penalty (Ctrl+1)', '+2': '+2 (Ctrl+2)', DNF: 'Did not finish (Ctrl+3)' }[value],
      onclick: () => onPick(value),
    }, label)));
}

function renderHealing(prev) {
  const before = JSON.stringify(prev?.healing || []);
  if (before !== JSON.stringify(S.snap?.healing || [])) renderSolves();
  else renderRowProgress();
  renderQueue();
  S.page?.setQueue(S.snap?.queue);
}

// The healing queue, quietly under the solves: what runs now and how far it has got (a thin
// bar for the solve, both stages together), the time left, and how many wait after it.
function renderQueue() {
  const el = $('queue-note');
  const q = S.snap?.queue;
  const key = JSON.stringify(q || null);
  if (el.dataset.key === key) return;
  el.dataset.key = key;
  if (!q || !q.length) {
    el.hidden = true;
    el.replaceChildren();
    return;
  }
  const p = q.current ? q.progress : null;
  const waiting = (q.queued || []).length;
  const open = q.current ? () => go(`#/solve/${q.current}`) : null;
  el.hidden = false;
  let line;
  let more = [];
  if (p) {
    const step = STEP_LABEL[p.step] || STEP_LABEL[p.stage] || 'Healing';
    const what = [step, p.step === 'healing' ? passOf(p.text) : '', pct(p.overall)].filter(Boolean).join(' · ');
    line = [progressRing(p.overall), h('span', { class: 'queue-what' }, what)];
    const left = q.paused ? 'Paused while you solve' : p.left > 0 ? `${roughly(p.left)} left` : 'Finishing';
    more = [progressBar(p.overall, q.paused ? 'paused' : ''),
      h('span', { class: 'queue-sub' }, h('span', {}, left),
        waiting ? h('span', { class: 'queue-count', title: 'Solves waiting after this one' }, `${waiting} waiting`) : null)];
  } else { // nothing runs yet, or a server that sends no progress
    const what = q.paused ? 'Healing waits for the solve' : STEP_LABEL[q.stage] || 'Healing queued';
    line = [q.stage && !q.paused ? progressRing(0) : icon('clock', 13), h('span', { class: 'queue-what' }, what),
      h('span', { class: 'queue-count' }, `${q.length} ${q.length === 1 ? 'solve' : 'solves'}`)];
  }
  el.title = q.paused ? 'Healing pauses while you solve, so the camera keeps every frame'
    : q.current ? `Open the solve being healed${p?.text ? ` (${p.text})` : ''}` : '';
  el.replaceChildren(h('button', { class: `queue-btn ${p ? 'with-progress' : ''}`, onclick: open, disabled: !open },
    h('span', { class: 'queue-line' }, ...line), ...more));
}

// ---- solves in the healing queue: their rows -------------------------------------------------
// The solve worked on gets a thin bar and how far it is; waiting ones their place. The cells are
// updated in place on every snapshot (the list is rebuilt only when it changes).

const ROW_STEP = { reading: 'reading', healing: 'healing', verifying: 'verifying' };

function plainTps(s) {
  return s.time === null || s.time === undefined ? 'tracked' : s.tps ? `${s.tps.toFixed(1)} tps` : '';
}

function queuedTitle(info) {
  const when = info.paused ? 'waits while you solve' : info.wait > 0 ? `starts in ${roughly(info.wait)}` : 'next';
  return `${place(info.position)} in the healing queue · ${when}`;
}

function rowKey(info) {
  const p = info?.progress;
  return JSON.stringify(info ? [info.kind, info.position ?? null, info.paused, info.wait ?? null,
    p ? [p.step, pct(p.overall), roughly(p.left)] : null] : null);
}

function statusCell(s, info) {
  if (info?.kind === 'current') {
    const p = info.progress;
    if (!p) return h('span', { class: 'st busy', title: STEP_LABEL[info.stage] || 'Healing' }, progressRing(0));
    const left = p.left > 0 && !info.paused ? ` · ${roughly(p.left)} left` : '';
    return h('span', { class: 'st busy', title: `${STEP_LABEL[p.step] || 'Healing'} · ${pct(p.overall)}${left}` }, progressRing(p.overall));
  }
  if (info?.kind === 'queued') return h('span', { class: 'st queued', title: queuedTitle(info) }, icon('clock', 13));
  const isHealing = s.healing || (S.snap?.healing || []).includes(s.id);
  const state = HEAL_STATES[s.status] ? s.status : isHealing ? 'queued' : null;
  if (state) {
    const st = HEAL_STATES[state];
    return h('span', { class: `st ${state}`, title: st.title }, st.progress ? progressRing(0) : icon(st.icon, 13));
  }
  if (s.solved === true) return h('span', { class: 'st ok', title: s.healed ? 'Tracked moves reach solved (healed)' : 'Tracked moves reach solved' }, icon('check', 13));
  if (s.solved === false) return h('span', { class: 'st bad', title: 'Tracked moves do not reach solved' }, icon('x', 13));
  return h('span', { class: 'st' });
}

function tpsCell(s, info) {
  if (info?.kind === 'current') {
    const p = info.progress;
    const what = p ? `${ROW_STEP[p.step] || 'healing'} ${pct(p.overall)}` : ROW_STEP[info.stage] || 'healing';
    return h('span', { class: `tps q now ${info.paused ? 'paused' : ''}` }, info.paused ? 'paused' : what);
  }
  if (info?.kind === 'queued') return h('span', { class: 'tps q' }, `${place(info.position)} in queue`);
  return h('span', { class: 'tps' }, plainTps(s));
}

function rowBar(info) {
  return info?.kind === 'current' && info.progress ? progressBar(info.progress.overall, `row-bar ${info.paused ? 'paused' : ''}`) : null;
}

function renderRowProgress() {
  const q = S.snap?.queue;
  const byId = new Map(S.solves.map((s) => [s.id, s]));
  for (const li of $('solves').querySelectorAll('.solve-row')) {
    const s = byId.get(li.dataset.id);
    if (!s) continue;
    const info = queueInfo(q, s.id);
    const key = rowKey(info);
    if (li.dataset.q === key) continue;
    li.dataset.q = key;
    const open = li.querySelector('.solve-open');
    open.querySelector('.st').replaceWith(statusCell(s, info));
    open.querySelector('.tps').replaceWith(tpsCell(s, info));
    li.querySelector('.row-bar')?.remove();
    const bar = rowBar(info);
    if (bar) li.append(bar);
  }
}

// ---- timer display (every frame) ------------------------------------------------------------

function tick() {
  requestAnimationFrame(tick);
  const snap = S.snap;
  const el = $('timer');
  const sub = $('timer-sub');
  if (!snap) {
    el.textContent = '0.00';
    return;
  }
  const p = snap.phase;
  const now = performance.now();
  const t = snap.timer || {};
  let text = '0.00', cls = '', hint = '';

  const insp = clock.insp !== null ? (now - clock.insp) / 1000 : null;
  if (insp !== null) {
    if (!clock.spoke8 && insp >= 8) {
      clock.spoke8 = true;
      alertAt('8', 'Eight seconds');
    }
    if (!clock.spoke12 && insp >= 12) {
      clock.spoke12 = true;
      alertAt('12', 'Twelve seconds');
    }
  }
  const inspText = (s) => (s < 15 ? String(Math.ceil(15 - s)) : s < 17 ? '+2' : 'DNF');
  const inspCls = (s) => (s < 15 ? '' : s < 17 ? 'late' : 'dnf');

  switch (p) {
    case 'inspecting':
      text = inspText(insp ?? 0);
      cls = `inspect ${inspCls(insp ?? 0)}`;
      hint = 'Inspection · hold space when ready';
      break;
    case 'holding':
    case 'ready':
      text = insp !== null ? inspText(insp) : '0.00';
      cls = p === 'holding' ? 'holding' : 'ready';
      if (insp !== null) cls += ' inspect';
      hint = p === 'holding' ? 'Keep holding' : 'Release to start';
      break;
    case 'running': {
      const s = clock.run !== null ? (now - clock.run) / 1000 : t.elapsed || 0;
      text = fmt(s);
      cls = 'running';
      break;
    }
    case 'stopped': {
      const r = t.result;
      if (r) {
        const res = fmtResult(r.time, r.penalty);
        text = res.main;
        cls = r.penalty === 'DNF' ? 'dnf-result' : '';
        hint = r.penalty === '+2' ? `${fmt(r.time)} + 2` : r.penalty === 'DNF' ? `DNF (${fmt(r.time)})` : '';
        if (typeof t.inspection === 'number') hint += `${hint ? ' · ' : ''}inspection ${t.inspection.toFixed(1)} s`;
        const last = lastSummary();
        if (last) {
          const waiting = { queued: 'queued for healing', reading: 'reading the video again', healing: 'healing the tracked moves' };
          const busy = (S.snap.healing || []).includes(last.id) || last.healing;
          const info = queueInfo(S.snap.queue, last.id);
          let tracked;
          if (info?.kind === 'current' && info.progress) tracked = `${ROW_STEP[info.progress.step] || 'healing'} ${pct(info.progress.overall)}`;
          else if (info?.kind === 'queued') tracked = `${place(info.position)} in the healing queue`;
          else tracked = waiting[last.status] || (busy
            ? 'healing the tracked moves'
            : `${last.moves} moves${last.tps ? ` · ${last.tps.toFixed(1)} TPS` : ''}${last.status === 'verified' ? ' · verified' : ''}`);
          hint += `${hint ? ' · ' : ''}${tracked}`;
        }
        hint = sentence(hint);
      }
      break;
    }
    case 'scanning': {
      const msg = snap.check?.scan?.message;
      hint = sentence(msg) || 'Scan the cube: show each face to the camera';
      break;
    }
    default:
      hint = snap.settings?.inspection ? 'Press space or tap here to inspect' : 'Hold space or press here, release to start';
  }
  if (el.textContent !== text) el.textContent = text;
  if (el.dataset.cls !== cls) {
    el.className = `timer ${cls}`;
    el.dataset.cls = cls;
  }
  if (sub.textContent !== hint) sub.textContent = hint;
}

// ---- rail -----------------------------------------------------------------------------------

async function loadSessions() {
  try {
    S.sessions = await api('GET', '/api/sessions');
  } catch {
    return;
  }
  renderSessionButton();
}

function currentSession() {
  const id = S.snap?.session || S.sessions.current;
  return S.sessions.sessions.find((s) => s.id === id) || null;
}

function renderSessionButton() {
  const s = currentSession();
  $('session-name').textContent = s ? s.name : 'Session';
}

async function loadSolves() {
  const sid = S.snap?.session || S.sessions.current;
  if (!sid) return;
  try {
    const res = await api('GET', `/api/solves?session=${encodeURIComponent(sid)}`);
    const before = S.page ? JSON.stringify(S.solves.find((x) => x.id === S.page.id)) : null;
    S.solves = res.solves || [];
    S.stats = res.stats || null;
    renderSolves();
    renderStats();
    renderLastActions();
    if (S.page) {
      const after = JSON.stringify(S.solves.find((x) => x.id === S.page.id));
      if (after && before !== after) S.page.reload();
      S.page.setNeighbours(neighbours(S.page.id));
    }
  } catch {
    /* the server may be restarting; the next event refetches */
  }
}

function renderStats() {
  const st = S.stats || {};
  const latest = S.solves.find((s) => s.time !== null && s.time !== undefined);
  const single = latest ? (latest.penalty === 'DNF' ? 'DNF' : latest.time + (latest.penalty === '+2' ? 2 : 0)) : null;
  const rows = [
    ['single', single, st.best, false],
    ['ao5', st.ao5, st.best_ao5, true],
    ['ao12', st.ao12, st.best_ao12, true],
    ['ao50', st.ao50, st.best_ao50, true],
    ['ao100', st.ao100, st.best_ao100, true],
  ];
  const cell = (v, round) => h('td', { class: v === null || v === undefined ? 'none' : '' }, fmt(v, { round }));
  $('stats').replaceChildren(
    h('table', { class: 'stats-table' },
      h('thead', {}, h('tr', {}, h('th', {}, ''), h('th', {}, 'current'), h('th', {}, 'best'))),
      h('tbody', {}, ...rows.map(([name, cur, best, round]) => h('tr', {}, h('th', {}, name), cell(cur, round), cell(best, round))))),
    h('div', { class: 'stats-foot' },
      h('span', {}, 'mean ', h('b', {}, fmt(st.mean, { round: true }))),
      h('span', {}, h('b', {}, String(st.count ?? S.solves.length)), ' solves')),
  );
}

function renderSolves() {
  const list = $('solves');
  const n = S.solves.length;
  if (!n) {
    list.replaceChildren(h('li', { class: 'solves-empty' }, 'No solves in this session yet.'));
    return;
  }
  const active = S.route.view === 'solve' ? S.route.id : null;
  list.replaceChildren(...S.solves.map((s, i) => {
    const res = fmtResult(s.time, s.penalty);
    const info = queueInfo(S.snap?.queue, s.id);
    return h('li', { class: `solve-row ${s.id === active ? 'active' : ''}`, dataset: { id: s.id, q: rowKey(info) } },
      h('button', { class: 'solve-open', onclick: () => go(`#/solve/${s.id}`), title: `Open solve ${n - i}` },
        h('span', { class: 'n' }, String(n - i)),
        h('span', { class: `t ${s.penalty === 'DNF' ? 'dnf' : ''}` }, res.main, res.note && s.penalty === '+2' ? h('span', { class: 'plus' }, '+') : null),
        tpsCell(s, info),
        statusCell(s, info)),
      rowBar(info),
      h('div', { class: 'solve-actions' },
        h('button', { class: `mini ${s.penalty === '+2' ? 'on' : ''}`, title: s.penalty === '+2' ? 'Remove +2' : 'Add +2', onclick: () => setPenalty(s.id, s.penalty === '+2' ? '' : '+2') }, '+2'),
        h('button', { class: `mini ${s.penalty === 'DNF' ? 'on' : ''}`, title: s.penalty === 'DNF' ? 'Remove DNF' : 'Mark DNF', onclick: () => setPenalty(s.id, s.penalty === 'DNF' ? '' : 'DNF') }, 'DNF'),
        h('button', { class: 'mini icon', title: 'Delete solve', 'aria-label': 'Delete solve', onclick: () => deleteSolve(s.id) }, icon('trash', 14))));
  }));
}

function neighbours(id) {
  const i = S.solves.findIndex((s) => s.id === id);
  return { newer: i > 0 ? S.solves[i - 1].id : null, older: i >= 0 && i < S.solves.length - 1 ? S.solves[i + 1].id : null, number: i >= 0 ? S.solves.length - i : null };
}

async function setPenalty(id, penalty) {
  try {
    await api('POST', `/api/solves/${id}`, { penalty });
    await loadSolves();
  } catch {
    toast('Could not change the penalty', 'bad');
  }
}

// Heal, Retry, Heal again (action 'start') or Stop / Cancel ('stop') on a solve's page.
async function healSolve(id, action) {
  try {
    await api('POST', `/api/solves/${id}/heal`, { action });
    onSnapshot(await api('GET', '/api/state')); // the queue at once, not at the next event
    await loadSolves();
  } catch {
    toast(action === 'stop' ? 'Could not stop the healing' : 'Could not start healing', 'bad');
  }
}

async function deleteSolve(id) {
  const s = S.solves.find((x) => x.id === id);
  const what = s ? fmtResult(s.time, s.penalty).main : 'this solve';
  const ok = await confirmDialog({
    title: `Delete ${what === '–' ? 'this solve' : what}?`,
    body: 'Its record, tracked moves and video are removed. This cannot be undone.',
  });
  if (!ok) return;
  try {
    const nb = neighbours(id);
    await api('DELETE', `/api/solves/${id}`);
    if (S.route.view === 'solve' && S.route.id === id) go(nb.older ? `#/solve/${nb.older}` : nb.newer ? `#/solve/${nb.newer}` : '#/');
    await loadSolves();
  } catch {
    toast('Could not delete the solve', 'bad');
  }
}

// ---- sessions menu --------------------------------------------------------------------------

let menu = null;

function closeMenu() {
  if (!menu) return;
  menu.remove();
  menu = null;
  $('session-btn').setAttribute('aria-expanded', 'false');
}

function openMenu() {
  if (menu) return closeMenu();
  const cur = S.snap?.session || S.sessions.current;
  const item = (label, onclick, extra = {}) => h('button', { class: 'menu-item', role: 'menuitem', onclick: () => { closeMenu(); $('session-btn').focus(); onclick(); }, ...extra }, label);
  menu = h('div', { class: 'menu', role: 'menu' },
    ...S.sessions.sessions.map((s) => item(
      [h('span', { class: 'menu-check' }, s.id === cur ? icon('check', 14) : null), h('span', { class: 'menu-label' }, s.name), h('span', { class: 'menu-count' }, String(s.count ?? ''))],
      () => switchSession(s.id),
      { role: 'menuitemradio', 'aria-checked': s.id === cur ? 'true' : 'false' })),
    h('div', { class: 'menu-sep', role: 'separator' }),
    item([h('span', { class: 'menu-check' }, icon('plus', 14)), h('span', { class: 'menu-label' }, 'New session')], newSession),
    item([h('span', { class: 'menu-check' }, icon('pencil', 14)), h('span', { class: 'menu-label' }, 'Rename session')], renameSession),
    item([h('span', { class: 'menu-check' }, icon('trash', 14)), h('span', { class: 'menu-label' }, 'Delete session')], deleteSession, { class: 'menu-item danger' }),
  );
  $('rail-top').append(menu);
  $('session-btn').setAttribute('aria-expanded', 'true');
  (menu.querySelector('[aria-checked="true"]') || menu.querySelector('button')).focus();
  menu.addEventListener('keydown', (e) => {
    const items = [...menu.querySelectorAll('button')];
    const i = items.indexOf(document.activeElement);
    if (e.key === 'ArrowDown') { e.preventDefault(); items[(i + 1) % items.length].focus(); }
    else if (e.key === 'ArrowUp') { e.preventDefault(); items[(i - 1 + items.length) % items.length].focus(); }
    else if (e.key === 'Escape') { e.preventDefault(); e.stopPropagation(); closeMenu(); $('session-btn').focus(); }
    else if (e.key === 'Tab') closeMenu();
  });
}

async function switchSession(id) {
  try {
    await api('POST', `/api/sessions/${id}`, { current: true });
    S.sessions.current = id;
    if (S.snap) S.snap.session = id;
    renderSessionButton();
    go('#/');
    await loadSolves();
    loadSessions();
  } catch {
    toast('Could not switch session', 'bad');
  }
}

async function newSession() {
  const name = await promptDialog({ title: 'New session', placeholder: 'Session name', confirm: 'Create' });
  if (!name) return;
  try {
    const res = await api('POST', '/api/sessions', { name });
    if (res?.id && S.snap) S.snap.session = res.id;
    await loadSessions();
    go('#/');
    await loadSolves();
  } catch {
    toast('Could not create the session', 'bad');
  }
}

async function renameSession() {
  const s = currentSession();
  if (!s) return;
  const name = await promptDialog({ title: 'Rename session', value: s.name });
  if (!name || name === s.name) return;
  try {
    await api('POST', `/api/sessions/${s.id}`, { name });
    await loadSessions();
  } catch {
    toast('Could not rename the session', 'bad');
  }
}

async function deleteSession() {
  const s = currentSession();
  if (!s) return;
  const n = s.count ?? S.solves.length;
  const ok = await confirmDialog({
    title: `Delete “${s.name}”?`,
    body: n ? `Its ${n} solve${n === 1 ? '' : 's'} and their videos are removed with it. This cannot be undone.` : 'The session has no solves.',
    confirm: 'Delete session',
  });
  if (!ok) return;
  try {
    await api('DELETE', `/api/sessions/${s.id}`);
    await loadSessions();
    go('#/');
    await loadSolves();
  } catch {
    toast('Could not delete the session', 'bad');
  }
}

// ---- settings and keys dialogs --------------------------------------------------------------

function segmented(label, options, value, onPick) {
  const wrap = h('div', { class: 'seg wide', role: 'radiogroup', 'aria-label': label });
  const draw = (v) => {
    wrap.replaceChildren(...options.map(([val, label]) => h('button', {
      class: v === val ? 'on' : '', role: 'radio', 'aria-checked': v === val ? 'true' : 'false',
      onclick: () => { draw(val); wrap.querySelector('.on')?.focus(); onPick(val); },
    }, label)));
  };
  draw(value);
  return wrap;
}

// Where the camera is (mlcube.moves.view): it decides which layer a turn on the picture is.
const VIEWS = [
  ['overhead', 'Above, facing you (best)'],
  ['facing', 'In front, level with the cube'],
  ['top_down', 'Above, from your side'],
  ['behind', 'Over your shoulder'],
];
const VIDEO_GB = [[0, 'All of them'], [2, 'The newest 2 GB'], [5, 'The newest 5 GB'], [10, 'The newest 10 GB'], [20, 'The newest 20 GB']];

// A drop-down; when saving fails it goes back to what is set.
function dropdown(id, options, value, onPick) {
  const el = h('select', { class: 'select', id }, ...options.map(([v, label], i) => h('option', { value: String(i) }, label)));
  let set = Math.max(0, options.findIndex(([v]) => v === value));
  el.selectedIndex = set;
  el.addEventListener('change', async () => {
    if (await onPick(options[el.selectedIndex][0])) set = el.selectedIndex;
    else el.selectedIndex = set;
  });
  return el;
}

// The cameras connected now: the one set stays listed when it is not among them.
async function cameraChoices(set) {
  let got = { cameras: [], name: null };
  try {
    got = await api('GET', '/api/cameras');
  } catch {
    /* a server that cannot change it */
  }
  const names = [...new Set(got.cameras)];
  const options = names.map((n) => [n, n]);
  if (set && !names.includes(set)) options.unshift([set, `${set} (not connected)`]);
  return { options, now: set || got.name || names[0] };
}

async function saveSettings(part) {
  try {
    const res = await api('POST', '/api/settings', part);
    if (S.snap && res) S.snap.settings = { ...S.snap.settings, ...res };
    renderPhase();
    return true;
  } catch (err) {
    toast(sentence(err?.said) || 'Could not save the setting', 'bad');
    return false;
  }
}

async function openSettings() {
  if (modalOpen()) return;
  let st = S.snap?.settings;
  try {
    st = await api('GET', '/api/settings');
  } catch {
    /* use the snapshot's */
  }
  st = { inspection: false, hold_time: 0.3, start_mode: 'scramble', solve_display: 'camera', view: 'overhead', video_gb: 0, ...(st || {}) };
  const cams = await cameraChoices(st.camera);
  if (modalOpen()) return; // opened twice while the cameras were asked for
  const toggle = h('input', { type: 'checkbox', class: 'switch', id: 'set-insp', checked: st.inspection });
  toggle.addEventListener('change', () => saveSettings({ inspection: toggle.checked }));
  const holdVal = h('span', { class: 'range-value' }, `${st.hold_time.toFixed(2)} s`);
  const hold = h('input', { type: 'range', min: '0', max: '1', step: '0.05', value: String(st.hold_time), id: 'set-hold' });
  hold.addEventListener('input', () => (holdVal.textContent = `${Number(hold.value).toFixed(2)} s`));
  hold.addEventListener('change', () => saveSettings({ hold_time: Number(hold.value) }));
  const row = (label, desc, control, forId) => h('div', { class: 'set-row' },
    h('div', { class: 'set-text' }, h(forId ? 'label' : 'div', { class: 'set-label', for: forId }, label), h('div', { class: 'set-desc' }, desc)),
    control);
  const kept = VIDEO_GB.some(([v]) => v === st.video_gb) ? VIDEO_GB : [...VIDEO_GB, [st.video_gb, `The newest ${st.video_gb} GB`]];
  let entry;
  const content = h('div', { class: 'dialog settings' },
    h('div', { class: 'dialog-top' }, h('h2', { class: 'dialog-title' }, 'Settings'),
      h('button', { class: 'btn icon-only ghost', 'aria-label': 'Close', onclick: () => entry.close(null) }, icon('x'))),
    cams.options.length ? row('Camera', '60 frames a second is best: at 30, quick turns are missed.', dropdown('set-camera', cams.options, cams.now, (v) => saveSettings({ camera: v })), 'set-camera') : null,
    row('Camera position', 'Turns are named from where the camera sees the cube.', dropdown('set-view', VIEWS, st.view, (v) => saveSettings({ view: v })), 'set-view'),
    row('Inspection', '15 s countdown. +2 after 15 s, DNF after 17 s; spoken alerts at 8 and 12\u00a0s.', toggle, 'set-insp'),
    row('Hold time', 'How long space must be held before the timer turns green.', h('div', { class: 'range' }, hold, holdVal), 'set-hold'),
    h('div', { class: 'set-block' },
      h('div', { class: 'set-label' }, 'Start state'),
      h('div', { class: 'set-desc' }, 'Where each solve’s starting cube comes from.'),
      segmented('Start state', [['scramble', 'Scramble, checked by camera'], ['scan', 'Scan each solve']], st.start_mode, (v) => saveSettings({ start_mode: v }))),
    h('div', { class: 'set-block' },
      h('div', { class: 'set-label' }, 'During a solve'),
      h('div', { class: 'set-desc' }, 'What the screen shows while the timer runs.'),
      segmented('During a solve', [['camera', 'Camera and moves'], ['timer', 'Timer only'], ['small_camera', 'Small camera']], st.solve_display, (v) => saveSettings({ solve_display: v }))),
    row('Solve videos to keep', 'When there are more, the oldest videos are deleted for good. Times and moves stay.', dropdown('set-video', kept, st.video_gb, (v) => saveSettings({ video_gb: v })), 'set-video'),
  );
  entry = openModal(content, { label: 'Settings', width: 520 });
}

const KEYS = [
  ['Timer', [
    ['Space', 'Hold, release to start (or start inspection)'],
    ['Any_key', 'Stop the running timer'],
    ['Esc', 'Cancel inspection or hold; when waiting, check the start again'],
    ['← →', 'Previous / next scramble'],
    ['Ctrl 1 2 3', 'Last solve: OK / +2 / DNF'],
    ['Ctrl Z', 'Delete the last solve'],
  ]],
  ['Solve page', [
    ['Space', 'Play / pause'],
    ['← →', 'Previous / next move'],
    ['Shift ← →', 'Back / forward 1 s'],
    ['Home End', 'Start / end'],
    ['1 2 3 4', 'Speed 0.25× / 0.5× / 1× / 2×'],
    ['H', 'Healed / as read moves'],
    ['↑ ↓', 'Newer / older solve'],
    ['Ctrl 1 2 3', 'This solve: OK / +2 / DNF'],
    ['Ctrl Z', 'Delete this solve'],
    ['Esc', 'Back to the timer'],
  ]],
  ['Anywhere', [
    ['?', 'This list'],
    [',', 'Settings'],
  ]],
];

function openKeys() {
  if (modalOpen()) return closeTopModal();
  let entry;
  const content = h('div', { class: 'dialog keys' },
    h('div', { class: 'dialog-top' }, h('h2', { class: 'dialog-title' }, 'Keyboard'),
      h('button', { class: 'btn icon-only ghost', 'aria-label': 'Close', onclick: () => entry.close(null) }, icon('x'))),
    h('div', { class: 'keys-grid' }, ...KEYS.map(([group, rows]) => h('section', { class: 'keys-group' },
      h('h3', {}, group),
      h('dl', {}, ...rows.flatMap(([k, d]) => [h('dt', {}, ...k.split(' ').map((x) => h('kbd', {}, x.replace('_', ' ')))), h('dd', {}, d)]))))),
  );
  entry = openModal(content, { label: 'Keyboard shortcuts', width: 680 });
}

// ---- routing --------------------------------------------------------------------------------

function go(hash) {
  if (location.hash !== hash) location.hash = hash;
  else route();
}

function route() {
  const m = /^#\/solve\/(.+)$/.exec(location.hash);
  const next = m ? { view: 'solve', id: decodeURIComponent(m[1]) } : { view: 'timer', id: null };
  const same = next.view === S.route.view && next.id === S.route.id;
  S.route = next;
  if (!same && S.page) {
    S.page.destroy();
    S.page = null;
  }
  if (!same) window.scrollTo(0, 0); // narrow windows scroll the page itself
  $('timer-view').hidden = next.view !== 'timer';
  $('solve-view').hidden = next.view !== 'solve';
  document.body.dataset.view = next.view;
  setCamera(next.view === 'timer');
  if (next.view === 'solve' && !S.page && S.cube) {
    S.page = new SolvePage($('solve-view'), next.id, {
      cube: S.cube,
      neighbours: neighbours(next.id),
      penaltyControl,
      onBack: () => go('#/'),
      onOpen: (id) => go(`#/solve/${id}`),
      onPenalty: setPenalty,
      onDelete: deleteSolve,
      onHeal: healSolve,
      sessionName: () => currentSession()?.name || '',
      queue: () => S.snap?.queue || null,
    });
  }
  renderPhase();
  renderSolves();
  const row = document.querySelector('.solve-row.active');
  row?.scrollIntoView({ block: 'nearest' });
}

// ---- keyboard and mouse ---------------------------------------------------------------------

let stopKey = null; // the key that stopped the timer, released later

function onKeyDown(e) {
  wakeAudio();
  if (isTyping(e.target)) return;
  if (modalOpen()) {
    // dialogs handle their own keys; this catches Escape when focus has left the dialog
    if (e.key === 'Escape') closeTopModal();
    return;
  }
  if (e.key === '?' || (e.key === '/' && e.shiftKey)) {
    e.preventDefault();
    return openKeys();
  }
  if (e.key === ',' && !e.metaKey && !e.ctrlKey) {
    e.preventDefault();
    return openSettings();
  }
  if (menu && e.key === 'Escape') return closeMenu();

  // Space must not also click the button that has focus after a mouse click.
  if (e.key === ' ' && document.activeElement instanceof HTMLButtonElement) document.activeElement.blur();

  if (S.route.view === 'solve') {
    if (e.ctrlKey && ['1', '2', '3'].includes(e.key)) {
      e.preventDefault();
      return setPenalty(S.route.id, ['', '+2', 'DNF'][Number(e.key) - 1]);
    }
    if (e.ctrlKey && e.key.toLowerCase() === 'z') {
      e.preventDefault();
      return deleteSolve(S.route.id);
    }
    if (e.key === 'Escape') return go('#/');
    if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
      const nb = neighbours(S.route.id);
      const id = e.key === 'ArrowUp' ? nb.newer : nb.older;
      e.preventDefault();
      if (id) go(`#/solve/${id}`);
      return;
    }
    S.page?.onKey(e);
    return;
  }

  const p = phase();
  if (p === 'running') {
    if (['Shift', 'Control', 'Alt', 'Meta', 'CapsLock'].includes(e.key) || e.repeat) return;
    e.preventDefault();
    stopKey = e.code;
    send('press');
    return;
  }
  if (e.code === 'Space') {
    e.preventDefault();
    if (document.activeElement instanceof HTMLElement && document.activeElement !== document.body) document.activeElement.blur();
    if (!e.repeat) send('press');
    return;
  }
  if (e.key === 'Escape') {
    // Cancels inspection or a hold; while waiting, the server starts the start check again.
    send('escape');
    return;
  }
  const idle = p === 'idle' || p === 'stopped';
  if (idle && e.key === 'ArrowLeft' && !e.metaKey) {
    e.preventDefault();
    return scramble('prev');
  }
  if (idle && e.key === 'ArrowRight' && !e.metaKey) {
    e.preventDefault();
    return scramble('next');
  }
  const last = S.snap?.last_solve || S.solves[0]?.id;
  if (idle && last && e.ctrlKey && ['1', '2', '3'].includes(e.key)) {
    e.preventDefault();
    return setPenalty(last, ['', '+2', 'DNF'][Number(e.key) - 1]);
  }
  if (idle && last && e.ctrlKey && e.key.toLowerCase() === 'z') {
    e.preventDefault();
    return deleteSolve(last);
  }
}

function onKeyUp(e) {
  if (stopKey && e.code === stopKey) {
    stopKey = null;
    send('release');
    e.preventDefault();
    return;
  }
  if (e.code !== 'Space' || S.route.view !== 'timer' || modalOpen() || isTyping(e.target)) return;
  e.preventDefault();
  if (pressOut) send('release');
}

let pointerId = null;

function onPointerDown(e) {
  wakeAudio();
  if (S.route.view !== 'timer' || modalOpen() || e.button !== 0) return;
  const inArea = e.target.closest('#timer-area');
  if (!(inArea || inFocus())) return;
  if (e.target.closest('button, a, input, select, .last-actions, .menu')) return;
  e.preventDefault();
  pointerId = e.pointerId;
  send('press');
}

function onPointerUp(e) {
  if (pointerId === null || e.pointerId !== pointerId) return;
  pointerId = null;
  send('release');
}

async function scramble(action) {
  try {
    await api('POST', '/api/scramble', { action });
    refreshState();
  } catch {
    toast('Could not change the scramble', 'bad');
  }
}

// ---- live updates ---------------------------------------------------------------------------

let source = null;
let lostSince = null;

function connect() {
  source?.close();
  source = new EventSource('/api/events');
  source.addEventListener('open', () => {
    const wasLost = lostSince !== null;
    lostSince = null;
    $('conn').hidden = true;
    if (wasLost) {
      refreshState();
      loadSessions().then(loadSolves);
    }
  });
  source.addEventListener('state', (e) => {
    try {
      onSnapshot(JSON.parse(e.data));
    } catch {
      /* ignore a bad event */
    }
  });
  source.addEventListener('solves', (e) => {
    let sid = null;
    try {
      sid = JSON.parse(e.data).session;
    } catch {
      /* refetch anyway */
    }
    if (!sid || sid === (S.snap?.session || S.sessions.current)) loadSolves();
    loadSessions();
  });
  source.addEventListener('error', () => {
    if (lostSince === null) lostSince = performance.now();
    if (source.readyState === EventSource.CLOSED) setTimeout(connect, 2000);
  });
}

// Shown only when the connection has been gone a while; short drops pass quietly.
setInterval(() => {
  $('conn').hidden = !(lostSince !== null && performance.now() - lostSince > 3000);
}, 500);

async function refreshState() {
  try {
    onSnapshot(await api('GET', '/api/state'));
  } catch {
    /* events will bring it */
  }
}

// ---- camera ---------------------------------------------------------------------------------

// The stream runs only while the timer view shows (the solve page has its own video).
const camera = { on: false, retry: null };

function cameraLoad() {
  const img = $('camera');
  const bust = CAMERA_URL.startsWith('data:') ? '' : `${CAMERA_URL.includes('?') ? '&' : '?'}t=${Date.now()}`;
  img.src = CAMERA_URL + bust;
}

function setCamera(on) {
  if (on === camera.on) return;
  camera.on = on;
  clearTimeout(camera.retry);
  if (on) cameraLoad();
  else $('camera').removeAttribute('src');
}

function startCamera() {
  const img = $('camera');
  const card = $('camera-card');
  img.addEventListener('load', () => card.classList.remove('off'));
  img.addEventListener('error', () => {
    if (!camera.on) return;
    card.classList.add('off');
    clearTimeout(camera.retry);
    camera.retry = setTimeout(() => camera.on && cameraLoad(), 3000);
  });
}

// ---- start ----------------------------------------------------------------------------------

function bindStatic() {
  $('scr-prev').prepend(icon('chevron-left', 18));
  $('scr-next').prepend(icon('chevron-right', 18));
  $('scr-prev').addEventListener('click', () => scramble('prev'));
  $('scr-next').addEventListener('click', () => scramble('next'));
  $('settings-btn').append(icon('sliders'));
  $('keys-btn').append(icon('keyboard'));
  $('settings-btn').addEventListener('click', openSettings);
  $('cancel-btn').addEventListener('click', () => send('escape'));
  $('keys-btn').addEventListener('click', openKeys);
  $('session-btn').append(icon('chevron-down', 14));
  $('session-btn').addEventListener('click', openMenu);
  document.addEventListener('pointerdown', (e) => {
    if (menu && !e.target.closest('.menu, #session-btn')) closeMenu();
  });
  document.addEventListener('keydown', onKeyDown);
  document.addEventListener('keyup', onKeyUp);
  document.addEventListener('pointerdown', onPointerDown);
  document.addEventListener('pointerup', onPointerUp);
  document.addEventListener('pointercancel', onPointerUp);
  window.addEventListener('blur', () => {
    // A key held while the window lost focus never sends its keyup: cancel, never start.
    if (pressOut && ['holding', 'ready'].includes(phase())) send('escape');
  });
  window.addEventListener('hashchange', route);
}

async function init() {
  bindStatic();
  startCamera();
  try {
    S.cube = new CubeModel(await api('GET', '/api/cube'));
  } catch {
    toast('Could not load the cube model', 'bad');
  }
  await refreshState();
  await loadSessions();
  await loadSolves();
  connect();
  route();
  requestAnimationFrame(tick);
}

init();
