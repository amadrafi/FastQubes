// ?mock: the whole API faked in the browser, so the page can be built and tried without the
// Python server. Timer rules as in docs/design/timer-app.md; solves are real recorded solves
// (solves.json here, made from runs/solves) with made-up times, sessions and penalties.
// ?mock&video=<url> gives the newest solve that video, to try the video sync. ?mock&ends=failed
// (or verified, unsure) says how healing ends. ?mock&welcome has not been told how to heal, as an app
// opened for the first time.

import { CubeModel } from '../cube3d';
import CUBE from './cube.json';
import TEMPLATES from './solves.json';

const realFetch = window.fetch.bind(window);
const model = new CubeModel(CUBE);
const SOLVED = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
const params = new URLSearchParams(location.search);
const VIDEO = params.get('video');
const ENDS = params.get('ends') || 'unsure'; // as most real ones end

// ---- camera placeholder ---------------------------------------------------------------------

function cameraImage() {
  const c = document.createElement('canvas');
  c.width = 960;
  c.height = 540;
  const g = c.getContext('2d');
  g.fillStyle = '#1d1c1a';
  g.fillRect(0, 0, 960, 540);
  g.fillStyle = '#2a2825';
  g.fillRect(0, 380, 960, 160);
  // a cube seen from above, roughly
  const cols = ['#e8c53a', '#d8433d', '#2b9e5f', '#ecebe6', '#ea7826', '#2d66c9'];
  g.save();
  g.translate(480, 270);
  g.rotate(-0.25);
  g.fillStyle = '#0c0c0c';
  g.fillRect(-96, -96, 192, 192);
  for (let i = 0; i < 9; i++) {
    g.fillStyle = cols[(i * 5 + 1) % 6];
    g.fillRect(-90 + (i % 3) * 61, -90 + Math.floor(i / 3) * 61, 55, 55);
  }
  g.strokeStyle = '#46c27a';
  g.lineWidth = 3;
  g.strokeRect(-112, -112, 224, 224);
  g.restore();
  g.fillStyle = '#6e6b65';
  g.font = '500 20px -apple-system, sans-serif';
  g.fillText('mock camera', 24, 40);
  return c.toDataURL('image/jpeg', 0.85);
}
window.MLCUBE_MOCK = { camera: cameraImage() };

// ---- scrambles ------------------------------------------------------------------------------

function randomScramble() {
  const faces = ['R', 'L', 'U', 'D', 'F', 'B'];
  const axis = { R: 0, L: 0, U: 1, D: 1, F: 2, B: 2 };
  const out = [];
  let last = null, before = null;
  while (out.length < 20) {
    const f = faces[Math.floor(Math.random() * 6)];
    if (f === last) continue;
    if (before && axis[f] === axis[last] && f === before) continue;
    out.push(f + ['', "'", '2'][Math.floor(Math.random() * 3)]);
    before = last;
    last = f;
  }
  return out.join(' ');
}

const scrambles = [];
let scrIndex = -1;
function nextScramble() {
  scrIndex++;
  if (scrIndex >= scrambles.length) {
    const text = randomScramble();
    scrambles.push({ text, state: model.states(SOLVED, text.split(' ')).pop() });
  }
  resetCheck();
}

// ---- sessions and solves --------------------------------------------------------------------

const sessions = [
  { id: 'legacy', name: 'Before timer', created: '2026-12-15T09:00:00' },
  { id: 's1', name: '3x3 practice', created: '2026-12-18T10:00:00' },
  { id: 's2', name: 'Warm-up', created: '2026-12-19T08:30:00' },
];
let current = 's1';
let solves = [];
let serial = 0;
const healed = TEMPLATES.map((t, i) => (t.stages ? i : -1)).filter((i) => i >= 0);

function addSolve(session, when, opts) {
  serial++;
  const id = `solve_${when.toISOString().replace(/[-:T]/g, '').slice(0, 14).replace(/(\d{8})(\d{6})/, '$1_$2')}${String(serial).padStart(2, '0')}`;
  const s = { id, session, when: when.toISOString(), healing: false, video: null, inspection: null, ...opts };
  solves.push(s);
  return s;
}

(function seed() {
  let t = new Date('2026-12-17T13:00:00').getTime();
  TEMPLATES.forEach((tp, i) => {
    addSolve('legacy', new Date(t + i * 140000), { template: i, time: null, penalty: '', start_check: null });
  });
  t = new Date('2026-12-19T10:00:00').getTime();
  for (let i = 0; i < 27; i++) {
    const template = i % 3 === 0 ? healed[i % healed.length] : i % TEMPLATES.length;
    const tp = TEMPLATES[template];
    const penalty = i === 6 ? 'DNF' : i === 11 || i === 19 ? '+2' : '';
    addSolve('s1', new Date(t + i * 95000), {
      template,
      time: Math.round((tp.time + (Math.random() - 0.5) * 0.4) * 1000) / 1000,
      penalty,
      inspection: 6 + Math.random() * 6,
      start_check: { mode: 'scramble', status: i % 9 === 4 ? 'unchecked' : 'ok', note: i % 9 === 4 ? 'started before the check' : 'top face matches' },
    });
  }
  t = new Date('2026-12-19T15:40:00').getTime();
  for (let i = 0; i < 3; i++) {
    const template = healed[i % healed.length];
    addSolve('s2', new Date(t + i * 60000), { template, time: TEMPLATES[template].time, penalty: '', start_check: { mode: 'scramble', status: 'ok', note: 'top face matches' } });
  }
  const newest = solves.filter((s) => s.session === 's1').pop();
  if (VIDEO) newest.video = VIDEO;
  // Healing states: most verified, some unsure, a failed one, one healed with older models, one
  // asked for (healing runs only when asked, or for every new solve), the newest never healed.
  solves.forEach((s, i) => {
    const tp = TEMPLATES[s.template];
    if (s.penalty === 'DNF') s.status = null;
    else if (!tp.solved) s.status = i % 4 === 0 ? 'failed' : 'unsure';
    else s.status = i % 5 === 2 ? 'unsure' : 'verified';
  });
  const legacy = solves.filter((s) => s.session === 'legacy');
  legacy[0].status = 'queued';
  legacy[0].asked = 1;
  legacy[1].stale = true;
  const mine = solves.filter((s) => s.session === 's1' && s.penalty !== 'DNF');
  mine.slice(-2).forEach((s) => (s.status = null));
  mine.slice(-3, -2).forEach((s) => (s.status = 'failed'));
})();

// The queue: one solve at a time, first asked first: queued -> reading (timed solves: they have a
// video) -> healing -> its end state, with progress as ui/healer.py reports it (the stage's
// fraction and text, time spent without pauses, a rough time left, each waiting solve's place).
const WAITING = ['queued', 'reading', 'healing'];
const STAGE_SECONDS = { reading: 14, healing: 18 };
let job = null; // {id, stage, stages, began, stopped, stoppedAt, spent, overall}

const inAttempt = () => ['inspecting', 'holding', 'ready', 'running'].includes(phase);
const hasVideo = (s) => s.time !== null && s.time !== undefined;

function queueOrder() {
  const busy = solves.filter((s) => WAITING.includes(s.status));
  return [...busy.filter((s) => s.status !== 'queued'), ...busy.filter((s) => s.status === 'queued').sort((a, b) => (a.asked || 0) - (b.asked || 0))];
}

function took(j, t) {
  return Math.max(0, t - j.began - j.stopped - (j.stoppedAt !== null ? t - j.stoppedAt : 0));
}

function runQueue() {
  const t = now();
  const paused = inAttempt();
  if (job) {
    if (paused && job.stoppedAt === null) job.stoppedAt = t;
    if (!paused && job.stoppedAt !== null) {
      job.stopped += t - job.stoppedAt;
      job.stoppedAt = null;
    }
    const s = solves.find((x) => x.id === job.id);
    if (!s || !WAITING.includes(s.status)) job = null; // deleted, or a DNF meanwhile
    else if (took(job, t) >= STAGE_SECONDS[job.stage]) {
      if (job.stage === 'reading') {
        s.status = 'healing';
        job = { ...job, stage: 'healing', began: t, stopped: 0, stoppedAt: null, spent: took(job, t) };
      } else {
        s.status = TEMPLATES[s.template].solved ? ENDS : s.retry ? 'unsure' : 'failed';
        s.marks = {};
        s.retried = !!s.retry;
        s.stale = false;
        job = null;
      }
      emit();
      emitSolves();
    }
  }
  if (!job && !paused) {
    const next = queueOrder()[0];
    if (next) {
      next.status = hasVideo(next) ? 'reading' : 'healing';
      job = { id: next.id, stage: next.status, stages: hasVideo(next) ? ['reading', 'healing'] : ['healing'], began: t, stopped: 0, stoppedAt: null, spent: 0, overall: 0 };
      emit();
      emitSolves();
    }
  }
}
setInterval(runQueue, 250);

// The stage's fraction and text, as offline.reread and heal.heal tell them.
function stageProgress(j, t) {
  const f = Math.min(took(j, t) / STAGE_SECONDS[j.stage], 1);
  if (j.stage === 'reading') {
    const frames = 1500;
    return f < 0.9 ? [f, `frame ${Math.round((f / 0.9) * frames)} of ${frames}`] : [0.9, 'finding the moves and colours'];
  }
  if (f >= 0.5) return [f, `verifying · pass ${1 + Math.floor((f - 0.5) * 5.9)} of 3 · from the live moves`]; // there is an answer: others are tried
  const of = 46;
  return [f, `pass ${1 + Math.floor(f * 5.9)} of 3 · stretch ${Math.max(1, Math.round(((f * 5.9) % 1) * of))} of ${of}`];
}

// HealQueue._stage_left: what usually remains, then more and more what the rate says.
function stageLeft(stage, f, tk) {
  if (f >= 1) return 0;
  const expect = STAGE_SECONDS[stage];
  const usual = Math.max(expect * (1 - f), expect - tk, 0.1 * expect);
  if (f < 0.02 || tk < 2) return usual;
  const w = Math.min(f / 0.3, 1);
  return w * tk * (1 - f) / f + (1 - w) * usual;
}

function summary(s) {
  const tp = TEMPLATES[s.template];
  return {
    id: s.id,
    when: s.when,
    time: s.time,
    penalty: s.penalty,
    moves: tp.stm ?? tp.moves.length,
    tps: tp.tps,
    solved: tp.solved,
    healed: tp.healed && !!s.status && !(['queued', 'reading', 'healing'].includes(s.status) && !s.before),
    healing: ['queued', 'reading', 'healing'].includes(s.status),
    status: s.status || null,
    can_heal: s.penalty !== 'DNF',
    heal_stale: !!s.stale && ['verified', 'unsure', 'failed'].includes(s.status),
    video: !!s.video,
  };
}

function healingOf(s, tp) {
  if (!s.status) return null; // never healed: healing runs only when asked
  if (['queued', 'reading', 'healing'].includes(s.status)) return s.before ? tp.record.healing || null : null;
  const verification = s.status === 'verified' ? { checkpoints: 7, stickers: 418, contradictions: 0, margin: 21.4 } : { checkpoints: 5, stickers: 260, contradictions: 2, margin: 3.1 };
  return { ...(tp.record.healing || {}), status: s.status, source: s.video ? 'video' : 'live', models: s.stale ? 'turn_v6 + seq_v4 + heal 4.0' : 'turn_v6 + seq_v4 + heal 4.1',
    retried: !!s.retried,
    note: s.status === 'failed' ? 'could not be matched to a solved cube' : (tp.record.healing?.note || 'solved after 4 fixes'), verification: s.status === 'failed' ? null : verification };
}

// Three moments spread over the solve, as analytics/doubts.py picks them.
function doubts(s, moves) {
  if (!['verified', 'unsure'].includes(s.status)) return null;
  const at = s.status === 'unsure' && moves.length > 11 ? [0.16, 0.5, 0.83] : [];
  return { wide: 0, moments: at.map((share, i) => {
    const first = Math.floor(share * moves.length), last = first + (i % 2);
    return { start: moves[first].start, end: moves[last].end, first, last, mark: s.marks?.[moves[first].start] ?? null };
  }) };
}

function detail(s) {
  const tp = TEMPLATES[s.template];
  const all = whole(s, tp);
  const end = WAITING.includes(s.status) ? s.before : s.status;
  if (tp.read && !['verified', 'unsure'].includes(end)) { // the moves as read, until it is healed
    Object.assign(all, { moves: tp.read ?? tp.moves, changes: null, stages: null, solved: false, healed: false, outcome: { solved: false, out_of_place: 23 } });
  }
  return { ...all, doubts: all.healed ? doubts(s, all.moves) : null };
}

function whole(s, tp) {
  const check = s.start_check;
  return {
    ...summary(s),
    heal_why_not: s.penalty === 'DNF' ? 'the solve is marked not solved (DNF)' : null,
    record: { ...tp.record, time: s.time, penalty: s.penalty, scramble: tp.scramble, session: s.session, inspection: s.inspection, start_check: check, video: s.video, healing: healingOf(s, tp) },
    held_state: tp.held_state,
    moves: tp.moves,
    read: tp.read,
    changes: tp.changes,
    outcome: tp.outcome,
    stages: tp.stages,
    stats: tp.stats,
    video: s.video,
    video_offset: s.video ? s.inspection ?? 0.4 : null,
    scramble: tp.scramble,
    start_check: check,
  };
}

// WCA averages: drop ceil(5%) each side (1 for ao5/ao12); DNF is the worst; too many DNFs: DNF.
function result(s) {
  if (s.time === null) return null;
  return s.penalty === 'DNF' ? Infinity : s.time + (s.penalty === '+2' ? 2 : 0);
}
function average(list) {
  const n = list.length;
  const cut = Math.ceil(n * 0.05);
  const sorted = [...list].sort((a, b) => a - b);
  const kept = sorted.slice(cut, n - cut);
  if (kept.some((x) => !Number.isFinite(x))) return 'DNF';
  return kept.reduce((a, b) => a + b, 0) / kept.length;
}
function stats(list) {
  const res = list.map(result).filter((x) => x !== null); // oldest first
  const out = { count: res.length, best: null, worst: null, mean: null };
  const fin = res.filter(Number.isFinite);
  if (fin.length) {
    out.best = Math.min(...fin);
    out.mean = fin.reduce((a, b) => a + b, 0) / fin.length;
  }
  if (res.length) out.worst = res.some((x) => !Number.isFinite(x)) ? 'DNF' : Math.max(...res);
  for (const n of [5, 12, 50, 100]) {
    out[`ao${n}`] = null;
    out[`best_ao${n}`] = null;
    if (res.length < n) continue;
    let best = null;
    for (let i = n; i <= res.length; i++) {
      const a = average(res.slice(i - n, i));
      if (a !== 'DNF' && (best === null || best === 'DNF' || a < best)) best = a;
      else if (best === null) best = a;
    }
    out[`ao${n}`] = average(res.slice(-n));
    out[`best_ao${n}`] = best;
  }
  return out;
}

// ---- the timer ------------------------------------------------------------------------------

const settings = { inspection: false, hold_time: 0.3, start_mode: 'scramble', solve_display: 'camera', camera: null, view: 'overhead', video_gb: 5, heal_mode: params.has('welcome') ? null : 'manual',
  theme: params.get('theme') || 'system', glass: params.get('glass') !== 'solid', reduce_motion: params.has('still') };
let phase = 'idle';
let back = 'idle'; // where a released hold goes back to
let holdAt = null, inspAt = null, runAt = null, pressedIdle = false;
let timerResult = null, inspectionUsed = null, inspPenalty = '';
let lastSolve = null;
const live = { moves: [], tps: 0, up: 'yellow', front: 'green', fps: 59.9, camera: 'ok' };
let check = { mode: 'scramble', status: 'waiting', note: '', scan: null };
let checkTimer = null;
let attempts = 0;

const now = () => performance.now() / 1000;

function resetCheck() {
  clearTimeout(checkTimer);
  attempts++;
  check = { mode: settings.start_mode, status: 'waiting', note: 'reading the top face', scan: null };
  if (settings.start_mode === 'scan' || attempts % 4 === 0) {
    // every fourth scramble does not match, to show the scan
    checkTimer = setTimeout(() => {
      if (settings.start_mode === 'scan') return startScan();
      check = { ...check, status: 'mismatch', note: 'the top face fits none of the 24 holds' };
      emit();
      checkTimer = setTimeout(startScan, 1800);
    }, 1200);
  } else {
    checkTimer = setTimeout(() => {
      check = { ...check, status: 'ok', note: 'top face matches (yellow on top)' };
      emit();
    }, 1400);
  }
}

function startScan() {
  if (phase !== 'idle' && phase !== 'stopped') return;
  phase = 'scanning';
  const target = scrambles[scrIndex].state;
  const facelets = new Array(54).fill(null);
  const faces = { U: 0, R: 0, F: 0, D: 0, L: 0, B: 0 };
  const order = 'URFDLB';
  const names = { U: 'white', R: 'red', F: 'green', D: 'yellow', L: 'orange', B: 'blue' };
  let k = 0;
  check = { ...check, status: 'scanning', note: 'scan the cube: the start state comes from the scan', scan: { facelets, faces, message: `show the ${names[order[0]]} face` } };
  emit();
  const stepFace = () => {
    if (phase !== 'scanning') return;
    const f = order[k];
    for (let i = 0; i < 9; i++) facelets[k * 9 + i] = CUBE.colours[target[k * 9 + i]] === undefined ? null : PALE[target[k * 9 + i]];
    faces[f] = 3;
    k++;
    if (k < 6) {
      check = { ...check, scan: { facelets: [...facelets], faces: { ...faces }, message: `show the ${names[order[k]]} face` } };
      emit();
      checkTimer = setTimeout(stepFace, 900);
    } else {
      phase = 'idle';
      check = { mode: settings.start_mode, status: 'ok', note: 'scanned: the scan is this solve’s start', scan: null };
      emit();
    }
  };
  checkTimer = setTimeout(stepFace, 900);
}
const PALE = { U: '#e9e9e4', R: '#c9443c', F: '#2f9a5c', D: '#e0c13c', L: '#e07a2e', B: '#3166c4' };

function press() {
  const t = now();
  switch (phase) {
    case 'idle':
    case 'stopped':
      if (settings.inspection) {
        pressedIdle = true;
        return;
      }
      back = phase;
      phase = 'holding';
      holdAt = t;
      break;
    case 'inspecting':
      back = 'inspecting';
      phase = 'holding';
      holdAt = t;
      break;
    case 'running':
      stop(t);
      break;
    default:
  }
  emit();
}

function release() {
  const t = now();
  switch (phase) {
    case 'idle':
    case 'stopped':
      if (settings.inspection && pressedIdle) {
        pressedIdle = false;
        phase = 'inspecting';
        inspAt = t;
        timerResult = null;
      }
      break;
    case 'holding':
      phase = back;
      break;
    case 'ready':
      phase = 'running';
      runAt = t;
      live.moves = [];
      live.tps = 0;
      if (inspAt !== null) {
        inspectionUsed = t - inspAt;
        inspPenalty = inspectionUsed > 17 ? 'DNF' : inspectionUsed > 15 ? '+2' : '';
      } else {
        inspectionUsed = null;
        inspPenalty = '';
      }
      inspAt = null;
      scheduleMove();
      break;
    default:
  }
  emit();
}

function escape() {
  if (['inspecting', 'holding', 'ready'].includes(phase)) {
    phase = 'idle';
    inspAt = null;
    pressedIdle = false;
    emit();
  } else if (phase === 'idle' || phase === 'stopped' || phase === 'scanning') {
    // as the server: escape while waiting starts the check (or the scan) again
    if (phase === 'scanning') phase = 'idle';
    attempts--;
    resetCheck();
    emit();
  }
}

function stop(t) {
  phase = 'stopped';
  const time = Math.round((t - runAt) * 1000) / 1000;
  timerResult = { time, penalty: inspPenalty };
  const template = healed[Math.floor(Math.random() * healed.length)];
  const s = addSolve(current, new Date(), {
    template,
    time,
    penalty: inspPenalty,
    inspection: inspectionUsed,
    status: null,
    start_check: { mode: check.mode, status: check.status === 'ok' ? 'ok' : 'unchecked', note: check.note },
  });
  lastSolve = s.id;
  if (settings.heal_mode === 'auto' && inspPenalty !== 'DNF') Object.assign(s, { status: 'queued', before: null, asked: Date.now() });
  emitSolves();
  runQueue();
  nextScramble();
}

let moveTimer = null;
function scheduleMove() {
  clearTimeout(moveTimer);
  if (phase !== 'running') return;
  moveTimer = setTimeout(() => {
    if (phase !== 'running') return;
    const pool = ['R', "R'", 'U', "U'", 'F', "F'", 'L', "L'", 'D', 'R2', 'U2', "y'"];
    live.moves.push(pool[Math.floor(Math.random() * pool.length)]);
    live.tps = live.moves.length / Math.max(0.5, now() - runAt);
    scheduleMove();
  }, 120 + Math.random() * 380);
}

// ---- snapshots and events -------------------------------------------------------------------

function queueSnapshot() {
  const t = now();
  const order = queueOrder();
  const round = (v, d) => Math.round(v * 10 ** d) / 10 ** d;
  let progress = null;
  if (job) {
    const tk = took(job, t);
    const [fraction, text] = stageProgress(job, t);
    const left = stageLeft(job.stage, fraction, tk) + (job.stage === 'reading' ? STAGE_SECONDS.healing : 0);
    const elapsed = job.spent + tk;
    job.overall = Math.max(job.overall, Math.min(elapsed / (elapsed + left), 0.999));
    progress = { stage: job.stage, step: text.startsWith('verifying') ? 'verifying' : job.stage, stages: job.stages,
      fraction: round(fraction, 3), overall: round(job.overall, 3), text, elapsed: round(elapsed, 1), left: Math.round(left) };
  }
  let wait = progress ? progress.left : 0;
  const queued = [];
  for (const s of order) {
    if (job && s.id === job.id) continue;
    queued.push({ id: s.id, position: queued.length + 1, wait: Math.round(wait) });
    wait += (hasVideo(s) ? STAGE_SECONDS.reading : 0) + STAGE_SECONDS.healing;
  }
  return { length: order.length, current: job ? job.id : null, stage: job ? job.stage : null,
    paused: order.length > 0 && inAttempt(), progress, queued };
}

function snapshot() {
  const t = now();
  const insp = inspAt !== null && ['inspecting', 'holding', 'ready'].includes(phase) ? t - inspAt : phase === 'stopped' ? inspectionUsed : null;
  return {
    phase,
    timer: {
      elapsed: phase === 'running' ? t - runAt : phase === 'stopped' && timerResult ? timerResult.time : 0,
      inspection: insp,
      inspection_penalty: insp === null ? '' : insp > 17 ? 'DNF' : insp > 15 ? '+2' : '',
      result: phase === 'stopped' ? timerResult : null,
    },
    scramble: { text: scrambles[scrIndex].text, state: scrambles[scrIndex].state, can_prev: scrIndex > 0 },
    check,
    live: { ...live, moves: [...live.moves], up: phase === 'running' ? null : live.up },
    last_solve: lastSolve,
    healing: solves.filter((s) => ['queued', 'reading', 'healing'].includes(s.status)).map((s) => s.id),
    queue: queueSnapshot(),
    settings: { ...settings },
    session: current,
  };
}

const sources = new Set();

class FakeEventSource extends EventTarget {
  constructor(url) {
    super();
    this.url = url;
    this.readyState = 0;
    sources.add(this);
    setTimeout(() => {
      this.readyState = 1;
      this.dispatchEvent(new Event('open'));
      this.send('state', snapshot());
    }, 30);
  }
  send(type, data) {
    if (this.readyState === 1) this.dispatchEvent(new MessageEvent(type, { data: JSON.stringify(data) }));
  }
  close() {
    this.readyState = 2;
    sources.delete(this);
  }
}
FakeEventSource.CONNECTING = 0;
FakeEventSource.OPEN = 1;
FakeEventSource.CLOSED = 2;
window.EventSource = FakeEventSource;

let lastEmit = 0;
function emit() {
  lastEmit = performance.now();
  const snap = snapshot();
  for (const s of sources) s.send('state', snap);
}
function emitSolves() {
  for (const s of sources) s.send('solves', { session: current });
}

setInterval(() => {
  const t = now();
  if (phase === 'holding' && t - holdAt >= settings.hold_time) {
    phase = 'ready';
    emit();
  }
  const since = performance.now() - lastEmit;
  if ((phase === 'running' || phase === 'inspecting') && since > 1000 / 30) emit();
  else if (job && since > 250) emit(); // the healing's progress, a few times a second
  else if (since > 2000) emit();
}, 10);

// ---- the API --------------------------------------------------------------------------------

function json(body, status = 200) {
  return new Response(JSON.stringify(body), { status, headers: { 'Content-Type': 'application/json' } });
}

function sessionList() {
  return {
    current,
    sessions: sessions.map((s) => ({ id: s.id, name: s.name, count: solves.filter((x) => x.session === s.id).length })),
  };
}

// The analytics page's solves: the templates' stages and pauses, with made-up last-layer cases.
const CASES = {
  oll: {
    21: { U: '.D.DDD.D.', B: 'D.D', L: '...', R: '...', F: 'D.D' },
    26: { U: '.DDDDD.D.', B: '...', L: 'D..', R: '..D', F: 'D..' },
    33: { U: '..DDDD..D', B: 'DD.', L: '...', R: '...', F: 'DD.' },
    45: { U: '..DDDD..D', B: '.D.', L: 'D.D', R: '...', F: '.D.' },
  },
  pll: {
    T: { U: 'DDDDDDDDD', B: 'BBL', L: 'RLR', R: 'FRB', F: 'FFL' },
    Ua: { U: 'DDDDDDDDD', B: 'BBB', L: 'RFR', R: 'LRL', F: 'FLF' },
    Jb: { U: 'DDDDDDDDD', B: 'LLF', L: 'BBB', R: 'RRL', F: 'RFF' },
    V: { U: 'DDDDDDDDD', B: 'RFL', L: 'FBB', R: 'FLB', F: 'RRL' },
  },
};

function analysed(s, i, list) {
  const tp = TEMPLATES[s.template];
  const running = (n) => (i + 1 < n ? null : average(list.slice(i + 1 - n, i + 1).map(result)));
  const parts = tp.stages && s.status !== null && s.status !== 'failed' && s.penalty !== 'DNF' ? {
    stages: tp.stages.map((x) => ({ start: x.start, end: x.end, look: x.range[0] < x.range[1] ? x.recognition : null, moves: x.moves })),
    pauses: (tp.stats.pauses || []).map((x) => [x.start, x.end]),
    oll: Object.keys(CASES.oll)[i % 4],
    pll: Object.keys(CASES.pll)[(i * 3) % 4],
    cross_best: 5 + (i % 3),
    rotations: tp.moves.filter((x) => 'xyz'.includes(x.move[0])).length,
  } : null;
  return { id: s.id, when: s.when, time: s.time, penalty: s.penalty, status: s.status || null, inspection: s.inspection,
    can_heal: s.penalty !== 'DNF', ao5: running(5), ao12: running(12), parts };
}

async function handle(method, path, query, body) {
  await new Promise((r) => setTimeout(r, 15 + Math.random() * 25));
  let m;
  if (path === '/api/state') return json(snapshot());
  if (path === '/api/cube') return json(CUBE);
  if (path === '/api/input' && method === 'POST') {
    ({ press, release, escape })[body.action]?.();
    return json({ ok: true });
  }
  if (path === '/api/camera/stop') return json({ ok: true });
  if (path === '/api/scramble' && method === 'POST') {
    if (phase === 'idle' || phase === 'stopped') {
      if (body.action === 'prev' && scrIndex > 0) {
        scrIndex--;
        resetCheck();
      } else if (body.action === 'next') nextScramble();
      if (phase === 'stopped') phase = 'idle';
      emit();
    }
    return json({ ok: true });
  }
  if (path === '/api/settings') {
    if (method === 'POST') {
      Object.assign(settings, body);
      if ('start_mode' in body) resetCheck();
      emit();
    }
    return json({ ...settings });
  }
  if (path === '/api/cameras') return json({ cameras: ['Webcam above the desk', 'FaceTime HD Camera'], name: 'Webcam above the desk' });
  if (path === '/api/storage') return json({ folder: '/Users/you/Library/Application Support/FastQubes/solves', bytes: 1.72e9, video_bytes: 1.64e9 });
  if (path === '/api/storage/open') return json({ ok: true });
  if (path === '/api/sessions' && method === 'GET') return json(sessionList());
  if (path === '/api/sessions' && method === 'POST') {
    const id = `s${Date.now().toString(36)}`;
    sessions.push({ id, name: body.name, created: new Date().toISOString() });
    current = id;
    emit();
    return json({ id, name: body.name, count: 0 });
  }
  if ((m = /^\/api\/sessions\/([^/]+)$/.exec(path))) {
    const s = sessions.find((x) => x.id === m[1]);
    if (!s) return json({ error: 'no such session' }, 404);
    if (method === 'DELETE') {
      sessions.splice(sessions.indexOf(s), 1);
      solves = solves.filter((x) => x.session !== s.id);
      if (!sessions.length) sessions.push({ id: 's1', name: 'Session 1', created: new Date().toISOString() });
      if (current === s.id) current = sessions[sessions.length - 1].id;
      emit();
      return json({ ok: true });
    }
    if (body?.name) s.name = body.name;
    if (body?.current) current = s.id;
    emit();
    return json({ id: s.id, name: s.name });
  }
  if (path === '/api/solves' && method === 'GET') {
    const sid = query.get('session') || current;
    const list = solves.filter((s) => s.session === sid);
    return json({ solves: list.map(summary).reverse(), stats: stats(list) });
  }
  if (path === '/api/analytics') {
    const sid = query.get('session') || current;
    return json({ session: sid, solves: solves.filter((s) => s.session === sid && s.time !== null).map(analysed), cases: CASES });
  }
  if ((m = /^\/api\/solves\/([^/]+)\/heal$/.exec(path)) && method === 'POST') {
    const s = solves.find((x) => x.id === m[1]);
    if (!s) return json({ error: 'no such solve' }, 404);
    if (body?.action === 'stop') {
      if (WAITING.includes(s.status)) s.status = s.before ?? null;
      if (job && job.id === s.id) job = null; // the worker is ended: the next one starts
    } else if (s.penalty === 'DNF') {
      return json({ error: 'the solve is marked not solved (DNF)' }, 400);
    } else if (!WAITING.includes(s.status)) {
      s.retry = s.status === 'failed' || (s.status === 'unsure' && !s.stale);
      s.before = s.status;
      s.status = 'queued';
      s.asked = Date.now();
    }
    runQueue();
    emitSolves();
    emit();
    return json(detail(s));
  }
  if ((m = /^\/api\/solves\/([^/]+)\/marks$/.exec(path)) && method === 'POST') {
    const s = solves.find((x) => x.id === m[1]);
    if (!s) return json({ error: 'no such solve' }, 404);
    s.marks = { ...s.marks, [body.start]: body.mark || null };
    return json(detail(s));
  }
  if ((m = /^\/api\/solves\/([^/]+)$/.exec(path))) {
    const s = solves.find((x) => x.id === m[1]);
    if (!s) return json({ error: 'no such solve' }, 404);
    if (method === 'GET') return json(detail(s));
    if (method === 'POST') {
      s.penalty = body.penalty;
      if (s.penalty === 'DNF' && WAITING.includes(s.status)) s.status = null; // its healing is ended
      if (s.id === lastSolve && timerResult && phase === 'stopped') timerResult = { ...timerResult, penalty: body.penalty };
      emitSolves();
      emit();
      return json(summary(s));
    }
    if (method === 'DELETE') {
      solves.splice(solves.indexOf(s), 1);
      if (lastSolve === s.id) lastSolve = null;
      emitSolves();
      emit();
      return json({ ok: true });
    }
  }
  return json({ error: 'not found' }, 404);
}

window.fetch = (input, init = {}) => {
  const url = new URL(typeof input === 'string' ? input : input.url, location.href);
  if (!url.pathname.startsWith('/api/')) return realFetch(input, init);
  const body = init.body ? JSON.parse(init.body) : null;
  return handle((init.method || 'GET').toUpperCase(), url.pathname, url.searchParams, body);
};

nextScramble();
