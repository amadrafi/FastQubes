// Small shared pieces: DOM helper, icons, time formatting, API calls, dialogs, toasts.

export function h(tag, props = {}, ...children) {
  const el = document.createElement(tag);
  for (const [k, v] of Object.entries(props || {})) {
    if (v === undefined || v === null || v === false) continue;
    if (k === 'class') el.className = v;
    else if (k === 'dataset') Object.assign(el.dataset, v);
    else if (k === 'style' && typeof v === 'object') {
      // Custom properties (--c) are only taken by setProperty.
      for (const [name, val] of Object.entries(v)) {
        if (name.startsWith('--')) el.style.setProperty(name, val);
        else el.style[name] = val;
      }
    }
    else if (k.startsWith('on') && typeof v === 'function') el.addEventListener(k.slice(2), v);
    else if (k === 'html') el.innerHTML = v;
    else if (v === true) el.setAttribute(k, '');
    else el.setAttribute(k, v);
  }
  for (const c of children.flat(Infinity)) {
    if (c === null || c === undefined || c === false) continue;
    el.append(c instanceof Node ? c : document.createTextNode(String(c)));
  }
  return el;
}

const PATHS = {
  'chevron-left': '<path d="M10 3.5 5.5 8l4.5 4.5"/>',
  'chevron-right': '<path d="M6 3.5 10.5 8 6 12.5"/>',
  'chevron-down': '<path d="M4 6l4 4 4-4"/>',
  'chevron-up': '<path d="M4 10l4-4 4 4"/>',
  'arrow-left': '<path d="M13 8H3.5M7.5 4 3.5 8l4 4"/>',
  'arrow-right': '<path d="M3 8h9.5M8.5 4l4 4-4 4"/>',
  sliders:
    '<path d="M2.5 4.5h6M11.5 4.5h2M2.5 11.5h2M7.5 11.5h6"/><circle cx="10" cy="4.5" r="1.5"/><circle cx="6" cy="11.5" r="1.5"/>',
  trash: '<path d="M2.5 4.5h11M6.5 4.5V3h3v1.5M4 4.5l.7 8.5h6.6l.7-8.5"/>',
  play: '<path d="M5 3.2v9.6L12.5 8z" fill="currentColor" stroke="none"/>',
  pause:
    '<rect x="4" y="3.5" width="2.6" height="9" rx=".6" fill="currentColor" stroke="none"/><rect x="9.4" y="3.5" width="2.6" height="9" rx=".6" fill="currentColor" stroke="none"/>',
  'step-back': '<path d="M11.5 4v8L6 8z" fill="currentColor" stroke="none"/><path d="M4.5 4v8"/>',
  'step-forward': '<path d="M4.5 4v8L10 8z" fill="currentColor" stroke="none"/><path d="M11.5 4v8"/>',
  'skip-start': '<path d="M13.5 4v8L9 8zM8.5 4v8L4 8z" fill="currentColor" stroke="none"/><path d="M2.5 4v8"/>',
  check: '<path d="M3.5 8.5 6.5 11.5 12.5 4.5"/>',
  verified: '<circle cx="8" cy="8" r="6.2"/><path d="M5.2 8.3 7.1 10.2 10.9 5.9"/>',
  unsure: '<circle cx="8" cy="8" r="6.2" stroke-dasharray="2.1 2.1"/><path d="M5.2 8.3 7.1 10.2 10.9 5.9"/>',
  clock: '<circle cx="8" cy="8" r="5.8"/><path d="M8 5v3.3l2.1 1.3"/>',
  x: '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7"/>',
  plus: '<path d="M8 3.5v9M3.5 8h9"/>',
  pencil: '<path d="M10.5 3 13 5.5 6 12.5H3.5V10z"/>',
  keyboard:
    '<rect x="1.5" y="4" width="13" height="8.5" rx="1.5"/><path d="M4 7h.01M6.5 7h.01M9 7h.01M11.5 7h.01M5 10h6"/>',
  warn: '<path d="M8 2.5 14 13H2z"/><path d="M8 6.5v3M8 11.2v.01"/>',
  camera: '<rect x="1.5" y="4" width="9.5" height="8" rx="1.5"/><path d="M11 7l3.5-2v6L11 9"/>',
  more: '<circle cx="3.5" cy="8" r="1" fill="currentColor"/><circle cx="8" cy="8" r="1" fill="currentColor"/><circle cx="12.5" cy="8" r="1" fill="currentColor"/>',
};

// A solve's healing state (docs/design/healing-v2.md): waiting in the queue, or how it ended.
// While in the queue the page shows progress from the snapshot's `queue` (queueInfo).
export const HEAL_STATES = {
  queued: { label: 'Queued', title: 'Waiting to be healed', icon: 'clock', busy: true },
  reading: { label: 'Reading the video', title: 'Reading the solve again from its video', progress: true, busy: true },
  healing: { label: 'Healing', title: 'Healing the tracked moves', progress: true, busy: true },
  verified: { label: 'Verified', title: 'Verified: the healed moves start at the checked cube, end solved and fit every colour seen', icon: 'verified' },
  unsure: { label: 'Unsure', title: 'Healed but not verified: another explanation comes close, or some colours disagree', icon: 'unsure' },
  failed: { label: 'Not healed', title: 'No healing reaches a solved cube', icon: 'x' },
};

// ---- healing progress (snapshot `queue`, docs/design/timer-app.md) ---------------------------

// What the queue says of one solve: {kind: 'current', progress, paused} for the one worked on,
// {kind: 'queued', position, wait, paused} for one waiting, or null.
export function queueInfo(queue, id) {
  if (!queue || !id) return null;
  const paused = !!queue.paused;
  if (queue.current === id) return { kind: 'current', progress: queue.progress || null, stage: queue.stage, paused };
  const at = (queue.queued || []).find((x) => x.id === id);
  return at ? { kind: 'queued', position: at.position, wait: at.wait, paused } : null;
}

// The step under way, for people: "Reading video", "Healing", "Verifying".
export const STEP_LABEL = { reading: 'Reading video', healing: 'Healing', verifying: 'Verifying' };

// "pass 2 of 3" out of the healing text "pass 2 of 3 · stretch 41 of 96" (a retry's "try 2 of 3 ·
// pass 2 of 3" whole); '' otherwise.
export function passOf(text) {
  const m = /^(?:try \d+ of \d+ · )?pass \d+ of \d+/.exec(text || '');
  return m ? m[0] : '';
}

export function pct(fraction) {
  return `${Math.floor(Math.max(0, Math.min(1, fraction || 0)) * 100)}%`;
}

// A place in the healing queue: "next", "2nd", "3rd", ...
export function place(n) {
  return n === 1 ? 'next' : ordinal(n);
}

export function ordinal(n) {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? 'th' : { 1: 'st', 2: 'nd', 3: 'rd' }[n % 10] || 'th';
  return `${n}${suffix}`;
}

// Rough seconds as people say them: "a few seconds", "about 40 s", "about 1 min", "about 6 min".
export function roughly(sec) {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return '';
  if (sec < 10) return 'a few seconds';
  if (sec < 55) return `about ${Math.ceil(sec / 10) * 10} s`;
  if (sec < 90) return 'about 1 min';
  return `about ${Math.round(sec / 60)} min`;
}

// Seconds spent, as a clock: "0:42", "2:05".
export function clockText(sec) {
  const s = Math.max(0, Math.floor(sec || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

// A thin bar, `fraction` filled.
export function progressBar(fraction, cls = '') {
  return h('div', { class: `pbar ${cls}`, role: 'progressbar', 'aria-valuemin': '0', 'aria-valuemax': '100', 'aria-valuenow': String(Math.round((fraction || 0) * 100)) },
    h('i', { style: { width: pct(fraction) } }));
}

// A small ring, `fraction` drawn round it (the solve's healing so far).
export function progressRing(fraction, size = 13) {
  const r = 5.6, c = 2 * Math.PI * r;
  const f = Math.max(0, Math.min(1, fraction || 0));
  const span = document.createElement('span');
  span.className = 'icon ring';
  span.setAttribute('aria-hidden', 'true');
  span.innerHTML = `<svg width="${size}" height="${size}" viewBox="0 0 16 16" fill="none" stroke-width="2.2"><circle class="track" cx="8" cy="8" r="${r}"/><circle class="done" cx="8" cy="8" r="${r}" stroke-dasharray="${(f * c).toFixed(2)} ${c.toFixed(2)}" transform="rotate(-90 8 8)" stroke-linecap="round"/></svg>`;
  return span;
}

export function icon(name, size = 16) {
  const span = document.createElement('span');
  span.className = 'icon';
  span.setAttribute('aria-hidden', 'true');
  span.innerHTML = `<svg width="${size}" height="${size}" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.5" stroke-linecap="round" stroke-linejoin="round">${PATHS[name] || ''}</svg>`;
  return span;
}

export function sentence(text) {
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : '';
}

// Seconds -> "9.87", "1:02.34". Singles are truncated to hundredths, as timers do; averages
// are rounded. "DNF" passes through; null/undefined -> "–".
export function fmt(sec, { round = false } = {}) {
  if (sec === 'DNF') return 'DNF';
  if (sec === null || sec === undefined || Number.isNaN(sec)) return '–';
  if (!Number.isFinite(sec)) return 'DNF';
  const cs = round ? Math.round(sec * 100) : Math.floor(sec * 100 + 1e-6);
  const m = Math.floor(cs / 6000);
  const rest = cs - m * 6000;
  const s = Math.floor(rest / 100);
  const c = String(rest % 100).padStart(2, '0');
  return m ? `${m}:${String(s).padStart(2, '0')}.${c}` : `${s}.${c}`;
}

// A timed result as shown: {main, note} e.g. {"14.34", "+"} or {"DNF", "(12.34)"}.
export function fmtResult(time, penalty) {
  if (time === null || time === undefined) return { main: '–', note: '' };
  if (penalty === 'DNF') return { main: 'DNF', note: `(${fmt(time)})` };
  if (penalty === '+2') return { main: fmt(time + 2), note: '+' };
  return { main: fmt(time), note: '' };
}

export function fmtNum(v, digits = 1) {
  return v === null || v === undefined || !Number.isFinite(v) ? '–' : v.toFixed(digits);
}

export async function api(method, path, body) {
  const opts = { method, headers: {} };
  if (body !== undefined) {
    opts.headers['Content-Type'] = 'application/json';
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  if (!res.ok) {
    const err = new Error(`${method} ${path}: ${res.status}`);
    err.said = await res.json().then((r) => r?.error, () => null); // the server's own words
    throw err;
  }
  const text = await res.text();
  return text ? JSON.parse(text) : null;
}

// ---- toasts ---------------------------------------------------------------------------------

export function toast(message, kind = '') {
  let box = document.getElementById('toasts');
  if (!box) {
    box = h('div', { id: 'toasts', class: 'toasts', role: 'status' });
    document.body.append(box);
  }
  const el = h('div', { class: `toast ${kind}` }, message);
  box.append(el);
  setTimeout(() => el.remove(), 3500);
}

// ---- modals ---------------------------------------------------------------------------------

const stack = [];

export function modalOpen() {
  return stack.length > 0;
}

export function closeTopModal() {
  const top = stack[stack.length - 1];
  if (top) top.close(null);
}

// Opens `content` in a centred dialog; returns {el, close(result), result: Promise}.
export function openModal(content, { label = '', width = 420, onClose } = {}) {
  const prevFocus = document.activeElement;
  const box = h('div', { class: 'modal', role: 'dialog', 'aria-modal': 'true', 'aria-label': label, style: { width: `${width}px` } }, content);
  const backdrop = h('div', { class: 'backdrop' }, box);
  let resolve;
  const result = new Promise((r) => (resolve = r));
  const entry = {
    el: box,
    result,
    close(value) {
      const i = stack.indexOf(entry);
      if (i < 0) return;
      stack.splice(i, 1);
      backdrop.remove();
      onClose?.(value);
      resolve(value);
      if (prevFocus && document.contains(prevFocus)) prevFocus.focus({ preventScroll: true });
    },
  };
  backdrop.addEventListener('pointerdown', (e) => {
    if (e.target === backdrop) entry.close(null);
  });
  box.addEventListener('keydown', (e) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      entry.close(null);
    } else if (e.key === 'Tab') trapTab(e, box);
  });
  stack.push(entry);
  document.body.append(backdrop);
  box.tabIndex = -1;
  (box.querySelector('[autofocus]') || box).focus({ preventScroll: true });
  return entry;
}

function trapTab(e, box) {
  const items = [...box.querySelectorAll('button, input, select, textarea, [tabindex="0"]')].filter((x) => !x.disabled);
  if (!items.length) return;
  const first = items[0], last = items[items.length - 1];
  if (e.shiftKey && document.activeElement === first) {
    e.preventDefault();
    last.focus();
  } else if (!e.shiftKey && document.activeElement === last) {
    e.preventDefault();
    first.focus();
  }
}

export function confirmDialog({ title, body = '', confirm = 'Delete', danger = true }) {
  let entry;
  const ok = h('button', { class: `btn ${danger ? 'danger' : 'primary'}`, onclick: () => entry.close(true) }, confirm);
  const content = h(
    'div',
    { class: 'dialog' },
    h('h2', { class: 'dialog-title' }, title),
    body ? h('p', { class: 'dialog-body' }, body) : null,
    h('div', { class: 'dialog-actions' }, h('button', { class: 'btn', onclick: () => entry.close(false) }, 'Cancel'), ok),
  );
  entry = openModal(content, { label: title, width: 400 });
  ok.focus();
  return entry.result.then((v) => v === true);
}

export function promptDialog({ title, value = '', placeholder = '', confirm = 'Save' }) {
  let entry;
  const input = h('input', { class: 'input', type: 'text', value, placeholder, maxlength: 60, spellcheck: 'false' });
  const submit = () => {
    const v = input.value.trim();
    if (v) entry.close(v);
  };
  input.addEventListener('keydown', (e) => {
    if (e.key === 'Enter') {
      e.preventDefault();
      submit();
    }
  });
  const content = h(
    'div',
    { class: 'dialog' },
    h('h2', { class: 'dialog-title' }, title),
    input,
    h('div', { class: 'dialog-actions' }, h('button', { class: 'btn', onclick: () => entry.close(null) }, 'Cancel'), h('button', { class: 'btn primary', onclick: submit }, confirm)),
  );
  entry = openModal(content, { label: title, width: 380 });
  input.focus();
  input.select();
  return entry.result.then((v) => (typeof v === 'string' ? v : null));
}

export function isTyping(target) {
  if (!target || !(target instanceof Element)) return false;
  if (target.isContentEditable) return true;
  const tag = target.tagName;
  if (tag === 'TEXTAREA' || tag === 'SELECT') return true;
  if (tag === 'INPUT') return !['checkbox', 'radio', 'range', 'button', 'submit'].includes(target.type);
  return false;
}
