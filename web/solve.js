// One solve: video next to the 3D cube replaying the tracked moves, timeline with CFOP stage
// bands, the moves (healed or as read), stages table, stats, penalty and delete.

import { Cube3D } from './cube3d.js';
import {
  api, clockText, fmt, fmtNum, fmtResult, h, HEAL_STATES, icon, pct, place, progressBar,
  progressRing, queueInfo, roughly, STEP_LABEL,
} from './ui.js';

const SPEEDS = [0.25, 0.5, 1, 2];
const PAUSE = 0.3; // seconds between moves that count as a pause (analytics/solve.py PAUSE)
const STEP_MS = 200; // how long a stepped move takes to turn on screen

export class SolvePage {
  constructor(root, id, ctx) {
    this.root = root;
    this.id = id;
    this.ctx = ctx;
    this.nb = ctx.neighbours;
    this.detail = null;
    this.list = 'moves'; // 'moves' (healed, best) or 'read'
    this.t = 0;
    this.playing = false;
    this.rate = 1;
    this.pinned = null; // a state index shown exactly after stepping, until time moves on
    this.anim = null;
    this.video = null;
    this.videoOk = false;
    this.cube3d = null;
    this.dragging = false;
    this.current = -2;
    this.alive = true;
    this.queue = ctx.queue ? ctx.queue() : null; // the snapshot's healing queue
    this.queueKey = null;
    this.root.replaceChildren(h('div', { class: 'sp-loading' }, 'Loading solve…'));
    this.load(false);
    this.raf = requestAnimationFrame(() => this.frame());
  }

  destroy() {
    this.alive = false;
    cancelAnimationFrame(this.raf);
    this.cube3d?.destroy();
    if (this.video) {
      this.video.pause();
      this.video.removeAttribute('src');
      this.video.load();
    }
    this.root.replaceChildren();
  }

  reload() {
    this.load(true);
  }

  // A new snapshot's healing queue: the badge and the healing note follow it.
  setQueue(queue) {
    this.queue = queue || null;
    if (!this.detail || !this.healEl) return;
    const key = JSON.stringify(queueInfo(this.queue, this.id));
    if (key === this.queueKey) return;
    this.queueKey = key;
    this.healEl.replaceChildren(this.healNote());
    this.badgeEl.replaceChildren(...[this.healBadge()].filter(Boolean));
  }

  setNeighbours(nb) {
    this.nb = nb;
    if (this.navEl) this.renderNav();
  }

  async load(keep) {
    let d;
    try {
      d = await api('GET', `/api/solves/${this.id}`);
    } catch {
      if (!keep && this.alive) {
        this.root.replaceChildren(h('div', { class: 'sp-missing' },
          h('p', {}, 'This solve could not be loaded. It may have been deleted.'),
          h('button', { class: 'btn', onclick: () => this.ctx.onBack() }, icon('arrow-left', 14), 'Back to the timer')));
      }
      return;
    }
    if (!this.alive) return;
    this.detail = d;
    this._aligned = undefined;
    if (!this.hasDiff()) this.list = 'moves';
    if (!keep || !this.mediaEl) this.buildPage();
    else {
      this.pinned = null; // the move list may have changed under it
      this.renderAll();
    }
    if (!keep) this.seek(this.tMin, false);
  }

  // ---- data -----------------------------------------------------------------------------------

  hasDiff() {
    const d = this.detail;
    if (!d || !d.read) return false;
    if ((d.changes || []).some((c) => c.kind !== 'kept')) return true;
    const a = (d.moves || []).map((m) => m.move).join(' ');
    const b = d.read.map((m) => m.move).join(' ');
    return a !== b;
  }

  prepare() {
    const d = this.detail;
    const list = (this.list === 'read' ? d.read : d.moves) || [];
    this.moves = list.map((m) => ({ ...m, parsed: this.ctx.cube.parse(m.move) }));
    const start = d.held_state || 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';
    this.states = this.ctx.cube.states(start, this.moves.map((m) => m.parsed));
    const rec = d.record || {};
    const duration = typeof d.time === 'number' ? d.time : rec.start != null && rec.end != null ? rec.end - rec.start : 0;
    const first = this.moves.length ? Math.min(...this.moves.map((m) => m.start)) : 0;
    const last = this.moves.length ? Math.max(...this.moves.map((m) => m.end)) : 0;
    this.tMin = Math.min(0, first) - 0.25;
    this.tMax = Math.max(duration, last) + 0.25;
    this.duration = duration;
    this.stages = Array.isArray(d.stages) && d.stages.length ? d.stages : null;
    // Stage of each best move: from the server's index ranges, else from the times. A stage's
    // start is the end of the stage before; its first move comes after `recognition`.
    this.bestStage = (d.moves || []).map((m, i) => this.stageAt(m.start, i));
  }

  stageAt(t, index = null) {
    if (!this.stages) return -1;
    if (index !== null) {
      const k = this.stages.findIndex((s) => Array.isArray(s.range) && index >= s.range[0] && index < s.range[1]);
      if (k >= 0) return k;
    }
    let g = 0;
    this.stages.forEach((s, k) => { if (t >= s.start - 1e-6) g = k; });
    return g;
  }

  // Index of the move under way or last done at t, the state to show, and the turn.
  at(t) {
    if (this.pinned !== null) return { current: this.pinned - 1, state: this.states[this.pinned], turn: null };
    let k = 0;
    while (k < this.moves.length && this.moves[k].start <= t) k++;
    const m = this.moves[k - 1];
    if (m && t < m.end && m.parsed) {
      const f = Math.max(0, Math.min(1, (t - m.start) / Math.max(1e-3, m.end - m.start)));
      return { current: k - 1, state: this.states[k - 1], turn: { ...m.parsed, fraction: f }, partial: true };
    }
    return { current: k - 1, state: this.states[k], turn: null };
  }

  // ---- building -------------------------------------------------------------------------------

  buildPage() {
    this.prepare();
    this.headEl = h('header', { class: 'sp-head' });
    this.infoEl = h('div', { class: 'sp-info' });
    this.mediaEl = this.buildMedia();
    this.transportEl = this.buildTransport();
    this.timelineEl = h('div', { class: 'tl', tabindex: '-1' });
    this.movesEl = h('section', { class: 'card sp-moves' });
    this.stagesEl = h('section', { class: 'card sp-stages' });
    this.statsEl = h('section', { class: 'card sp-stats' });
    this.root.replaceChildren(h('div', { class: 'solve-page' },
      this.headEl, this.infoEl, this.mediaEl, this.transportEl, this.timelineEl, this.movesEl,
      h('div', { class: 'sp-grid' }, this.stagesEl, this.statsEl)));
    this.bindTimeline();
    this.renderAll();
    this.root.scrollTop = 0;
  }

  renderAll() {
    this.prepare();
    this.renderHead();
    this.renderInfo();
    this.renderTimeline();
    this.renderMoves();
    this.renderStages();
    this.renderStats();
    this.current = -2;
    this.draw(true);
  }

  buildMedia() {
    const d = this.detail;
    const cubePanel = h('div', { class: 'card sp-cube' });
    const canvas = h('canvas', { class: 'cube-canvas', 'aria-label': '3D cube replaying the solve' });
    cubePanel.append(canvas, h('div', { class: 'cube-hint' }, 'Drag to turn · double-click to reset'));
    this.cube3d = new Cube3D(canvas, this.ctx.cube);
    let videoPanel;
    if (d.video) {
      this.video = h('video', { class: 'sp-video-el', src: d.video, preload: 'auto', playsinline: true, muted: true });
      this.video.muted = true;
      this.video.addEventListener('loadedmetadata', () => {
        this.videoOk = true;
        this.video.playbackRate = this.rate;
        this.seek(this.t, false);
        if (this.playing) this.video.play().catch(() => this.setPlaying(false));
      });
      this.video.addEventListener('error', () => {
        this.videoOk = false;
        videoPanel.classList.add('failed');
      });
      this.video.addEventListener('ended', () => this.setPlaying(false));
      this.video.addEventListener('pause', () => {
        if (this.playing && !this.dragging && this.videoOk) this.setPlaying(false);
      });
      videoPanel = h('div', { class: 'card sp-video' }, this.video, h('div', { class: 'video-failed' }, 'The video could not be loaded'));
      this.video.addEventListener('click', () => this.toggle());
    }
    if (!d.video) cubePanel.append(h('div', { class: 'no-video-note' }, 'No video was recorded for this solve.'));
    return h('div', { class: `sp-media ${d.video ? '' : 'no-video'}` }, videoPanel || null, cubePanel);
  }

  buildTransport() {
    const btn = (name, label, onclick, extra = {}) => h('button', { class: 'btn icon-only ghost', 'aria-label': label, title: label, onclick, ...extra }, icon(name));
    this.playBtn = h('button', { class: 'btn icon-only play', 'aria-label': 'Play (Space)', title: 'Play (Space)', onclick: () => this.toggle() }, icon('play'));
    this.timeEl = h('span', { class: 'sp-clock' });
    this.speedEl = h('div', { class: 'seg small', role: 'radiogroup', 'aria-label': 'Speed' });
    this.renderSpeed();
    return h('div', { class: 'sp-transport' },
      btn('skip-start', 'To the start (Home)', () => this.seek(this.tMin)),
      btn('step-back', 'Previous move (←)', () => this.step(-1)),
      this.playBtn,
      btn('step-forward', 'Next move (→)', () => this.step(1)),
      this.timeEl,
      h('span', { class: 'grow' }),
      h('span', { class: 'sp-label' }, 'Speed'),
      this.speedEl);
  }

  renderSpeed() {
    const focused = this.speedEl.contains(document.activeElement);
    this.speedEl.replaceChildren(...SPEEDS.map((s, i) => h('button', {
      class: s === this.rate ? 'on' : '', role: 'radio', 'aria-checked': s === this.rate ? 'true' : 'false',
      title: `${s}× (${i + 1})`, onclick: () => this.setRate(s),
    }, `${s}×`)));
    if (focused) this.speedEl.querySelector('.on')?.focus();
  }

  renderHead() {
    const d = this.detail;
    const timed = typeof d.time === 'number';
    const res = timed ? fmtResult(d.time, d.penalty) : { main: fmt(this.duration), note: '' };
    const when = d.when ? new Date(d.when) : null;
    const whenText = when && !Number.isNaN(when.getTime())
      ? when.toLocaleString(undefined, { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' })
      : '';
    const outcome = d.outcome || {};
    let verdict;
    if (outcome.solved === true) verdict = h('span', { class: 'verdict ok' }, icon('check', 14), 'Tracked moves reach solved');
    else if (outcome.solved === false) verdict = h('span', { class: 'verdict bad' }, icon('warn', 14), `Not solved by the tracked moves${outcome.out_of_place ? ` · ${outcome.out_of_place} stickers out of place` : ''}`);
    else verdict = h('span', { class: 'verdict' }, 'No start state: moves not checked');
    this.badgeEl = h('span', { class: 'heal-badge-slot' }, this.healBadge());
    const meta = [this.nb?.number ? `Solve ${this.nb.number}` : null, whenText, this.ctx.sessionName()].filter(Boolean).join(' · ');
    this.navEl = h('div', { class: 'sp-nav' });
    this.renderNav();
    this.headEl.replaceChildren(
      h('button', { class: 'btn ghost back', onclick: () => this.ctx.onBack(), title: 'Back to the timer (Esc)' }, icon('arrow-left', 14), 'Timer'),
      h('div', { class: 'sp-title' },
        h('div', { class: 'sp-time-row' },
          h('span', { class: `sp-time ${d.penalty === 'DNF' ? 'dnf' : ''}` }, res.main),
          res.note ? h('span', { class: 'sp-time-note' }, d.penalty === '+2' ? `${fmt(d.time)} + 2` : res.note) : null,
          timed ? null : h('span', { class: 'sp-time-note' }, 'tracked, not timed'),
          verdict,
          this.badgeEl),
        h('div', { class: 'sp-meta' }, meta)),
      h('div', { class: 'sp-actions' },
        timed ? this.ctx.penaltyControl(d.penalty || '', (p) => this.ctx.onPenalty(this.id, p)) : null,
        this.navEl,
        h('button', { class: 'btn icon-only ghost danger-hover', title: 'Delete this solve (Ctrl+Z)', 'aria-label': 'Delete this solve', onclick: () => this.ctx.onDelete(this.id) }, icon('trash'))));
  }

  // The healing badge: how far the healing of this solve has got, its place in the queue, or
  // how it ended.
  healBadge() {
    const d = this.detail;
    const info = queueInfo(this.queue, this.id);
    if (info?.kind === 'current') {
      const p = info.progress;
      const title = info.paused ? 'Healing pauses while you solve' : p?.text || HEAL_STATES.healing.title;
      const what = p ? `${STEP_LABEL[p.step] || 'Healing'} · ${pct(p.overall)}` : STEP_LABEL[info.stage] || 'Healing';
      return h('span', { class: 'heal-badge busy', title }, progressRing(p?.overall || 0, 12), what);
    }
    if (info?.kind === 'queued') {
      return h('span', { class: 'heal-badge queued', title: HEAL_STATES.queued.title }, icon('clock', 14), `Queued · ${place(info.position)}`);
    }
    const state = HEAL_STATES[d.status];
    if (!state) return null;
    return h('span', { class: `heal-badge ${d.status}`, title: state.title },
      state.progress ? progressRing(0, 12) : icon(state.icon, 14), state.label);
  }

  renderNav() {
    const nb = this.nb || {};
    this.navEl.replaceChildren(
      h('button', { class: 'btn icon-only ghost', title: 'Newer solve (↑)', 'aria-label': 'Newer solve', disabled: !nb.newer, onclick: () => nb.newer && this.ctx.onOpen(nb.newer) }, icon('chevron-up')),
      h('button', { class: 'btn icon-only ghost', title: 'Older solve (↓)', 'aria-label': 'Older solve', disabled: !nb.older, onclick: () => nb.older && this.ctx.onOpen(nb.older) }, icon('chevron-down')));
  }

  renderInfo() {
    const d = this.detail;
    const check = d.start_check || d.record?.start_check;
    const items = [];
    items.push(h('div', { class: 'info-item scramble-item' }, h('span', { class: 'info-key' }, 'Scramble'), h('span', { class: 'info-val mono' }, d.scramble || d.record?.scramble || '–')));
    if (check) {
      const mode = check.mode === 'scan' ? 'scan' : 'scramble';
      const status = { ok: 'Checked', mismatch: 'Does not match', unchecked: 'Not checked' }[check.status] || check.status;
      items.push(h('div', { class: 'info-item' }, h('span', { class: 'info-key' }, 'Start'),
        h('span', { class: `info-val check-${check.status}` }, `${status}${check.note ? `: ${check.note}` : ''} (${mode})`)));
    }
    if (typeof d.record?.inspection === 'number') {
      items.push(h('div', { class: 'info-item' }, h('span', { class: 'info-key' }, 'Inspection'), h('span', { class: 'info-val' }, `${d.record.inspection.toFixed(1)} s`)));
    }
    this.infoEl.replaceChildren(...items);
  }

  // ---- timeline -------------------------------------------------------------------------------

  x(t) {
    return ((t - this.tMin) / (this.tMax - this.tMin)) * 100;
  }

  renderTimeline() {
    const tl = this.timelineEl;
    const pct = (t) => `${this.x(t)}%`;
    const width = (a, b) => `${Math.max(0, this.x(b) - this.x(a))}%`;
    const bands = h('div', { class: 'tl-stages' });
    if (this.stages) {
      this.stages.forEach((s, i) => {
        bands.append(h('div', {
          class: `tl-stage s${i % 2}`, dataset: { i: String(i) },
          style: { left: pct(s.start), width: width(s.start, s.end) },
          title: `${s.name}: ${fmtNum(s.end - s.start, 2)} s (recognition ${fmtNum(s.recognition, 2)} s), ${s.moves} moves`,
        }, h('span', {}, s.name)));
      });
    } else {
      bands.append(h('div', { class: 'tl-nostages' }, this.detail.outcome?.solved === false ? 'No CFOP stages: the moves do not reach solved' : 'No CFOP stages'));
    }
    const track = h('div', { class: 'tl-track' });
    let lastEnd = null;
    for (const m of this.moves) {
      if (lastEnd !== null && m.start - lastEnd > PAUSE) {
        track.append(h('div', { class: 'tl-pause', style: { left: pct(lastEnd), width: width(lastEnd, m.start) }, title: `Pause ${fmtNum(m.start - lastEnd, 2)} s` }));
      }
      lastEnd = lastEnd === null ? m.end : Math.max(lastEnd, m.end);
    }
    const kinds = this.changeKinds();
    this.moves.forEach((m, i) => {
      track.append(h('div', { class: `tl-move ${kinds[i] || ''}`, style: { left: pct(m.start), width: width(m.start, m.end) } }));
    });
    if (typeof this.duration === 'number' && this.duration > 0) {
      track.append(h('div', { class: 'tl-mark', style: { left: pct(0) }, title: 'Timer start' }));
      track.append(h('div', { class: 'tl-mark', style: { left: pct(this.duration) }, title: 'Timer stop' }));
    }
    const axis = h('div', { class: 'tl-axis' });
    const span = this.tMax - this.tMin;
    const every = span > 60 ? 10 : span > 24 ? 5 : span > 10 ? 2 : 1;
    for (let s = Math.ceil(this.tMin / every) * every; s <= this.tMax; s += every) {
      axis.append(h('span', { style: { left: pct(s) } }, `${s}s`));
    }
    this.headLine = h('div', { class: 'tl-head' });
    this.hoverEl = h('div', { class: 'tl-hover', hidden: true });
    tl.replaceChildren(bands, track, axis, this.headLine, this.hoverEl);
    this.bandEls = [...bands.querySelectorAll('.tl-stage')];
  }

  bindTimeline() {
    const tl = this.timelineEl;
    const timeAt = (e) => {
      const r = tl.getBoundingClientRect();
      const f = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
      return this.tMin + f * (this.tMax - this.tMin);
    };
    let resume = false;
    tl.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      tl.setPointerCapture(e.pointerId);
      this.dragging = true;
      resume = this.playing;
      if (this.playing) this.setPlaying(false);
      this.seek(timeAt(e));
      this.hoverEl.hidden = true;
    });
    tl.addEventListener('pointermove', (e) => {
      const t = timeAt(e);
      if (this.dragging) return this.seek(t);
      this.showHover(e, t);
    });
    const end = () => {
      if (!this.dragging) return;
      this.dragging = false;
      if (resume) this.setPlaying(true);
    };
    tl.addEventListener('pointerup', end);
    tl.addEventListener('pointercancel', end);
    tl.addEventListener('pointerleave', () => (this.hoverEl.hidden = true));
  }

  showHover(e, t) {
    const r = this.timelineEl.getBoundingClientRect();
    const near = this.moves.find((m) => Math.abs(((m.start - t) / (this.tMax - this.tMin)) * r.width) < 5 || (t >= m.start && t <= m.end));
    this.hoverEl.textContent = `${fmtNum(t, 2)} s${near ? ` · ${near.move}` : ''}`;
    this.hoverEl.style.left = `${e.clientX - r.left}px`;
    this.hoverEl.hidden = false;
  }

  // ---- moves ----------------------------------------------------------------------------------

  // Healing's change list lined up with the best moves: [{change, index}] where index is the
  // best move it became (null: removed, or cancelled out). Healed moves are tidied, so several
  // changes can make one move (U' U' -> U2) or none (U U'). null when they do not line up.
  alignedChanges() {
    if (this._aligned !== undefined) return this._aligned;
    this._aligned = null;
    const ch = this.detail.changes;
    const best = (this.detail.moves || []).map((m) => this.ctx.cube.parse(m.move));
    if (!Array.isArray(ch) || !ch.length || best.some((b) => !b)) return null;
    const out = ch.map((c) => ({ change: c, index: null }));
    const kept = out.filter((o) => o.change.kind !== 'removed').map((o) => ({ o, mv: this.ctx.cube.parse(o.change.move) }));
    if (kept.some((k) => !k.mv)) return null;
    let i = 0, j = 0;
    while (i < kept.length) {
      const base = kept[i].mv.base;
      const want = j < best.length && best[j].base === base ? best[j].turns % 4 : 0;
      let sum = 0;
      const group = [];
      while (i < kept.length && kept[i].mv.base === base) {
        sum += kept[i].mv.turns;
        group.push(kept[i++]);
        if (sum % 4 === want) break;
      }
      if (sum % 4 !== want) return null;
      if (want) {
        for (const g of group) g.o.index = j;
        j++;
      }
    }
    if (j !== best.length) return null;
    this._aligned = out;
    return out;
  }

  changeKinds() {
    if (this.list !== 'moves') return [];
    const al = this.alignedChanges();
    if (!al) return [];
    const kinds = [];
    for (const { change, index } of al) {
      if (index === null || change.kind === 'kept') continue;
      if (kinds[index] !== 'changed') kinds[index] = change.kind;
    }
    return kinds;
  }

  renderMoves() {
    const d = this.detail;
    const diff = this.hasDiff();
    const ch = this.list === 'moves' ? this.alignedChanges() : null;
    let items;
    if (ch) {
      // Removed moves are placed by their neighbours: the contract does not say whether change
      // times are relative to the timer start, as the moves are.
      let near = 0;
      items = ch.map(({ change: c, index }) => {
        if (index !== null) near = this.bestStage[index];
        if (c.kind === 'removed') return { text: c.heard, kind: 'removed', stage: near, title: `Read as ${c.heard}, removed by healing` };
        const merged = index !== null && this.detail.moves[index].move !== c.move ? ` (part of ${this.detail.moves[index].move})` : '';
        const cancelled = index === null ? ' (cancels out)' : '';
        const title = (c.kind === 'changed' ? `Read as ${c.heard}` : c.kind === 'added' ? 'Added by healing' : '') + merged + cancelled;
        return { text: c.move, kind: c.kind === 'kept' ? '' : c.kind, index: index ?? undefined, stage: near, title };
      });
    } else {
      items = this.moves.map((m, i) => ({ text: m.move, kind: '', index: i, stage: this.list === 'moves' ? this.bestStage[i] : -1 }));
    }
    this.moveEls = [];
    const span = (it) => {
      const el = h('span', { class: `mv ${it.kind}`, title: it.title || null, dataset: it.index !== undefined ? { i: String(it.index) } : {} }, it.text);
      if (it.index !== undefined) (this.moveEls[it.index] ||= []).push(el);
      return el;
    };
    let body;
    if (this.stages && this.list === 'moves') {
      const groups = this.stages.map(() => []);
      for (const it of items) groups[Math.max(0, it.stage)].push(it);
      body = h('div', { class: 'mv-rows' }, ...this.stages.map((s, k) => h('div', { class: 'mv-row', dataset: { stage: String(k) } },
        h('span', { class: 'mv-stage' }, s.name), h('span', { class: 'mv-list' }, ...groups[k].map(span)))));
    } else {
      body = h('div', { class: 'mv-flow' }, ...items.map(span));
    }
    body.addEventListener('click', (e) => {
      const el = e.target.closest('.mv[data-i]');
      if (!el) return;
      const i = Number(el.dataset.i);
      this.seekIndex(i + 1);
    });
    const counts = { changed: 0, added: 0, removed: 0 };
    for (const c of d.changes || []) if (c.kind in counts) counts[c.kind]++;
    const toggle = diff
      ? h('div', { class: 'seg small', role: 'radiogroup', 'aria-label': 'Which moves' },
        ...[['moves', 'Healed'], ['read', 'As read']].map(([v, label]) => h('button', {
          class: this.list === v ? 'on' : '', role: 'radio', 'aria-checked': this.list === v ? 'true' : 'false',
          title: 'Switch moves (H)', onclick: () => this.setList(v),
        }, label)))
      : null;
    const legend = ch
      ? h('div', { class: 'mv-legend' },
        counts.changed ? h('span', {}, h('span', { class: 'mv changed' }, 'R'), `${counts.changed} changed`) : null,
        counts.added ? h('span', {}, h('span', { class: 'mv added' }, 'R'), `${counts.added} added`) : null,
        counts.removed ? h('span', {}, h('span', { class: 'mv removed' }, 'R'), `${counts.removed} removed`) : null)
      : null;
    const n = this.moves.length;
    const label = this.list === 'read' ? 'Moves as read' : d.healed ? 'Moves, healed' : 'Moves';
    this.movesEl.replaceChildren(
      h('div', { class: 'card-head' },
        h('h2', {}, label, h('span', { class: 'card-count' }, `${n}`)),
        legend, h('span', { class: 'grow' }), toggle),
      body);
  }

  renderStages() {
    if (!this.stages) {
      this.stagesEl.replaceChildren(
        h('div', { class: 'card-head' }, h('h2', {}, 'CFOP stages')),
        h('p', { class: 'empty' }, this.detail.outcome?.solved === false
          ? 'Stages are found only when the moves reach solved.'
          : 'No stages for this solve.'));
      this.stageRows = [];
      return;
    }
    const sum = (f) => this.stages.reduce((a, s) => a + f(s), 0);
    const total = sum((s) => s.end - s.start);
    this.stageRows = this.stages.map((s, i) => {
      const all = s.end - s.start;
      const exec = all - (s.recognition || 0);
      const go = () => (Array.isArray(s.range) && this.list === 'moves' ? this.seekIndex(s.range[0]) : this.seek(s.start));
      return h('tr', { dataset: { i: String(i) }, onclick: go, tabindex: '0', onkeydown: (e) => e.key === 'Enter' && go(), title: `Go to the start of ${s.name}` },
        h('th', {}, s.name),
        h('td', {}, fmtNum(all, 2)),
        h('td', { class: 'muted' }, fmtNum(s.recognition, 2)),
        h('td', { class: 'muted' }, fmtNum(exec, 2)),
        h('td', {}, String(s.moves ?? '–')),
        h('td', {}, fmtNum(s.tps, 1)));
    });
    this.stagesEl.replaceChildren(
      h('div', { class: 'card-head' }, h('h2', {}, 'CFOP stages')),
      h('table', { class: 'table' },
        h('thead', {}, h('tr', {}, h('th', {}, 'Stage'), h('th', {}, 'Time'), h('th', {}, 'Recog.'), h('th', {}, 'Exec.'), h('th', {}, 'Moves'), h('th', {}, 'TPS'))),
        h('tbody', {}, ...this.stageRows),
        h('tfoot', {}, h('tr', {}, h('th', {}, 'Total'), h('td', {}, fmtNum(total, 2)),
          h('td', { class: 'muted' }, fmtNum(sum((s) => s.recognition || 0), 2)),
          h('td', { class: 'muted' }, fmtNum(sum((s) => s.end - s.start - (s.recognition || 0)), 2)),
          h('td', {}, String(sum((s) => s.moves || 0))), h('td', {}, '')))));
  }

  renderStats() {
    const d = this.detail;
    const st = d.stats || {};
    this.healEl = h('div', { class: 'heal-slot' }, this.healNote());
    this.queueKey = JSON.stringify(queueInfo(this.queue, this.id));
    const heal = this.healEl;
    const row = (k, v) => [h('dt', {}, k), h('dd', {}, v)];
    const pauses = Array.isArray(st.pauses) ? st.pauses.length : null;
    this.statsEl.replaceChildren(
      h('div', { class: 'card-head' }, h('h2', {}, 'Stats')),
      heal,
      h('dl', { class: 'kv' },
        ...row('Moves', `${st.stm ?? '–'} STM · ${st.etm ?? '–'} ETM · ${st.htm ?? '–'} HTM · ${st.qtm ?? '–'} QTM`),
        ...row('TPS', `${fmtNum(st.tps, 2)} over the moves · ${fmtNum(st.solve_tps, 2)} over the solve`),
        ...row('Execution TPS', `${fmtNum(st.execution_tps, 2)} without pauses`),
        ...row('Move time', `${fmtNum(st.move_time, 2)} s`),
        ...row('Pauses', pauses === null ? '–' : `${pauses} · ${fmtNum(st.pause_time, 2)} s in all · longest ${fmtNum(st.longest_pause, 2)} s`),
      ),
      h('p', { class: 'stats-note' }, `Counted on the ${d.healed ? 'healed moves' : 'moves as read'}. TPS over the solve divides by the official time.`));
  }

  // A button that asks the server to start or stop this solve's healing (Heal, Retry, Heal
  // again, Stop, Cancel); disabled once pressed, until the snapshot says what happened.
  healButton(label, action, title, kind = '') {
    return h('button', {
      class: `btn small ${kind}`, title,
      onclick: (e) => {
        e.currentTarget.disabled = true;
        this.ctx.onHeal?.(this.id, action);
      },
    }, label);
  }

  // What healing says of this solve: how far it has got or its place in the queue (from the
  // snapshot), else verified, unsure or failed, and on what it rests; with the button that
  // starts, retries or stops it (healing runs only when asked for).
  healNote() {
    const d = this.detail;
    const healing = d.record?.healing;
    const info = queueInfo(this.queue, this.id);
    const shown = `Shown meanwhile: ${d.healed ? 'the healed moves' : 'the moves as read'}${healing?.status ? ` (last healing: ${healing.status})` : ''}.`;
    const stop = this.healButton('Stop', 'stop', 'Stop healing this solve: what it found so far is dropped', 'ghost');
    if (info?.kind === 'current' && info.progress) return this.healProgress(info, shown, stop);
    if (info?.kind === 'current') { // a server that sends no progress
      const what = info.stage === 'reading' ? 'Reading the solve again from its video…' : 'Healing the tracked moves…';
      return h('div', { class: 'heal-note' }, progressRing(0, 14), `${what} ${shown}`, stop);
    }
    if (info?.kind === 'queued') {
      const when = info.paused ? 'waits while you solve' : info.wait > 0 ? `starts in ${roughly(info.wait)}` : 'next';
      return h('div', { class: 'heal-live queued' },
        h('div', { class: 'heal-live-head' }, icon('clock', 14),
          h('span', { class: 'heal-live-title' }, info.position === 1 ? 'Next in the healing queue' : `${place(info.position)} in the healing queue`),
          this.healButton('Cancel', 'stop', 'Take this solve out of the healing queue', 'ghost'),
          h('span', { class: 'heal-live-time' }, when)),
        h('p', { class: 'heal-live-note' }, `Solves are read again and healed one at a time, and healing pauses while you solve. ${shown}`));
    }
    const waiting = { queued: 'Waiting in the healing queue…', reading: 'Reading the solve again from its video…', healing: 'Healing the tracked moves…' };
    if (d.healing || waiting[d.status]) {
      return h('div', { class: 'heal-note' }, icon('clock', 14), `${waiting[d.status] || waiting.healing} ${shown}`, stop);
    }
    if (!healing) {
      if (!d.can_heal) return h('div', { class: 'heal-note' }, d.heal_why_not ? `Not healed: ${d.heal_why_not}.` : 'Not healed.');
      return h('div', { class: 'heal-ask' },
        h('div', { class: 'heal-ask-text' },
          h('span', {}, 'Not healed.'),
          h('span', { class: 'heal-facts' }, 'Healing reads the solve again and corrects its moves: a few minutes, one solve at a time, paused while you solve.')),
        this.healButton('Heal', 'start', 'Read this solve again and heal its moves', 'primary'));
    }
    const note = healing.note ? `: ${healing.note}` : '';
    const text = {
      verified: `Verified${note}.`,
      unsure: `Healed but not verified${note}. ${d.healed ? 'The healed moves are shown.' : 'The moves as read are shown.'}`,
      failed: `Not healed${note}.`,
    }[healing.status] || (d.healed ? `Healed${note}.` : `Not healed${note}.`);
    const from = { video: 'the video, read again', live: 'the live reading', moves: 'the moves as read alone' }[healing.source];
    const facts = [];
    if (from) facts.push(`from ${from}`);
    const v = healing.verification || {};
    const checks = [
      ['checkpoints', (n) => `${n} checkpoint${n === 1 ? '' : 's'}`],
      ['stickers', (n) => `${n} stickers checked`],
      ['contradictions', (n) => `${n} contradiction${n === 1 ? '' : 's'}`],
      ['margin', (n) => `${n >= 999 ? 'no' : n.toFixed(1)} nats over the next best`],
    ];
    for (const [key, say] of checks) if (typeof v[key] === 'number') facts.push(say(v[key]));
    if (healing.read_error) facts.push(healing.read_error);
    if (healing.models) facts.push(healing.models);
    let action = null;
    if (d.can_heal && healing.status === 'failed') {
      action = this.healButton('Retry', 'start', healing.retried
        ? 'Heal again: the usual healing, then the other settings once more'
        : 'Heal again: the usual healing, then from the live reading and with healing 4.0’s assumptions; takes longer', '');
      facts.push(healing.retried ? 'retried with other settings too' : 'Retry also tries other settings');
    } else if (d.can_heal && d.heal_stale) {
      action = this.healButton('Heal again', 'start', 'Healed with other models than the current ones: heal it with these', '');
      facts.push('healed with older models');
    } else if (d.can_heal && healing.status === 'unsure') {
      action = this.healButton('Retry', 'start', 'Look for a surer healing: tries the other settings too and keeps a verified result, else the surest; takes longer', '');
      facts.push(healing.retried ? 'retried with other settings too' : 'Retry looks for a surer healing');
    }
    const body = [h('span', {}, text), facts.length ? h('span', { class: 'heal-facts' }, facts.join(' · ')) : null];
    const cls = `${healing.status || ''} ${d.healed ? 'kept' : ''}`;
    if (!action) return h('div', { class: `heal-note ${cls}` }, ...body);
    return h('div', { class: `heal-ask ${cls}` }, h('div', { class: 'heal-ask-text' }, ...body), action);
  }

  // The solve being worked on: its steps (read the video again, heal, verify), the one under way
  // with its own bar and text, the finished ones ticked; the time spent and a rough time left.
  healProgress(info, shown, stop = null) {
    const d = this.detail;
    const p = info.progress;
    const steps = [['reading', 'Read video'], ['healing', 'Heal'], ['verifying', 'Verify']];
    const at = steps.findIndex(([k]) => k === p.step);
    const cells = [];
    steps.forEach(([key, name], i) => {
      const skipped = key === 'reading' && !(p.stages || []).includes('reading');
      const state = skipped ? 'skip' : i < at ? 'done' : i === at ? 'now' : 'todo';
      const mark = { done: icon('check', 13), now: progressRing(p.fraction), skip: h('span', { class: 'heal-step-dash' }, '–'), todo: h('span', { class: 'heal-step-dot' }) }[state];
      let detail = '';
      if (skipped) detail = d.video ? 'read before with these models' : 'no video: healed from the live reading';
      else if (state === 'now') detail = info.paused ? 'paused while you solve' : p.text === 'verifying' ? 'weighing the other explanations' : p.text || '';
      const right = { now: pct(p.fraction), done: 'done', skip: 'skipped' }[state] || '';
      cells.push(
        h('span', { class: `heal-step-mark ${state}` }, mark),
        h('span', { class: `heal-step-name ${state}` }, name),
        h('span', { class: `heal-step-pct ${state}` }, right));
      if (state === 'now') cells.push(progressBar(p.fraction, `heal-step-bar ${info.paused ? 'paused' : ''}`));
      if (detail) cells.push(h('span', { class: `heal-step-detail ${state}`, title: detail }, detail));
    });
    const time = info.paused
      ? `Paused while you solve · ${clockText(p.elapsed)} so far`
      : `${p.left > 0 ? `${roughly(p.left)} left` : 'Finishing'} · ${clockText(p.elapsed)} so far`;
    return h('div', { class: `heal-live ${info.paused ? 'paused' : ''}` },
      h('div', { class: 'heal-live-head' }, progressRing(p.overall, 14),
        h('span', { class: 'heal-live-title' }, `Healing this solve · ${pct(p.overall)}`),
        stop,
        h('span', { class: 'heal-live-time' }, time)),
      h('div', { class: 'heal-steps' }, ...cells),
      h('p', { class: 'heal-live-note' }, shown));
  }

  // ---- playback -------------------------------------------------------------------------------

  setList(v) {
    if (v === this.list || (v === 'read' && !this.detail.read)) return;
    const t = this.t;
    this.list = v;
    this.pinned = null;
    this.renderAll();
    this.seek(t, false);
  }

  setRate(r) {
    this.rate = r;
    if (this.video) this.video.playbackRate = r;
    this.renderSpeed();
  }

  setPlaying(on) {
    if (on && this.t >= this.tMax - 1e-3) this.seek(this.tMin, false);
    this.playing = on;
    this.pinned = null;
    this.anim = null;
    if (this.video && this.videoOk) {
      if (on) this.video.play().catch(() => (this.playing = false));
      else this.video.pause();
    }
    this.playBtn.replaceChildren(icon(on ? 'pause' : 'play'));
    this.playBtn.setAttribute('aria-label', on ? 'Pause (Space)' : 'Play (Space)');
    this.playBtn.title = on ? 'Pause (Space)' : 'Play (Space)';
  }

  toggle() {
    this.setPlaying(!this.playing);
  }

  seek(t, clearPin = true) {
    this.t = Math.max(this.tMin, Math.min(this.tMax, t));
    if (clearPin) this.pinned = null;
    this.anim = null;
    if (this.video && this.videoOk) {
      const off = this.detail.video_offset || 0;
      const dur = Number.isFinite(this.video.duration) ? this.video.duration : Infinity;
      this.video.currentTime = Math.max(0, Math.min(dur, this.t + off));
    }
    this.draw(true);
  }

  // Show the state after `count` moves, exactly.
  seekIndex(count) {
    count = Math.max(0, Math.min(this.moves.length, count));
    if (this.playing) this.setPlaying(false);
    this.seek(count > 0 ? this.moves[count - 1].end : this.tMin);
    this.pinned = count;
    this.draw(true);
  }

  doneCount() {
    if (this.pinned !== null) return this.pinned;
    const a = this.at(this.t);
    return a.partial ? a.current : a.current + 1;
  }

  step(dir) {
    if (this.playing) this.setPlaying(false);
    if (this.anim) this.finishAnim();
    const done = this.doneCount();
    const i = dir > 0 ? done : done - 1;
    if (i < 0 || i >= this.moves.length) return;
    const m = this.moves[i];
    const target = dir > 0 ? i + 1 : i;
    if (!m.parsed) return this.seekIndex(target);
    this.anim = { index: i, from: dir > 0 ? 0 : 1, to: dir > 0 ? 1 : 0, began: performance.now(), target };
  }

  finishAnim() {
    const target = this.anim.target;
    this.anim = null;
    this.seekIndex(target);
  }

  frame() {
    if (!this.alive) return;
    this.raf = requestAnimationFrame(() => this.frame());
    const now = performance.now();
    const dt = this.lastFrame ? (now - this.lastFrame) / 1000 : 0;
    this.lastFrame = now;
    if (!this.detail || !this.moves) return;
    if (this.anim) {
      const p = Math.min(1, (now - this.anim.began) / STEP_MS);
      const e = p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2;
      const f = this.anim.from + (this.anim.to - this.anim.from) * e;
      const m = this.moves[this.anim.index];
      this.cube3d.setState(this.states[this.anim.index], { ...m.parsed, fraction: f });
      this.mark(this.anim.index);
      if (p >= 1) this.finishAnim();
      return;
    }
    if (!this.playing || this.dragging) return;
    if (this.video && this.videoOk) this.t = this.video.currentTime - (this.detail.video_offset || 0);
    else this.t += dt * this.rate;
    if (this.t >= this.tMax) {
      this.t = this.tMax;
      this.setPlaying(false);
    }
    this.draw(false);
  }

  draw(force) {
    if (!this.moves || !this.cube3d) return;
    const a = this.at(this.t);
    this.cube3d.setState(a.state, a.turn);
    this.mark(a.current, force);
    const pinT = this.pinned !== null ? (this.pinned > 0 ? this.moves[this.pinned - 1].end : this.tMin) : this.t;
    if (this.headLine) this.headLine.style.left = `${this.x(pinT)}%`;
    // Tracked moves can end a little after the timer stopped; the clock stays within the solve.
    const shown = Math.max(0, this.duration ? Math.min(pinT, this.duration) : pinT);
    this.timeEl.replaceChildren(h('b', {}, fmt(shown)), ` / ${fmt(this.duration || this.tMax)}`,
      h('span', { class: 'sp-clock-move' }, a.current >= 0 ? ` · move ${a.current + 1} of ${this.moves.length}` : ` · ${this.moves.length} moves`));
  }

  mark(current, force = false) {
    if (current === this.current && !force) return;
    this.current = current;
    for (const el of this.root.querySelectorAll('.mv.now')) el.classList.remove('now');
    for (const el of this.moveEls?.[current] || []) el.classList.add('now');
    for (const [i, els] of (this.moveEls || []).entries()) for (const el of els || []) el.classList.toggle('past', i < current);
    let stage = -1;
    if (this.stages && current >= 0) stage = this.list === 'moves' ? this.bestStage[current] : this.stageAt(this.moves[current].start);
    (this.stageRows || []).forEach((r, i) => r.classList.toggle('now', i === stage));
    (this.bandEls || []).forEach((b, i) => b.classList.toggle('now', i === stage));
  }

  onKey(e) {
    if (e.metaKey || e.altKey) return;
    switch (e.key) {
      case ' ':
        e.preventDefault();
        this.toggle();
        break;
      case 'ArrowRight':
        e.preventDefault();
        if (e.shiftKey) this.seek(this.t + 1);
        else this.step(1);
        break;
      case 'ArrowLeft':
        e.preventDefault();
        if (e.shiftKey) this.seek(this.t - 1);
        else this.step(-1);
        break;
      case 'Home':
        e.preventDefault();
        this.seek(this.tMin);
        break;
      case 'End':
        e.preventDefault();
        this.seekIndex(this.moves.length);
        break;
      case '1': case '2': case '3': case '4':
        if (!e.ctrlKey) this.setRate(SPEEDS[Number(e.key) - 1]);
        break;
      case 'h': case 'H':
        if (this.hasDiff()) this.setList(this.list === 'moves' ? 'read' : 'moves');
        break;
      default:
    }
  }
}
