// The page's own clock and what the big timer says. The server owns the timer; its elapsed times
// are taken when a snapshot is made, and the page runs on from there.

import { fmt, fmtResult, pct, place, queueInfo, sentence } from './format';
import type { Snapshot, Step, Summary } from './types';

// performance.now() at which each clock read zero. They only move forward when the server says
// the page is behind, so the display never steps back.
export const clock = { run: null as number | null, insp: null as number | null };

function follow(anchor: number | null, now: number, seconds: number): number {
  const at = now - seconds * 1000;
  return anchor === null || at < anchor || at - anchor > 150 ? at : anchor;
}

export function syncClocks(snap: Snapshot, now = performance.now()) {
  const t = snap.timer || {};
  clock.run = snap.phase === 'running' && typeof t.elapsed === 'number' ? follow(clock.run, now, t.elapsed) : null;
  const inspecting = ['inspecting', 'holding', 'ready'].includes(snap.phase);
  clock.insp = inspecting && typeof t.inspection === 'number' ? follow(clock.insp, now, t.inspection) : null;
}

export const ROW_STEP: Record<Step, string> = { reading: 'reading', healing: 'reconstructing', verifying: 'verifying' };

const countdown = (s: number) => (s < 15 ? String(Math.ceil(15 - s)) : s < 17 ? '+2' : 'DNF');
const late = (s: number) => (s < 15 ? '' : s < 17 ? 'late' : 'dnf');

// What the last solve's tracking came to: "52 moves · 4.1 TPS · verified", or its healing.
function tracked(snap: Snapshot, last: Summary): string {
  const info = queueInfo(snap.queue, last.id);
  if (info?.kind === 'current' && info.progress) return `${ROW_STEP[info.progress.step] || 'reconstructing'} ${pct(info.progress.overall)}`;
  if (info?.kind === 'queued') return `${place(info.position)} in the reconstruction queue`;
  if (last.status === 'queued') return 'queued for reconstruction';
  if (last.status === 'reading') return 'reading the video again';
  if (last.status === 'healing' || last.healing || (snap.healing || []).includes(last.id)) return 'reconstructing the moves';
  return `${last.moves} moves${last.tps ? ` · ${last.tps.toFixed(1)} TPS` : ''}${last.status === 'verified' ? ' · verified' : ''}`;
}

export interface Face {
  text: string;
  cls: string;
  hint: string;
}

/** The timer as shown: its text, style and the line under it. `now`: performance.now(). */
export function timerFace(snap: Snapshot | null, last: Summary | null, now: number): Face {
  if (!snap) return { text: '0.00', cls: '', hint: '' };
  const t = snap.timer || {};
  const insp = clock.insp !== null ? (now - clock.insp) / 1000 : null;
  switch (snap.phase) {
    case 'inspecting':
      return { text: countdown(insp ?? 0), cls: `inspect ${late(insp ?? 0)}`, hint: 'Inspection · hold space when ready' };
    case 'holding':
    case 'ready':
      return {
        text: insp !== null ? countdown(insp) : '0.00',
        cls: snap.phase + (insp !== null ? ' inspect' : ''),
        hint: snap.phase === 'holding' ? 'Keep holding' : 'Release to start',
      };
    case 'running':
      return { text: fmt(clock.run !== null ? (now - clock.run) / 1000 : t.elapsed || 0), cls: 'running', hint: '' };
    case 'stopped': {
      const r = t.result;
      if (!r) return { text: '0.00', cls: '', hint: '' };
      const hint = [
        r.penalty === '+2' ? `${fmt(r.time)} + 2` : r.penalty === 'DNF' ? `DNF (${fmt(r.time)})` : '',
        typeof t.inspection === 'number' ? `inspection ${t.inspection.toFixed(1)} s` : '',
        last ? tracked(snap, last) : '',
      ];
      return {
        text: fmtResult(r.time, r.penalty).main,
        cls: r.penalty === 'DNF' ? 'dnf-result' : '',
        hint: sentence(hint.filter(Boolean).join(' · ')),
      };
    }
    case 'scanning':
      return { text: '0.00', cls: '', hint: sentence(snap.check?.scan?.message) || 'Scan the cube: show each face to the camera' };
    default:
      return {
        text: '0.00',
        cls: '',
        hint: snap.settings?.inspection ? 'Press space or tap here to inspect' : 'Hold space or press here, release to start',
      };
  }
}
