// How times, shares and places in the healing queue are written.

import type { HealStatus, Penalty, Progress, Queue, Seconds, Step, Summary } from './types';

// Seconds -> "9.87", "1:02.34". Singles are truncated to hundredths, as timers do; averages
// are rounded. "DNF" passes through; null/undefined -> "–".
export function fmt(sec: Seconds, { round = false } = {}): string {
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
export function fmtResult(time: number | null | undefined, penalty?: Penalty): { main: string; note: string } {
  if (time === null || time === undefined) return { main: '–', note: '' };
  if (penalty === 'DNF') return { main: 'DNF', note: `(${fmt(time)})` };
  if (penalty === '+2') return { main: fmt(time + 2), note: '+' };
  return { main: fmt(time), note: '' };
}

export function fmtNum(v: number | null | undefined, digits = 1): string {
  return v === null || v === undefined || !Number.isFinite(v) ? '–' : v.toFixed(digits);
}

export function sentence(text?: string | null): string {
  return text ? text.charAt(0).toUpperCase() + text.slice(1) : '';
}

export function pct(fraction?: number | null): string {
  return `${Math.floor(Math.max(0, Math.min(1, fraction || 0)) * 100)}%`;
}

// Space on disk in decimal units, as Finder counts: "0 MB", "340 MB", "1.7 GB".
export function fmtBytes(bytes: number): string {
  const mb = Math.max(Math.round(bytes / 1e6), bytes > 0 ? 1 : 0); // a small file is not "0 MB"
  return mb < 1000 ? `${mb} MB` : `${(bytes / 1e9).toFixed(1)} GB`;
}

export function ordinal(n: number): string {
  const tens = n % 100;
  const suffix = tens >= 11 && tens <= 13 ? 'th' : (['th', 'st', 'nd', 'rd'][n % 10] ?? 'th');
  return `${n}${suffix}`;
}

// A place in the healing queue: "next", "2nd", "3rd", ...
export function place(n: number): string {
  return n === 1 ? 'next' : ordinal(n);
}

// Rough seconds as people say them: "a few seconds", "about 40 s", "about 1 min", "about 6 min".
export function roughly(sec?: number | null): string {
  if (sec === null || sec === undefined || !Number.isFinite(sec)) return '';
  if (sec < 10) return 'a few seconds';
  if (sec < 55) return `about ${Math.ceil(sec / 10) * 10} s`;
  if (sec < 90) return 'about 1 min';
  return `about ${Math.round(sec / 60)} min`;
}

// Seconds spent, as a clock: "0:42", "2:05".
export function clockText(sec?: number | null): string {
  const s = Math.max(0, Math.floor(sec || 0));
  return `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`;
}

// ---- healing (docs/design/healing-v2.md): "Reconstruct" for people --------------------------------

// A solve's healing state: waiting in the queue, or how it ended. While in the queue the page
// shows progress from the snapshot's `queue` (queueInfo).
export const HEAL_STATES: Record<HealStatus, { label: string; title: string; icon?: string; progress?: boolean }> = {
  queued: { label: 'Queued', title: 'Waiting to be reconstructed', icon: 'clock' },
  reading: { label: 'Reading the video', title: 'Reading the solve again from its video', progress: true },
  healing: { label: 'Reconstructing', title: 'Reconstructing the moves', progress: true },
  verified: { label: 'Verified', title: 'Verified: the reconstructed moves start at the checked cube, end solved and fit every colour seen', icon: 'verified' },
  unsure: { label: 'Unsure', title: 'Reconstructed but not verified: another explanation comes close, or some colours disagree', icon: 'unsure' },
  failed: { label: 'Not reconstructed', title: 'No reconstruction reaches a solved cube', icon: 'x' },
};

// The step under way, for people: "Reading video", "Reconstructing", "Verifying".
export const STEP_LABEL: Record<Step, string> = { reading: 'Reading video', healing: 'Reconstructing', verifying: 'Verifying' };

export type QueueInfo =
  | { kind: 'current'; progress: Progress | null; stage: Step | null; paused: boolean }
  | { kind: 'queued'; position: number; wait: number; paused: boolean };

// What the queue says of one solve: the one worked on, one waiting, or null.
export function queueInfo(queue: Queue | null | undefined, id: string | null | undefined): QueueInfo | null {
  if (!queue || !id) return null;
  const paused = !!queue.paused;
  if (queue.current === id) return { kind: 'current', progress: queue.progress || null, stage: queue.stage, paused };
  const at = (queue.queued || []).find((x) => x.id === id);
  return at ? { kind: 'queued', position: at.position, wait: at.wait, paused } : null;
}

// When a waiting solve starts: "next", "starts in about 2 min", "waits while you solve".
export function startsIn(info: { paused: boolean; wait: number }): string {
  return info.paused ? 'waits while you solve' : info.wait > 0 ? `starts in ${roughly(info.wait)}` : 'next';
}

/** What can be done about a solve's moves, on its page and in the list: start (again) or stop. */
export interface HealAction {
  action: 'start' | 'stop';
  label: string;
  title: string;
  icon: string;
}

export function healAction(s: Pick<Summary, 'status' | 'healing' | 'can_heal' | 'heal_stale'>, info: QueueInfo | null): HealAction | null {
  if (info?.kind === 'queued') return { action: 'stop', label: 'Cancel', icon: 'x', title: 'Take this solve out of the reconstruction queue' };
  if (info || s.healing) return { action: 'stop', label: 'Stop', icon: 'x', title: 'Stop reconstructing this solve: what was found so far is dropped' };
  if (!s.can_heal) return null;
  if (s.status === 'failed') return { action: 'start', label: 'Retry', icon: 'retry', title: 'Retry the reconstruction, with other settings too; takes longer' };
  if (s.heal_stale) return { action: 'start', label: 'Reconstruct again', icon: 'retry', title: 'Reconstructed with older models: do it again with the current ones' };
  if (s.status === 'unsure') return { action: 'start', label: 'Retry', icon: 'retry', title: 'Retry for a surer reconstruction: keeps a verified one, else the surest; takes longer' };
  if (s.status === 'verified') return null;
  return { action: 'start', label: 'Reconstruct', icon: 'cube', title: 'Reconstruct this solve: find the moves the camera missed' };
}
