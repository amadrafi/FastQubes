// Small shared pieces: icons, progress, choices, the flat cube net.

import { memo } from 'react';
import { PALETTE } from '../cube3d';
import { pct } from '../format';
import type { Penalty } from '../types';

const PATHS: Record<string, string> = {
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
  chart: '<path d="M2 13.5h12M4 11V7.5M8 11V3M12 11V5.5"/>',
  cube: '<path d="M8 1.8 13.5 5v6L8 14.2 2.5 11V5z"/><path d="M2.5 5 8 8.2 13.5 5M8 8.2v6"/>',
  retry: '<path d="M12.9 9.2A5.2 5.2 0 1 1 12.4 5"/><path d="M12.8 2v3.3H9.5"/>',
  clock: '<circle cx="8" cy="8" r="5.8"/><path d="M8 5v3.3l2.1 1.3"/>',
  x: '<path d="M4.5 4.5l7 7M11.5 4.5l-7 7"/>',
  plus: '<path d="M8 3.5v9M3.5 8h9"/>',
  pencil: '<path d="M10.5 3 13 5.5 6 12.5H3.5V10z"/>',
  keyboard:
    '<rect x="1.5" y="4" width="13" height="8.5" rx="1.5"/><path d="M4 7h.01M6.5 7h.01M9 7h.01M11.5 7h.01M5 10h6"/>',
  warn: '<path d="M8 2.5 14 13H2z"/><path d="M8 6.5v3M8 11.2v.01"/>',
  camera: '<rect x="1.5" y="4" width="9.5" height="8" rx="1.5"/><path d="M11 7l3.5-2v6L11 9"/>',
  mac: '<rect x="2.5" y="3" width="11" height="7.5" rx="1.2"/><path d="M1 13h14"/>',
  more: '<circle cx="3.5" cy="8" r="1" fill="currentColor"/><circle cx="8" cy="8" r="1" fill="currentColor"/><circle cx="12.5" cy="8" r="1" fill="currentColor"/>',
};

export const Icon = memo(({ name, size = 16 }: { name: string; size?: number }) => (
  <span className="icon" aria-hidden="true">
    <svg width={size} height={size} viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.5"
      strokeLinecap="round" strokeLinejoin="round" dangerouslySetInnerHTML={{ __html: PATHS[name] || '' }} />
  </span>
));

/** A thin bar, `fraction` filled. */
export function ProgressBar({ fraction, className = '' }: { fraction?: number; className?: string }) {
  return (
    <div className={`pbar ${className}`} role="progressbar" aria-valuemin={0} aria-valuemax={100}
      aria-valuenow={Math.round((fraction || 0) * 100)}>
      <i style={{ width: pct(fraction) }} />
    </div>
  );
}

/** A small ring, `fraction` drawn round it. */
export function Ring({ fraction = 0, size = 13 }: { fraction?: number; size?: number }) {
  const r = 5.6, round = 2 * Math.PI * r;
  const done = Math.max(0, Math.min(1, fraction)) * round;
  return (
    <span className="icon ring" aria-hidden="true">
      <svg width={size} height={size} viewBox="0 0 16 16" fill="none" strokeWidth="2.2">
        <circle className="track" cx="8" cy="8" r={r} />
        <circle className="done" cx="8" cy="8" r={r} strokeDasharray={`${done.toFixed(2)} ${round.toFixed(2)}`}
          transform="rotate(-90 8 8)" strokeLinecap="round" />
      </svg>
    </span>
  );
}

/** A choice of a few, side by side. */
export function Segmented<T extends string | number>({ label, options, value, onPick, className = '', title }: {
  label: string;
  options: readonly (readonly [T, string])[];
  value: T;
  onPick: (v: T) => void;
  className?: string;
  title?: (v: T, i: number) => string;
}) {
  return (
    <div className={`seg ${className}`} role="radiogroup" aria-label={label}>
      {options.map(([v, text], i) => (
        <button key={v} className={v === value ? 'on' : ''} role="radio" aria-checked={v === value}
          title={title?.(v, i)} onClick={() => onPick(v)}>{text}</button>
      ))}
    </div>
  );
}

const PENALTIES: [Penalty, string, string][] = [
  ['', 'OK', 'No penalty (Ctrl+1)'], ['+2', '+2', '+2 (Ctrl+2)'], ['DNF', 'DNF', 'Did not finish (Ctrl+3)'],
];

export function PenaltyControl({ value, onPick }: { value: Penalty; onPick: (p: Penalty) => void }) {
  return (
    <div className="seg" role="group" aria-label="Penalty">
      {PENALTIES.map(([v, text, title]) => (
        <button key={v} className={v === value ? 'on' : ''} aria-pressed={v === value} title={title}
          onClick={() => onPick(v)}>{text}</button>
      ))}
    </div>
  );
}

const SIZE = 15, STEP = SIZE + 2, FACE = 3 * STEP + 2, GAP = 4;
const PLACES = [[1, 0], [2, 1], [1, 1], [1, 2], [0, 1], [3, 1]]; // of the faces U R F D L B

/** A flat net: U above F; L, F, R, B across; D below F. `colours`: one per facelet (Kociemba
 * order), a face letter or a CSS colour; empty ones are outlined. */
export function Net({ colours, className = '', label }: {
  colours?: ArrayLike<string | null> | null; className?: string; label: string;
}) {
  const cells = [];
  for (let i = 0; i < 54; i++) {
    const [fx, fy] = PLACES[Math.floor(i / 9)];
    const c = colours?.[i];
    cells.push(
      <rect key={i} x={fx * FACE + (i % 3) * STEP} y={fy * FACE + Math.floor((i % 9) / 3) * STEP} width={SIZE}
        height={SIZE} rx="2.5" className={c ? '' : 'empty'} fill={c ? (PALETTE[c] ?? c) : undefined} />,
    );
  }
  return (
    <svg className={`net ${className}`} role="img" aria-label={label} viewBox={`0 0 ${4 * FACE - GAP} ${3 * FACE - GAP}`}>
      {cells}
    </svg>
  );
}

/** The top of the settings and shortcuts dialogs. */
export function DialogTop({ title, close }: { title: string; close: () => void }) {
  return (
    <div className="dialog-top">
      <h2 className="dialog-title">{title}</h2>
      <button className="btn icon-only ghost" aria-label="Close" onClick={close}><Icon name="x" /></button>
    </div>
  );
}
