// The page's state, outside React: the server's snapshots come up to 30 times a second, and a
// component redraws only when the part it picked (`useStore`) has changed.

import { type ReactNode, useRef, useSyncExternalStore } from 'react';
import type { CubeModel } from './cube3d';
import type { Session, Snapshot, Stats, Summary } from './types';

export interface Dialog {
  key: number;
  label: string;
  width: number;
  close: (value?: unknown) => void;
  render: () => ReactNode;
}

export interface State {
  snap: Snapshot | null;
  cube: CubeModel | null;
  sessions: Session[];
  currentSession: string | null; // from the sessions list; the snapshot's goes first
  solves: Summary[]; // of the session, newest first
  stats: Stats | null;
  route: { view: 'timer' | 'solve' | 'analytics'; id: string | null };
  menu: boolean; // the sessions menu is open
  dialogs: Dialog[];
  toasts: { key: number; text: string; kind: string }[];
  lost: boolean; // no connection to the server for a while
}

let state: State = {
  snap: null, cube: null, sessions: [], currentSession: null, solves: [], stats: null,
  route: { view: 'timer', id: null }, menu: false, dialogs: [], toasts: [], lost: false,
};
const listeners = new Set<() => void>();

export const get = () => state;

export function set(part: Partial<State>) {
  state = { ...state, ...part };
  for (const f of listeners) f();
}

function subscribe(f: () => void) {
  listeners.add(f);
  return () => listeners.delete(f);
}

/** Equal in value: snapshots are parsed afresh each time, mostly with the same contents. */
export function same(a: unknown, b: unknown): boolean {
  if (Object.is(a, b)) return true;
  if (typeof a !== 'object' || typeof b !== 'object' || !a || !b) return false;
  if (Object.getPrototypeOf(a) !== Object.getPrototypeOf(b)) return false;
  const x = a as Record<string, unknown>, y = b as Record<string, unknown>;
  const keys = Object.keys(x);
  return keys.length === Object.keys(y).length && keys.every((k) => k in y && same(x[k], y[k]));
}

export function useStore<T>(pick: (s: State) => T): T {
  const last = useRef<{ value: T } | null>(null);
  return useSyncExternalStore(subscribe, () => {
    const value = pick(state);
    if (!last.current || !same(last.current.value, value)) last.current = { value };
    return last.current.value;
  });
}

// ---- parts of the state that are asked for in several places ------------------------------------

export const phaseOf = (s: State) => s.snap?.phase || 'idle';
export const sessionId = (s: State) => s.snap?.session || s.currentSession;
export const session = (s: State) => s.sessions.find((x) => x.id === sessionId(s)) || null;
export const isIdle = (s: State) => ['idle', 'stopped'].includes(phaseOf(s));

/** Not told yet whether new solves are healed: the welcome screen asks (components/welcome.tsx).
 * Not without healing, nor of a server without the setting. */
export const toAsk = (s: State) => !!s.snap?.queue && s.snap.settings?.heal_mode === null;

/** An attempt is under way: the page shows the timer alone. */
export function inFocus(s: State): boolean {
  const p = phaseOf(s);
  const inspecting = typeof s.snap?.timer?.inspection === 'number';
  return p === 'running' || p === 'inspecting' || (inspecting && (p === 'holding' || p === 'ready'));
}

export interface Neighbours {
  newer: string | null;
  older: string | null;
  number: number | null;
}

export function neighbours(s: State, id: string | null): Neighbours {
  const i = s.solves.findIndex((x) => x.id === id);
  return {
    newer: s.solves[i - 1]?.id ?? null,
    older: i >= 0 ? (s.solves[i + 1]?.id ?? null) : null,
    number: i >= 0 ? s.solves.length - i : null,
  };
}
