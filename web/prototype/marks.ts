// What the person said of a reconstruction's doubtful moments. Kept in the browser here; the engine
// would save it with the solve (docs/design/ui-refresh.md).

import { useSyncExternalStore } from 'react';
import type { FilmedDetail } from './playback/solve-model';

export type Mark = 'right' | 'wrong';
export interface Moment { key: string; from: number; to: number; first: number; last: number; mark: Mark | null } // first..last: its moves

const KEY = 'fastqubes-prototype-marks';
let marks: Record<string, Mark> = {};
try {
  marks = JSON.parse(localStorage.getItem(KEY) || '{}');
} catch {
  /* none yet */
}
const listeners = new Set<() => void>();
const subscribe = (f: () => void) => {
  listeners.add(f);
  return () => void listeners.delete(f);
};
export const useMarks = () => useSyncExternalStore(subscribe, () => marks);

export function setMark(key: string, mark: Mark | null) {
  const next = { ...marks };
  if (mark) next[key] = mark;
  else delete next[key];
  marks = next;
  localStorage.setItem(KEY, JSON.stringify(marks));
  for (const f of listeners) f();
}

/** The moments to look at, in order: the time spans of `healing.verification.unsure`. */
export function momentsOf(d: FilmedDetail, said: Record<string, Mark>): Moment[] {
  const spans = d.record?.healing?.verification?.unsure;
  if (!Array.isArray(spans)) return [];
  return (spans as [number, number][]).flatMap(([from, to]) => {
    const first = d.moves.findIndex((m) => m.end > from + 1e-3), last = d.moves.findLastIndex((m) => m.start < to - 1e-3);
    if (first < 0 || last < first) return [];
    const key = `${d.id}:${from.toFixed(2)}`;
    return [{ key, from, to, first, last, mark: said[key] ?? null }];
  });
}
