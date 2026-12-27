// What deserves a reaction, worked out from the page's state: a new best, and a reconstruction that
// came to its end.

import { useEffect, useRef, useSyncExternalStore } from 'react';
import { openSolve } from '../src/actions';
import { fmt, fmtResult } from '../src/format';
import { get, phaseOf, sessionId, useStore } from '../src/store';
import type { HealStatus } from '../src/types';
import { toast } from './dialogs';

export interface Best {
  id: string; // the solve
  by: number | null; // seconds faster than the best before
}
let best: Best | null = null;
const listeners = new Set<() => void>();
const subscribe = (f: () => void) => {
  listeners.add(f);
  return () => void listeners.delete(f);
};
export const useBest = () => useSyncExternalStore(subscribe, () => best);
function setBest(next: Best | null) {
  best = next;
  for (const f of listeners) f();
}

const ENDS: Partial<Record<HealStatus, [mark: string, kind: string, said: string, more: string]>> = {
  verified: ['verified', 'good', 'is reconstructed', ''],
  unsure: ['verified', 'good', 'is reconstructed', 'A few moments are worth a look.'],
  failed: ['warn', 'warn', 'could not be reconstructed', 'No clear answer was found.'],
};
const BUSY: (HealStatus | null)[] = ['queued', 'reading', 'healing'];

export function useMoments() {
  const phase = useStore(phaseOf);
  const solves = useStore((s) => s.solves);
  const last = useStore((s) => s.snap?.last_solve);
  const session = useStore(sessionId);
  const known = useRef<{ session: string | null | undefined; best: number; statuses: Map<string, HealStatus | null>; told: string | null }>(
    { session: undefined, best: Infinity, statuses: new Map(), told: null });

  useEffect(() => {
    if (phase !== 'stopped') setBest(null);
  }, [phase]);

  useEffect(() => {
    const k = known.current;
    const result = (id: string) => {
      const s = solves.find((x) => x.id === id);
      return !s || s.time === null || s.penalty === 'DNF' ? Infinity : s.time + (s.penalty === '+2' ? 2 : 0);
    };
    const others = Math.min(...solves.filter((s) => s.id !== last).map((s) => result(s.id)), Infinity);
    const mine = last ? result(last) : Infinity;
    if (k.session === session && last && phase === 'stopped') {
      const beats = mine < others && Number.isFinite(others);
      if (beats && (best?.id !== last || Math.abs((best.by ?? 0) - (others - mine)) > 1e-6)) setBest({ id: last, by: others - mine });
      else if (!beats && best) setBest(null); // a penalty took it back
    }
    if (k.session === session) {
      for (const s of solves) {
        const end = s.status && BUSY.includes(k.statuses.get(s.id) ?? null) ? ENDS[s.healed || s.solved ? s.status : 'failed'] : undefined;
        if (!end || get().route.id === s.id) continue; // its page shows it by itself
        toast(`${fmtResult(s.time, s.penalty).main === '–' ? 'The solve' : fmt(s.time)} ${end[2]}`, end[1],
          { mark: end[0], more: end[3], does: { label: 'Open', run: () => openSolve(s.id) } });
      }
    }
    k.session = session;
    k.statuses = new Map(solves.map((s) => [s.id, s.status]));
  }, [solves, last, phase, session]);
}
