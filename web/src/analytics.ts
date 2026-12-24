// The analytics page's numbers (components/analytics-page.tsx), from the solves that
// `GET /api/analytics` sends: averages over whichever of them are picked. No drawing here.

import type { Analysed, CaseKind, Parts, Seconds } from './types';

export const STAGES = ['Cross', 'F2L 1', 'F2L 2', 'F2L 3', 'F2L 4', 'OLL', 'PLL'];
/** Solves with a breakdown from which a faster and a slower half are compared. */
export const ENOUGH = 8;

const sum = (a: number[]) => a.reduce((x, y) => x + y, 0);
/** null for no values: nothing to show, not 0. */
export const mean = (a: number[]) => (a.length ? sum(a) / a.length : null);
const some = (a: (number | null)[]) => a.filter((x) => x !== null);

type Broken = Analysed & { parts: Parts };
export const broken = (solves: Analysed[]) => solves.filter((s): s is Broken => s.parts !== null);

/** The time that counts, +2 added; null for a DNF. */
export const result = (s: Analysed) => (s.penalty === 'DNF' ? null : s.time + (s.penalty === '+2' ? 2 : 0));

/** The part of `from` to `to` spent paused. */
export const paused = (p: Parts, from = 0, to = Infinity) =>
  sum(p.pauses.map(([a, b]) => Math.max(0, Math.min(b, to) - Math.max(a, from))));

/** "Last 12" and so on: the ranges shorter than what there is, the longest three; 0 is all. */
export function ranges(count: number): [number, string][] {
  const last = [12, 25, 50, 100, 200, 500, 1000].filter((n) => n < count).slice(-3);
  return [...last.map((n): [number, string] => [n, `Last ${n}`]), [0, `All ${count}`]];
}

export interface Spread {
  mean: number | null;
  sd: number | null;
  goal: number | null; // the whole second below the mean
  under: number; // solves faster than it
  count: number; // DNFs included
}

export function spread(solves: Analysed[]): Spread {
  const v = some(solves.map(result)), m = mean(v);
  const sd = m !== null && v.length > 1 ? Math.sqrt(sum(v.map((x) => (x - m) ** 2)) / (v.length - 1)) : null;
  const goal = m === null ? null : Math.floor(m);
  return { mean: m, sd, goal, under: goal === null ? 0 : v.filter((x) => x < goal).length, count: solves.length };
}

export interface StageMean {
  name: string;
  time: number;
  look: number | null; // before its first turn; not for the cross, which follows the start
  paused: number;
  moves: number;
  tps: number | null; // pauses left out
  fastest: number | null;
  slowest: number | null;
}

export interface Average {
  count: number;
  stages: StageMean[];
  total: { time: number; look: number; paused: number; moves: number; tps: number | null; fastest: number };
  pauses: number; // how many in a solve
  pause: number; // how long one is
  longest: number; // the longest of a solve
}

const rate = (moves: number, seconds: number) => (seconds > 0 ? moves / seconds : null);

/** The average solve, stage by stage. null without a solve that has a breakdown. */
export function average(solves: Broken[]): Average | null {
  if (!solves.length) return null;
  const stages = STAGES.map((name, k): StageMean => {
    const of = solves.map((s) => s.parts.stages[k]);
    // A stage without moves was skipped or done together with the one before: no time of its own.
    const done = of.filter((s) => s.look !== null).map((s) => s.end - s.start);
    const time = mean(of.map((s) => s.end - s.start))!, moves = mean(of.map((s) => s.moves))!;
    const wait = mean(solves.map((s) => paused(s.parts, s.parts.stages[k].start, s.parts.stages[k].end)))!;
    return {
      name, time, moves, paused: wait, tps: rate(moves, time - wait),
      look: k ? mean(some(of.map((s) => s.look))) : null,
      fastest: done.length ? Math.min(...done) : null, slowest: done.length ? Math.max(...done) : null,
    };
  });
  const all = solves.flatMap((s) => s.parts.pauses.map(([a, b]) => b - a));
  const add = (f: (s: StageMean) => number | null) => sum(stages.map((s) => f(s) ?? 0));
  const time = add((s) => s.time), wait = add((s) => s.paused), moves = add((s) => s.moves);
  return {
    count: solves.length, stages,
    total: { time, look: add((s) => s.look), paused: wait, moves, tps: rate(moves, time - wait), fastest: add((s) => s.fastest) },
    pauses: all.length / solves.length, pause: mean(all) ?? 0,
    longest: mean(solves.map((s) => Math.max(0, ...s.parts.pauses.map(([a, b]) => b - a))))!,
  };
}

export interface Half {
  time: number;
  paused: number;
  f2l: number; // paused during F2L
}

/** What the slower half of the solves does differently. null for too few to compare. */
export function halves(solves: Broken[]): { fast: Half; slow: Half; title: string; why: string } | null {
  if (solves.length < ENOUGH) return null;
  const sorted = [...solves].sort((a, b) => a.time - b.time), n = Math.floor(sorted.length / 2);
  const half = (of: Broken[]): Half => ({
    time: mean(of.map((s) => s.time))!,
    paused: mean(of.map((s) => paused(s.parts)))!,
    f2l: mean(of.map((s) => paused(s.parts, s.parts.stages[1].start, s.parts.stages[4].end)))!,
  });
  const fast = half(sorted.slice(0, n)), slow = half(sorted.slice(-n));
  const longer = slow.time - fast.time, waits = slow.paused - fast.paused, f2l = slow.f2l - fast.f2l;
  const s = (x: number) => `${x.toFixed(1)} s`;
  if (waits > longer / 2) {
    return {
      fast, slow, title: 'Pausing makes your slow solves slow',
      why: `They take ${s(longer)} longer. ${s(waits)} of that is pausing${f2l > waits / 2 ? ', most of it in F2L' : ''}.`,
    };
  }
  const turns = `${s(longer - waits)} of that is turning${waits >= 0.05 ? ` and ${s(waits)} pausing` : ''}.`;
  return { fast, slow, title: 'Slower turning makes your slow solves slow', why: `They take ${s(longer)} longer. ${turns}` };
}

export interface Looks {
  name: string;
  each: { id: string; seconds: number }[];
  mean: number | null;
}

/** Recognition before the first pair, the next ones, OLL and PLL: one value for each solve. */
export function looks(solves: Broken[]): Looks[] {
  const row = (name: string, stages: number[]): Looks => {
    const each = solves.flatMap((s) => {
      const seconds = mean(some(stages.map((k) => s.parts.stages[k].look)));
      return seconds === null ? [] : [{ id: s.id, seconds }];
    });
    return { name, each, mean: mean(each.map((x) => x.seconds)) };
  };
  return [row('First pair', [1]), row('Next pairs', [2, 3, 4]), row('OLL', [5]), row('PLL', [6])];
}

export interface Case {
  name: string;
  seen: number;
  look: number;
  turning: number; // the rest of the stage
}

/** The last-layer cases met, slowest to recognise first. */
export function cases(solves: Broken[], kind: CaseKind): Case[] {
  const by = new Map<string, [number, number][]>();
  for (const { parts } of solves) {
    const name = parts[kind], s = parts.stages[kind === 'oll' ? 5 : 6];
    if (!name || name === 'skip' || s.look === null) continue;
    by.set(name, [...(by.get(name) || []), [s.look, s.end - s.start - s.look]]);
  }
  return [...by].map(([name, v]) => ({ name, seen: v.length, look: mean(v.map((x) => x[0]))!, turning: mean(v.map((x) => x[1]))! }))
    .sort((a, b) => b.look - a.look);
}

export interface Lever {
  key: 'f2l' | 'look' | 'cross';
  name: string;
  seconds: number; // what it costs in the average solve
}

/** What the average solve could lose. */
export function levers(solves: Broken[], avg: Average): Lever[] {
  const [cross] = avg.stages, best = mean(solves.map((s) => s.parts.cross_best))!;
  const each = cross.moves > 0 ? (cross.time - cross.paused) / cross.moves : 0;
  return [
    { key: 'f2l', name: 'Pause less in F2L', seconds: sum(avg.stages.slice(1, 5).map((s) => s.paused)) },
    { key: 'look', name: 'Recognise OLL and PLL sooner', seconds: (avg.stages[5].look ?? 0) + (avg.stages[6].look ?? 0) },
    { key: 'cross', name: 'Waste fewer cross moves', seconds: Math.max(0, cross.moves - best) * each },
  ];
}

/** Never healed, and could be. */
export const unhealed = (solves: Analysed[]) => solves.filter((s) => !s.parts && !s.status && s.can_heal).map((s) => s.id);

/** Round numbers from `low` to `high`, at most seven. */
export function ticks(low: number, high: number): number[] {
  const step = [0.25, 0.5, 1, 2, 5, 10, 20, 30, 60, 120, 300].find((s) => (high - low) / s <= 6) ?? 600;
  const out = [];
  for (let t = Math.ceil(low / step) * step; t <= high + 1e-9; t += step) out.push(t);
  return out;
}

/** A line through the values, broken where there is none. */
export function line(values: Seconds[], x: (i: number) => number, y: (v: number) => number): string {
  let d = '', on = false;
  values.forEach((v, i) => {
    if (typeof v === 'number') d += `${on ? 'L' : 'M'}${x(i).toFixed(1)} ${y(v).toFixed(1)}`;
    on = typeof v === 'number';
  });
  return d;
}
