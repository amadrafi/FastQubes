import { expect, test } from 'vitest';
import { average, broken, cases, halves, levers, line, looks, paused, ranges, spread, ticks, unhealed } from './analytics';
import type { Analysed, Parts } from './types';

/** A solve of seven stages of 2 s, each starting with a stop of `wait` s. */
function solve(id: number, wait: number, more: Partial<Analysed> = {}, parts: Partial<Parts> = {}): Analysed {
  const stages = Array.from({ length: 7 }, (_, k) => ({ start: 2 * k, end: 2 * k + 2, look: wait, moves: 10 }));
  return {
    id: `s${id}`, when: '2026-12-21T12:00:00', time: 14, penalty: '', status: 'verified', inspection: 8, can_heal: true, ao5: null, ao12: null,
    parts: { stages, pauses: stages.map((s) => [s.start, s.start + wait] as [number, number]), oll: '21', pll: 'T', cross_best: 6, rotations: 2, ...parts },
    ...more,
  };
}

test('the average solve splits each stage into paused and turning', () => {
  const avg = average(broken([solve(1, 0.5), solve(2, 1), solve(3, 0, { parts: null })]))!;
  expect(avg.count).toBe(2);
  expect(avg.stages.map((s) => s.name).slice(0, 2)).toEqual(['Cross', 'F2L 1']);
  expect(avg.stages[1]).toMatchObject({ time: 2, look: 0.75, paused: 0.75, moves: 10, tps: 8 });
  expect(avg.stages[0].look).toBeNull(); // the cross follows the start: nothing to recognise
  expect(avg.total).toMatchObject({ time: 14, paused: 5.25, moves: 70, fastest: 14 });
  expect(avg).toMatchObject({ pauses: 7, pause: 0.75, longest: 0.75 });
  expect(average([])).toBeNull();
});

test('a stage without moves counts as no recognition and no fastest time', () => {
  const skip = solve(1, 0.5);
  skip.parts!.stages[6] = { start: 12, end: 12, look: null, moves: 0 };
  const all = broken([skip, solve(2, 0.9)]), avg = average(all)!;
  expect(avg.stages[6]).toMatchObject({ time: 1, look: 0.9, fastest: 2, slowest: 2 });
  expect(looks(all)[3].each).toEqual([{ id: 's2', seconds: 0.9 }]);
  expect(average(broken([skip]))!.stages[6]).toMatchObject({ look: null, tps: null, fastest: null });
});

test('pauses are cut at the ends of a stage', () => {
  const p = solve(1, 0, {}, { pauses: [[1.5, 2.5], [6, 7]] }).parts!;
  expect(paused(p)).toBe(2);
  expect(paused(p, 2, 4)).toBe(0.5);
  expect(paused(p, 3, 4)).toBe(0);
});

test('the slower half is compared once there are enough solves, and blames what is true', () => {
  const of = (n: number, f: (i: number) => Analysed) => broken(Array.from({ length: n }, (_, i) => f(i)));
  expect(halves(of(7, (i) => solve(i, 0.5)))).toBeNull();
  const waits = halves(of(8, (i) => solve(i, i < 4 ? 0.2 : 0.5, { time: i < 4 ? 14 : 16.1 })))!;
  expect(waits.title).toBe('Pausing makes your slow solves slow');
  expect(waits.why).toBe('They take 2.1 s longer. 2.1 s of that is pausing, most of it in F2L.');
  const turns = halves(of(8, (i) => solve(i, 0.2, { time: i < 4 ? 14 : 16 })))!;
  expect(turns.title).toBe('Slower turning makes your slow solves slow');
  expect(turns.why).toBe('They take 2.0 s longer. 2.0 s of that is turning.');
});

test('cases come slowest first, without skips', () => {
  const all = broken([solve(1, 0.4), solve(2, 0.6), solve(3, 0.9, {}, { oll: '45' }), solve(4, 2, {}, { oll: 'skip' }), solve(5, 2, {}, { oll: null })]);
  expect(cases(all, 'oll')).toEqual([
    { name: '45', seen: 1, look: 0.9, turning: expect.closeTo(1.1) },
    { name: '21', seen: 2, look: 0.5, turning: 1.5 },
  ]);
});

test('levers are what the average solve could lose', () => {
  const all = broken([solve(1, 0.5)]);
  const [f2l, look, cross] = levers(all, average(all)!);
  expect(f2l.seconds).toBe(2);
  expect(look.seconds).toBe(1);
  expect(cross.seconds).toBeCloseTo(4 * 0.15); // 10 moves for 6, 1.5 s of turning
  const short = broken([solve(1, 0.5, {}, { cross_best: 12 })]); // slices count once: never below 0
  expect(levers(short, average(short)!)[2].seconds).toBe(0);
});

test('mean and spread leave out DNFs and add penalties', () => {
  const s = spread([solve(1, 0, { time: 10 }), solve(2, 0, { time: 10, penalty: '+2' }), solve(3, 0, { time: 5, penalty: 'DNF' })]);
  expect(s).toMatchObject({ mean: 11, goal: 11, under: 1, count: 3 });
  expect(s.sd).toBeCloseTo(Math.SQRT2);
  expect(spread([solve(1, 0, { penalty: 'DNF' })])).toEqual({ mean: null, sd: null, goal: null, under: 0, count: 1 });
});

test('ranges are those shorter than what there is', () => {
  expect(ranges(8)).toEqual([[0, 'All 8']]);
  expect(ranges(30)).toEqual([[12, 'Last 12'], [25, 'Last 25'], [0, 'All 30']]);
  expect(ranges(300).map(([n]) => n)).toEqual([50, 100, 200, 0]);
});

test('only solves never healed are offered for healing', () => {
  const none = { parts: null, status: null };
  expect(unhealed([solve(1, 0), solve(2, 0, none), solve(3, 0, { ...none, can_heal: false }), solve(4, 0, { parts: null, status: 'failed' })])).toEqual(['s2']);
});

test('ticks are round and few; lines break where a value is missing', () => {
  expect(ticks(10, 21)).toEqual([10, 12, 14, 16, 18, 20]);
  expect(ticks(0, 1)).toEqual([0, 0.25, 0.5, 0.75, 1]);
  expect(ticks(0, 700).length).toBeLessThan(8);
  expect(line([null, 1, 2, 'DNF', 3], (i) => i, (v) => v)).toBe('M1.0 1.0L2.0 2.0M4.0 3.0');
});
