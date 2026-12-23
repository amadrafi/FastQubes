import { expect, test } from 'vitest';
import { CubeModel, SOLVED } from './cube3d';
import cubeJson from './mock/cube.json';
import { alignChanges, hasDiff, SolveModel } from './solve-model';
import type { Change, Detail, TimedMove } from './types';

const cube = new CubeModel(cubeJson);
const timed = (text: string): TimedMove[] => text.split(' ').map((move, i) => ({ move, start: i, end: i + 0.5 }));
const change = (kind: Change['kind'], move: string | null, heard: string | null = move): Change => ({ kind, move, heard });
const solve = (part: Partial<Detail>) => ({ id: 'a', time: 5, penalty: '', moves: [], record: {}, ...part }) as unknown as Detail;

test('moves turn the cube as on paper', () => {
  expect(cube.states(SOLVED, "R U R' U'".split(' ').concat("U R U' R'".split(' '))).at(-1)).toBe(SOLVED);
  expect(cube.apply(SOLVED, 'M2')).not.toBe(SOLVED);
  expect(cube.parse("r2'")).toEqual({ base: 'Rw', turns: 2 });
  expect(cube.parse('Q')).toBeNull();
});

test('two healed quarter turns line up with the double they became', () => {
  const changes = [change('kept', 'R'), change('kept', "U'"), change('added', "U'", null), change('removed', null, 'F'), change('changed', 'L', "L'")];
  const at = alignChanges(changes, timed('R U2 L'), cube)!;
  expect(at.map((x) => x.index)).toEqual([0, 1, 1, null, 2]);
  expect(alignChanges(changes, timed('R U L'), cube)).toBeNull(); // they do not line up
  const cancelled = [change('kept', 'U'), change('added', "U'", null), change('kept', 'R')];
  expect(alignChanges(cancelled, timed('R'), cube)!.map((x) => x.index)).toEqual([null, null, 0]);
});

test('what is replayed at a time', () => {
  const d = solve({ moves: timed('R U'), read: timed('R'), stages: [
    { name: 'Cross', start: 0, end: 0.5, moves: 1, tps: 1, recognition: 0 },
    { name: 'F2L 1', start: 0.5, end: 2, moves: 1, tps: 1, recognition: 0.5 },
  ] });
  const m = new SolveModel(d, 'moves', cube);
  expect(m.at(-1)).toMatchObject({ current: -1, turn: null });
  expect(m.at(0.25)).toMatchObject({ current: 0, turn: { base: 'R', turns: 1, fraction: 0.5 }, partial: true });
  expect(m.at(0.7)).toMatchObject({ current: 0, state: cube.apply(SOLVED, 'R'), turn: null });
  expect([m.stageOf(-1), m.stageOf(0), m.stageOf(1), m.stageOf(9)]).toEqual([-1, 0, 1, -1]);
  expect([m.x(m.tMin), m.x(m.tMax)]).toEqual([0, 100]);
  expect(hasDiff(d)).toBe(true);
  expect(hasDiff(solve({ moves: timed('R'), read: timed('R'), changes: [change('kept', 'R')] }))).toBe(false);
});
