import { expect, test } from 'vitest';
import { CubeModel, SOLVED } from './cube3d';
import cubeJson from './mock/cube.json';
import { alignChanges, hasDiff, INSPECTION, SolveModel } from './solve-model';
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

test('a video is played from its start, with the inspection', () => {
  const d = solve({ moves: timed('R U'), video: '/video/a.mp4', video_offset: 9.2, record: { inspection: 9 } as Detail['record'] });
  const m = new SolveModel(d, 'moves', cube);
  expect([m.tMin, m.tFirst, m.inspection]).toEqual([-9.2, 0, 9]);
  // the inspection is drawn narrower than it was long, and a place on the line leads back to its time
  expect(m.x(0)).toBeCloseTo(18);
  for (const t of [-9.2, -4, 0, 1.3, m.tMax]) expect(m.timeAt(m.x(t))).toBeCloseTo(t);
  // the cube turned in the inspection is shown there; the solve starts where it did
  const turned = new SolveModel({ ...d, moves: [{ move: 'y', start: -6, end: -5.8 }, ...timed('R U')] }, 'moves', cube);
  expect([turned.tMin, turned.tFirst, turned.x(0)]).toEqual([-9.2, -6, 18]);
  const stages = [{ name: 'Cross', start: 0, end: 2, moves: 2, tps: 1, recognition: 0, range: [0, 3] as [number, number] }];
  const staged = new SolveModel({ ...turned.detail, stages }, 'moves', cube);
  expect(staged.shown().map((s) => s.stage)).toEqual([INSPECTION, 0, 0]);
  // no inspection: from the hold on, and nothing to name; no video: just before the first move
  const hold = new SolveModel({ ...d, video_offset: 0.4, record: {} }, 'moves', cube);
  expect([hold.tMin, hold.inspection]).toEqual([-0.4, null]);
  const bare = new SolveModel({ ...d, video: null }, 'moves', cube);
  expect([bare.tMin, bare.inspection]).toEqual([-0.25, null]);
});

test('the video and the moves keep together over frames that were dropped', () => {
  const marks: [number, number][] = [[0, -2], [59, -0.0333], [60, 0.5], [119, 2.4667]]; // 0.5 s lost at the start
  const d = solve({ moves: timed('R'), video: '/video/a.mp4', video_offset: 2, video_frames: { count: 120, marks } });
  const m = new SolveModel(d, 'moves', cube);
  expect(m.fromVideo(0, 4)).toBeCloseTo(-2);
  expect(m.fromVideo(2, 4)).toBeCloseTo(0.5); // frame 60 of a file that plays 30 a second
  expect(m.toVideo(0.5, 4)).toBeCloseTo(2);
  for (const v of [0.4, 1.9, 2.5, 3.8]) expect(m.toVideo(m.fromVideo(v, 4), 4)).toBeCloseTo(v);
  const plain = new SolveModel({ ...d, video_frames: null }, 'moves', cube);
  expect([plain.fromVideo(3, 4), plain.toVideo(1, 4)]).toEqual([1, 3]);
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
