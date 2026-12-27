// @vitest-environment jsdom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';

const did = vi.hoisted(() => [] as unknown[]);
const served = vi.hoisted(() => ({ detail: null as any })); // eslint-disable-line
vi.mock('./api', () => ({
  ApiError: Error,
  api: async (method: string, path: string, body?: object) => {
    if (method === 'POST') did.push([path, body]);
    if (path.endsWith('/marks')) return { ...served.detail, doubts: { wide: 0, moments: served.detail.doubts.moments.map((m: { start: number }) => (m.start === (body as { start: number }).start ? { ...m, mark: (body as { mark: string }).mark } : m)) } };
    return path === '/api/state' ? { phase: 'idle', timer: {}, scramble: {}, check: {}, live: {}, queue: { length: 0, current: null, stage: null, paused: false } } : { sessions: [], solves: [] };
  },
}));

import { Rail } from './components/rail';
import { Reconstruction } from './components/reconstruction';
import cube from './mock/cube.json';
import { CubeModel, type CubeJson } from './cube3d';
import { Player } from './player';
import { SolveModel } from './solve-model';
import { set } from './store';
import type { Detail, Queue, Summary } from './types';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const summary: Summary = {
  id: 'a', when: '2026-12-21T12:00:00', time: 14, penalty: '', moves: 50, tps: 3.6, solved: false, healed: false, healing: false, status: null,
  can_heal: true, heal_stale: false, video: true,
};
const detail = (more: Partial<Detail>): Detail => ({ ...summary, video: '/video/a.mp4', moves: [], ...more });
const show = (queue: Queue | null) => set({ snap: { phase: 'idle', timer: {}, scramble: {}, check: {}, live: {}, queue, session: 's1' } });
const idle: Queue = { length: 0, current: null, stage: null, paused: false };

let at: HTMLElement, root: ReturnType<typeof createRoot>;
beforeEach(() => {
  did.length = 0;
  show(idle);
  at = document.body.appendChild(document.createElement('div'));
  root = createRoot(at);
});
afterEach(async () => {
  await act(async () => root.unmount());
  at.remove();
});
const draw = async (d: Detail) => {
  served.detail = d;
  const model = new SolveModel(d, 'moves', new CubeModel(cube as CubeJson)), player = new Player();
  player.setModel(model);
  await act(async () => root.render(<Reconstruction detail={d} player={player} model={model} onDetail={(got) => void draw(got)} />));
};
const panel = async (d: Partial<Detail>) => {
  await draw(detail(d));
  return { text: at.textContent!, cls: at.querySelector('section')!.className, button: at.querySelector('button') };
};

test('a solve never reconstructed calls for it, and the button asks', async () => {
  const { text, cls, button } = await panel({});
  expect(cls).toContain('todo');
  expect(text).toContain('Find the moves the camera missed');
  expect(button!.textContent).toBe('Reconstruct');
  await act(async () => button!.click());
  expect(did).toEqual([['/api/solves/a/heal', { action: 'start' }]]);
});

test('how it ended, with Retry where that can help', async () => {
  const end = (status: 'verified' | 'unsure' | 'failed', more: Partial<Detail> = {}) =>
    panel({ status, record: { healing: { status, note: 'solved after 4 fixes', models: 'turn_v6 + seq_v4 + heal 4.1' } }, ...more });
  let got = await end('failed');
  expect(got.text).toContain('Could not be reconstructed');
  expect(got.button!.className).toContain('primary');
  expect(got.button!.textContent).toBe('Retry');
  for (const status of ['unsure', 'verified'] as const) { // the engine's own difference, not said
    got = await end(status, { healed: true, changes: [{ kind: 'added', move: 'R', heard: null }] });
    expect(got.text).toMatch(/^Reconstructed1 move found or corrected\./);
    expect(got.text).not.toMatch(/verif|unsure|\bheal/i);
  }
  got = await end('unsure', { healed: false }); // found, but not taken
  expect(got.text).toContain('Could not be reconstructed');
});

test('moments in doubt are asked about one by one, and the answers saved', async () => {
  const moves = Array.from({ length: 20 }, (_, i) => ({ move: i % 2 ? 'R' : 'U', start: i, end: i + 0.2 }));
  const moment = (first: number) => ({ start: first, end: first + 0.2, first, last: first, mark: null });
  const press = (key: string) => act(async () => void document.body.dispatchEvent(new KeyboardEvent('keydown', { key, bubbles: true })));
  const { text, button } = await panel({ healed: true, status: 'unsure', moves, record: { healing: { status: 'unsure' } }, doubts: { wide: 0.5, moments: [moment(3), moment(8)] } });
  expect(text).toContain('2 moments could also be something else');
  expect(text).toContain('In long stretches the camera saw too little');
  expect(button!.textContent).toBe('Check 2 moments');
  await act(async () => button!.click());
  expect(at.textContent).toContain('Is this what you did?1 of 2');
  expect(at.querySelector('.ask')!.textContent).toBe('R');
  await press('y');
  expect(at.textContent).toContain('2 of 2');
  await press('n');
  expect(did).toEqual([['/api/solves/a/marks', { start: 3, mark: 'right' }], ['/api/solves/a/marks', { start: 8, mark: 'wrong' }]]);
  expect(at.textContent).toContain('Reconstructed, 1 moment wrong');
  const all = await panel({ healed: true, record: { healing: { status: 'unsure' } }, moves, doubts: { wide: 0, moments: [{ ...moment(3), mark: 'right' }] } });
  expect(all.text).toContain('Reconstructed and checked by you');
});

test('nothing is pressed for when the moves are right, or it cannot be done', async () => {
  const right = await panel({ outcome: { solved: true } });
  expect(right.text).toContain('The moves already end solved');
  expect(right.button!.className).not.toContain('primary');
  const never = await panel({ can_heal: false, heal_why_not: 'the solve is marked not solved (DNF)' });
  expect(never.text).toContain('It cannot be: the solve is marked not solved (DNF).');
  expect(never.button).toBeNull();
});

test('under way: its steps, and Stop', async () => {
  const progress = { stage: 'healing', step: 'healing', stages: ['reading', 'healing'], fraction: 0.5, overall: 0.7, text: 'pass 1 of 3', elapsed: 61, left: 30 } as const;
  show({ length: 1, current: 'a', stage: 'healing', paused: false, progress: { ...progress, stages: [...progress.stages] }, queued: [] });
  const { text, button } = await panel({ status: 'healing', healing: true });
  expect(text).toContain('Working out the moves70%');
  expect([...at.querySelectorAll('li')].map((x) => x.className)).toEqual(['past', 'now', '']);
  expect(text).not.toContain('pass 1'); // the engine's own words
  expect(button!.textContent).toBe('Stop');
});

test('the list offers it on each solve', async () => {
  set({ solves: [summary, { ...summary, id: 'b', status: 'failed' }, { ...summary, id: 'c', status: 'verified' }] });
  await act(async () => root.render(<Rail shown={{ view: 'timer', id: null }} />));
  const offers = [...at.querySelectorAll('.solve-row')].map((r) => r.querySelector('.mini.heal')?.getAttribute('aria-label') ?? null);
  expect(offers).toEqual(['Reconstruct', 'Retry', null]);
  await act(async () => show(null)); // a server without it
  expect(at.querySelector('.mini.heal')).toBeNull();
  await act(async () => show(idle));
  await act(async () => at.querySelectorAll<HTMLButtonElement>('.mini.heal')[1].click());
  expect(did).toEqual([['/api/solves/b/heal', { action: 'start' }]]);
});
