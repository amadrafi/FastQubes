// @vitest-environment jsdom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';

const did = vi.hoisted(() => [] as unknown[]);
vi.mock('./api', () => ({
  ApiError: Error,
  api: async (method: string, path: string, body?: object) => {
    if (method === 'POST') did.push([path, body]);
    return path === '/api/state' ? { phase: 'idle', timer: {}, scramble: {}, check: {}, live: {}, queue: { length: 0, current: null, stage: null, paused: false } } : { sessions: [], solves: [] };
  },
}));

import { Rail } from './components/rail';
import { Reconstruction } from './components/reconstruction';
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
const panel = async (d: Partial<Detail>) => {
  await act(async () => root.render(<Reconstruction detail={detail(d)} />));
  return { text: at.textContent!, cls: at.querySelector('section')!.className, button: at.querySelector('button') };
};

test('a solve never reconstructed calls for it, and the button asks', async () => {
  const { text, cls, button } = await panel({});
  expect(cls).toContain('todo');
  expect(text).toContain('Reads the video again');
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
  got = await end('unsure', { healed: true });
  expect(got.text).toContain('Reconstructed, not verifiedSolved after 4 fixes.');
  expect(got.button!.textContent).toBe('Retry');
  got = await end('verified', { healed: true });
  expect(got.text).toContain('Reconstructed and verified');
  expect(got.text).toContain('reconstruction 4.1');
  expect(got.button).toBeNull();
  for (const { text } of [got]) expect(text).not.toMatch(/\bheal/i);
});

test('nothing is pressed for when the moves are right, or it cannot be done', async () => {
  expect((await panel({ outcome: { solved: true } })).cls).toContain('off');
  const never = await panel({ can_heal: false, heal_why_not: 'the solve is marked not solved (DNF)' });
  expect(never.text).toContain('It cannot be: the solve is marked not solved (DNF).');
  expect(never.button).toBeNull();
});

test('under way: its steps, and Stop', async () => {
  const progress = { stage: 'healing', step: 'healing', stages: ['reading', 'healing'], fraction: 0.5, overall: 0.7, text: 'pass 1 of 3', elapsed: 61, left: 30 } as const;
  show({ length: 1, current: 'a', stage: 'healing', paused: false, progress: { ...progress, stages: [...progress.stages] }, queued: [] });
  const { text, button } = await panel({ status: 'healing', healing: true });
  expect(text).toContain('Reconstructing this solve · 70%');
  expect([...at.querySelectorAll('li')].map((x) => x.className)).toEqual(['done', 'now', 'todo']);
  expect(button!.textContent).toBe('Stop');
});

test('the list offers it on each solve', async () => {
  set({ solves: [summary, { ...summary, id: 'b', status: 'failed' }, { ...summary, id: 'c', status: 'verified' }] });
  await act(async () => root.render(<Rail />));
  const offers = [...at.querySelectorAll('.solve-row')].map((r) => r.querySelector('.mini.heal')?.getAttribute('aria-label') ?? null);
  expect(offers).toEqual(['Reconstruct', 'Retry', null]);
  await act(async () => show(null)); // a server without it
  expect(at.querySelector('.mini.heal')).toBeNull();
  await act(async () => show(idle));
  await act(async () => at.querySelectorAll<HTMLButtonElement>('.mini.heal')[1].click());
  expect(did).toEqual([['/api/solves/b/heal', { action: 'start' }]]);
});
