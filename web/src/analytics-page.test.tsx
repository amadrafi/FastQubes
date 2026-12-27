// @vitest-environment jsdom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { afterEach, beforeEach, expect, test, vi } from 'vitest';

const served = vi.hoisted(() => ({ solves: [] as unknown[], did: [] as string[] }));
vi.mock('./api', () => ({
  ApiError: Error,
  api: async (method: string, path: string) => {
    served.did.push(`${method} ${path}`);
    return path.startsWith('/api/analytics') ? { session: 's1', solves: served.solves, cases: { oll: {}, pll: {} } } : {};
  },
}));

import { AnalyticsPage } from './components/analytics-page';
import { set } from './store';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const solve = (id: string, more: object = {}) => ({
  id, when: '2026-12-21T12:00:00', time: 14, penalty: '', status: null, inspection: null, can_heal: true, ao5: null, ao12: null, parts: null, ...more,
});
const stages = Array.from({ length: 7 }, (_, k) => ({ start: 2 * k, end: 2 * k + 2, look: 0.5, moves: 10 }));
const parts = { stages, pauses: [[0, 0.5]], oll: '21', pll: 'T', cross_best: 6, rotations: 2 };

let at: HTMLElement, root: ReturnType<typeof createRoot>;
async function show(solves: unknown[]) {
  served.solves = solves;
  await act(async () => root.render(<AnalyticsPage />));
  return at.textContent!;
}

beforeEach(() => {
  served.did.length = 0;
  set({ currentSession: 's1', solves: [], stats: {}, route: { view: 'analytics', id: null } });
  at = document.body.appendChild(document.createElement('div'));
  root = createRoot(at);
});
afterEach(async () => {
  await act(async () => root.unmount());
  at.remove();
});

test('a session without solves says what will be here', async () => {
  expect(await show([])).toContain('No timed solves in this session yet');
});

test('without a whole solve it offers reconstruction, and asks for every one', async () => {
  const text = await show([solve('a'), solve('b'), solve('c', { status: 'failed' })]);
  expect(text).toContain('Reconstructing a solve finds the moves the camera missed');
  expect(text).toContain('From the 0 of 3 solves');
  expect(text).not.toContain('Last layer');
  const heal = [...at.querySelectorAll('button')].find((b) => b.textContent === 'Reconstruct 2 more')!;
  await act(async () => heal.click());
  expect(served.did.filter((x) => x.startsWith('POST'))).toEqual(['POST /api/solves/a/heal', 'POST /api/solves/b/heal']);
});

test('one whole solve is enough for its stages, not for a verdict', async () => {
  const text = await show([solve('a', { parts }), solve('b', { penalty: 'DNF' })]);
  expect(text).toContain('Last layer');
  expect(text).toContain('T perm');
  expect(text).toContain('Compared once 8 solves have their stages; here 1 has.');
  expect(text).not.toMatch(/NaN|undefined|Infinity/);
});

test('the last layer goes by the slowest, by recognition, execution or total', async () => {
  const last = (look: number, turning: number, pll: string) => solve(pll, {
    parts: { ...parts, pll, stages: [...stages.slice(0, 6), { start: 12, end: 12 + look + turning, look, moves: 12 }] },
  });
  await show([last(1, 1, 'T'), last(0.5, 3, 'V')]);
  const names = () => [...at.querySelectorAll('.cases')[1].querySelectorAll('tbody th')].map((x) => x.textContent);
  expect(names()).toEqual(['T perm', 'V perm']);
  await act(async () => [...at.querySelectorAll<HTMLButtonElement>('.an-order button')].find((b) => b.textContent === 'Execution')!.click());
  expect(names()).toEqual(['V perm', 'T perm']);
  expect(at.querySelectorAll('.cases-head dl')[1].textContent).toBe('Recognition0.75Execution2.00Total2.75');
});

test('only DNFs: no averages, and nothing breaks', async () => {
  expect(await show([solve('a', { penalty: 'DNF' })])).not.toMatch(/NaN|undefined|Infinity/);
});
