// @vitest-environment jsdom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { beforeEach, expect, test, vi } from 'vitest';

const did = vi.hoisted(() => [] as unknown[]);
vi.mock('./api', () => ({
  ApiError: Error,
  api: async (_method: string, path: string, body?: object) => {
    did.push([path, body]);
    return body;
  },
}));

import { Welcome } from './components/welcome';
import { get, set, toAsk } from './store';
import type { Snapshot } from './types';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const queue = { length: 0, current: null, stage: null, paused: false };
const snap = (more: Partial<Snapshot>): Snapshot => ({ phase: 'idle', timer: {}, scramble: {}, check: {}, live: {}, last_solve: null, ...more });

beforeEach(() => {
  did.length = 0;
});

test('asked only while nothing was picked, and only where healing runs', () => {
  for (const [more, ask] of [
    [{ queue, settings: { heal_mode: null } }, true],
    [{ queue, settings: { heal_mode: 'manual' } }, false],
    [{ queue, settings: { heal_mode: 'auto' } }, false],
    [{ queue: null, settings: { heal_mode: null } }, false], // healing is off
    [{ queue, settings: {} }, false], // a server without the setting
  ] as [Partial<Snapshot>, boolean][]) {
    set({ snap: snap(more) });
    expect(toAsk(get())).toBe(ask);
  }
});

test.each(['auto', 'manual'])('picking %s changes nothing until Continue saves it', async (mode) => {
  set({ snap: snap({ queue, settings: { heal_mode: null } }) });
  const at = document.body.appendChild(document.createElement('div'));
  const root = createRoot(at);
  await act(async () => root.render(<Welcome />));
  await act(async () => at.querySelector<HTMLInputElement>(`input[value="${mode}"]`)!.click());
  expect(did).toEqual([]);
  expect(toAsk(get())).toBe(true);
  await act(async () => at.querySelector('button')!.click());
  expect(did).toEqual([['/api/settings', { heal_mode: mode }]]);
  expect(toAsk(get())).toBe(false);
  await act(async () => root.unmount());
  at.remove();
});
