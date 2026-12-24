// @vitest-environment jsdom
import { beforeAll, beforeEach, expect, test, vi } from 'vitest';

const did = vi.hoisted(() => [] as string[]);
vi.mock('./api', () => ({
  ApiError: Error,
  api: async (method: string, path: string, body?: unknown) => {
    if (method !== 'GET') did.push(`${path.replace('/api/', '')} ${Object.values(body || {})}`);
    return {};
  },
}));

import { listen, page } from './keys';
import type { Player } from './player';
import { get, set } from './store';
import type { Snapshot, Summary } from './types';

const at = (phase: Snapshot['phase']) => set({ snap: { phase, timer: {}, scramble: {}, check: {}, live: {}, last_solve: 'last' } });
const key = (type: string, k: string, more: KeyboardEventInit = {}, on: Element = document.body) =>
  on.dispatchEvent(new KeyboardEvent(type, { key: k, code: k === ' ' ? 'Space' : k, bubbles: true, cancelable: true, ...more }));

beforeAll(listen);
beforeEach(() => {
  did.length = 0;
  set({ route: { view: 'timer', id: null }, menu: false, dialogs: [], solves: [] });
});

test('space is held and released; a repeated key is one press', () => {
  at('idle');
  key('keydown', ' ');
  key('keydown', ' ', { repeat: true });
  key('keyup', ' ');
  expect(did).toEqual(['input press', 'input release']);
});

test('any key stops the timer, but not Shift or a held one', () => {
  at('running');
  key('keydown', 'Shift');
  key('keydown', 'k', { repeat: true });
  expect(did).toEqual([]);
  key('keydown', 'k');
  at('stopped');
  key('keyup', 'k');
  expect(did).toEqual(['input press', 'input release']);
});

test('arrows change the scramble only between solves', () => {
  at('holding');
  key('keydown', 'ArrowRight');
  at('idle');
  key('keydown', 'ArrowRight');
  key('keydown', 'ArrowLeft');
  expect(did).toEqual(['scramble next', 'scramble prev']);
});

test('ctrl 2 gives the last solve +2', () => {
  at('stopped');
  key('keydown', '2', { ctrlKey: true });
  key('keydown', '2');
  expect(did).toEqual(['solves/last +2']);
});

test('typing in a field and an open menu keep their keys', () => {
  at('idle');
  const field = document.body.appendChild(document.createElement('input'));
  key('keydown', ' ', {}, field);
  set({ menu: true });
  key('keydown', ' ');
  key('keydown', 'Escape');
  expect(did).toEqual([]);
  expect(get().menu).toBe(false);
});

test('the timer takes no keys while the welcome screen asks', () => {
  at('idle');
  const queue = { length: 0, current: null, stage: null, paused: false };
  set({ snap: { ...get().snap!, queue, settings: { heal_mode: null } } });
  expect(key('keydown', ' ')).toBe(true); // left to the button in focus
  expect(key('keyup', ' ')).toBe(true);
  key('keydown', 'ArrowRight');
  key('keydown', '?');
  expect(did).toEqual([]);
  expect(get().dialogs).toEqual([]);
  set({ snap: { ...get().snap!, settings: { heal_mode: 'manual' } } });
  key('keydown', ' ');
  expect(did).toEqual(['input press']);
});

test('a hold is cancelled when the window loses focus', () => {
  at('idle');
  key('keydown', ' ');
  at('ready');
  window.dispatchEvent(new Event('blur'));
  expect(did).toEqual(['input press', 'input escape']);
});

test('on the solve page the player takes the keys, up and down change the solve', () => {
  const onKey = vi.fn();
  page.player = { onKey } as unknown as Player;
  set({ route: { view: 'solve', id: 'b' }, solves: ['a', 'b', 'c'].map((id) => ({ id }) as Summary) });
  key('keydown', ' ');
  expect(onKey).toHaveBeenCalledOnce();
  key('keydown', 'ArrowUp');
  expect(location.hash).toBe('#/solve/a');
});

test('A opens the analytics between solves, Escape goes back', () => {
  at('running');
  key('keydown', 'a'); // stops the timer, as any key
  key('keyup', 'a');
  expect(get().route.view).toBe('timer');
  at('idle');
  key('keydown', 'a', { metaKey: true });
  expect(location.hash).not.toBe('#/analytics');
  key('keydown', 'a');
  window.dispatchEvent(new HashChangeEvent('hashchange'));
  expect(get().route.view).toBe('analytics');
  key('keydown', ' '); // no attempt starts from here
  expect(did).toEqual(['input press', 'input release']);
  key('keydown', 'Escape');
  window.dispatchEvent(new HashChangeEvent('hashchange'));
  expect(get().route.view).toBe('timer');
});
