// @vitest-environment jsdom
import { beforeEach, expect, test, vi } from 'vitest';

const mac: Record<string, boolean> = {};
vi.stubGlobal('matchMedia', (query: string) => ({ get matches() { return !!mac[query]; }, addEventListener: () => {} }));
const { applyLook, reduced } = await import('./look');
const root = document.documentElement.dataset;

beforeEach(() => {
  for (const key of Object.keys(mac)) delete mac[key];
  applyLook({ theme: 'system', glass: true, reduce_motion: false });
});

test('light or dark as the Mac, or as chosen', () => {
  expect(root.theme).toBe('light');
  mac['(prefers-color-scheme: dark)'] = true;
  applyLook();
  expect(root.theme).toBe('dark');
  applyLook({ theme: 'light' });
  expect(root.theme).toBe('light');
});

test('solid panels and less motion when asked for, by the Mac or in Settings', () => {
  expect([root.glass, root.motion, reduced()]).toEqual(['css', 'full', false]);
  applyLook({ glass: false, reduce_motion: true });
  expect([root.glass, root.motion, reduced()]).toEqual(['solid', 'reduced', true]);
  applyLook({ glass: true, reduce_motion: false });
  mac['(prefers-reduced-transparency: reduce)'] = mac['(prefers-reduced-motion: reduce)'] = true;
  applyLook();
  expect([root.glass, root.motion, reduced()]).toEqual(['solid', 'reduced', true]);
});
