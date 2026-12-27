// @vitest-environment jsdom
import { act } from 'react';
import { createRoot } from 'react-dom/client';
import { expect, test, vi } from 'vitest';

const said = vi.hoisted(() => [] as string[]);
vi.mock('./components/dialogs', () => ({ toast: (text: string) => said.push(text), confirmDialog: async () => false, promptDialog: async () => undefined }));

import { useBest, useMoments } from './moments';
import { set } from './store';
import type { HealStatus, Penalty, Snapshot, Summary } from './types';

(globalThis as { IS_REACT_ACT_ENVIRONMENT?: boolean }).IS_REACT_ACT_ENVIRONMENT = true;
const solve = (id: string, time: number, status: HealStatus | null = null, penalty: Penalty = ''): Summary =>
  ({ id, when: '', time, penalty, moves: 50, tps: 4, solved: true, healed: false, healing: false, status, video: false });
const snap = (phase: Snapshot['phase'], last: string | null): Snapshot => ({ phase, timer: {}, scramble: {}, check: {}, live: {}, last_solve: last, session: 's1' });
function Shown() {
  useMoments();
  const best = useBest();
  return <p>{best ? `best by ${best.by?.toFixed(2)}` : ''}</p>;
}

test('a new best is noticed, and taken back by a penalty; the end of a reconstruction is told', async () => {
  const at = document.body.appendChild(document.createElement('div')), root = createRoot(at);
  const show = (part: Parameters<typeof set>[0]) => act(async () => set(part));
  set({ snap: snap('idle', null), solves: [solve('a', 12), solve('b', 10, 'healing')] });
  await act(async () => root.render(<Shown />));
  expect(at.textContent).toBe('');
  await show({ snap: snap('stopped', 'c') });
  await show({ solves: [solve('c', 9), solve('a', 12), solve('b', 10, 'healing')] });
  expect(at.textContent).toBe('best by 1.00');
  await show({ solves: [solve('c', 9, null, '+2'), solve('a', 12), solve('b', 10, 'unsure')] });
  expect(at.textContent).toBe('');
  expect(said).toEqual(['10.00 is reconstructed']);
  await act(async () => root.unmount());
});
