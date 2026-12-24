import { beforeEach, expect, test } from 'vitest';
import { clock, syncClocks, timerFace } from './clock';
import type { Snapshot, Summary } from './types';

const snap = (phase: Snapshot['phase'], timer: Snapshot['timer'] = {}, more: Partial<Snapshot> = {}): Snapshot =>
  ({ phase, timer, scramble: {}, check: {}, live: {}, ...more });

beforeEach(() => {
  clock.run = clock.insp = null;
});

test('the clock runs on between snapshots and never steps back', () => {
  syncClocks(snap('running', { elapsed: 1 }), 5000);
  expect(timerFace(snap('running'), null, 5500).text).toBe('1.50');
  syncClocks(snap('running', { elapsed: 1.9 }), 6000); // this snapshot was 100 ms on its way
  expect(timerFace(snap('running'), null, 6000).text).toBe('2.00');
  syncClocks(snap('running', { elapsed: 2.6 }), 6500); // the page is behind: catches up
  expect(timerFace(snap('running'), null, 6500).text).toBe('2.60');
  syncClocks(snap('stopped'), 7000);
  expect(clock.run).toBeNull();
});

test('inspection counts down, then says the penalty', () => {
  const at = (inspection: number) => {
    clock.insp = null;
    const s = snap('inspecting', { inspection });
    syncClocks(s, 0);
    const { text, cls } = timerFace(s, null, 0);
    return `${text} ${cls}`;
  };
  expect([0, 14.2, 15.5, 17.1].map(at)).toEqual(['15 inspect ', '1 inspect ', '+2 inspect late', 'DNF inspect dnf']);
});

test('holding, ready and waiting say what to do', () => {
  expect(timerFace(snap('holding'), null, 0)).toEqual({ text: '0.00', cls: 'holding', hint: 'Keep holding' });
  expect(timerFace(snap('ready'), null, 0).hint).toBe('Release to start');
  expect(timerFace(snap('idle', {}, { settings: { inspection: true } }), null, 0).hint).toBe('Press space or tap here to inspect');
});

test('a result with its penalty and what was tracked', () => {
  const last = { id: 'a', moves: 52, tps: 4.13, status: 'verified' } as Summary;
  const s = snap('stopped', { inspection: 7.31, result: { time: 12.345, penalty: '+2' } });
  expect(timerFace(s, last, 0)).toEqual({ text: '14.34', cls: '', hint: '12.34 + 2 · inspection 7.3 s · 52 moves · 4.1 TPS · verified' });
  const queue = { length: 1, current: null, stage: null, paused: false, queued: [{ id: 'a', position: 1, wait: 0 }] };
  expect(timerFace({ ...s, queue }, last, 0).hint).toContain('next in the reconstruction queue');
});
