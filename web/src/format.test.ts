import { expect, test } from 'vitest';
import { clockText, fmt, fmtBytes, fmtResult, passOf, pct, place, queueInfo, roughly } from './format';

test('singles are cut to hundredths, averages rounded', () => {
  expect(fmt(9.879)).toBe('9.87');
  expect(fmt(9.879, { round: true })).toBe('9.88');
  expect(fmt(62.345)).toBe('1:02.34');
  expect(fmt(59.999, { round: true })).toBe('1:00.00');
  expect(fmt(0.29)).toBe('0.29'); // 0.29 * 100 is 28.999...
  expect([fmt(null), fmt('DNF'), fmt(Infinity)]).toEqual(['–', 'DNF', 'DNF']);
});

test('penalties', () => {
  expect(fmtResult(12.34, '+2')).toEqual({ main: '14.34', note: '+' });
  expect(fmtResult(12.34, 'DNF')).toEqual({ main: 'DNF', note: '(12.34)' });
  expect(fmtResult(null)).toEqual({ main: '–', note: '' });
});

test('places, shares and times in words', () => {
  expect([1, 2, 3, 4, 11, 12, 20, 21, 113].map(place)).toEqual(['next', '2nd', '3rd', '4th', '11th', '12th', '20th', '21st', '113th']);
  expect([pct(0.999), pct(2), pct(null)]).toEqual(['99%', '100%', '0%']);
  expect([roughly(5), roughly(31), roughly(70), roughly(350), roughly(null)]).toEqual(['a few seconds', 'about 40 s', 'about 1 min', 'about 6 min', '']);
  expect(clockText(125.9)).toBe('2:05');
  expect(passOf('try 2 of 3 · pass 2 of 3 · stretch 4 of 9')).toBe('try 2 of 3 · pass 2 of 3');
  expect(passOf('verifying')).toBe('');
});

test('a solve in the healing queue', () => {
  const queue = { length: 2, current: 'a', stage: 'reading' as const, paused: false, queued: [{ id: 'b', position: 1, wait: 9 }] };
  expect(queueInfo(queue, 'a')).toEqual({ kind: 'current', progress: null, stage: 'reading', paused: false });
  expect(queueInfo(queue, 'b')).toEqual({ kind: 'queued', position: 1, wait: 9, paused: false });
  expect([queueInfo(queue, 'c'), queueInfo(null, 'a')]).toEqual([null, null]);
});

test('space on disk is in decimal MB, then GB', () => {
  expect([0, 1, 340.2e6, 999e6].map(fmtBytes)).toEqual(['0 MB', '1 MB', '340 MB', '999 MB']);
  expect([999.5e6, 1e9, 1.72e9, 23e9].map(fmtBytes)).toEqual(['1.0 GB', '1.0 GB', '1.7 GB', '23.0 GB']);
});
