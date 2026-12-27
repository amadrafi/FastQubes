import { expect, test } from 'vitest';
import { timeSize } from './time-size';

test('the time goes by the shorter side, within bounds', () => {
  expect(timeSize(1320, 828)).toBe(166);
  expect(timeSize(880, 552)).toBe(111); // that window at 150%
  expect(timeSize(3000, 2000)).toBe(230);
  expect(timeSize(700, 300)).toBe(76);
  expect(timeSize(528, 331)).toBe(79);
  expect(timeSize(304, 211)).toBe(51); // the least window at 250%
});
