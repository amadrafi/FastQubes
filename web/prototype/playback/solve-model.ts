// A copy of web/src/solve-model.ts as it was being changed on the branch playback-inspection (27 December 2026):
// delete it, and import from ../src, once that branch is in main.

// A solve worked out for replaying: the cube after every move, the times the timeline spans, which
// stage each move belongs to, and what healing changed. Pure: no page, no clock.

import { SOLVED, type CubeModel, type Turn } from '../../src/cube3d';
import type { Change, Detail, Stage, TimedMove } from '../../src/types';

export type List = 'moves' | 'read'; // the best moves (healed), or as read
export type Move = TimedMove & { parsed: Turn | null };

export interface ShownMove {
  text: string;
  kind: '' | 'changed' | 'added' | 'removed';
  index?: number; // in the list replayed
  stage: number;
  title?: string;
}

/** What the branch adds to `Detail`. */
export type FilmedDetail = Omit<Detail, 'video_offset'> & {
  video_offset?: number | null; // seconds of video before the timer started
  video_frames?: { count: number; marks: [number, number][] } | null; // when its frames were taken
};

export const INSPECTION = -2; // the "stage" of the cube's turns in the inspection
const LEAD = 0.25; // seconds shown before a solve without a video, and after every solve
const BEFORE = 0.18; // most of the timeline's width that the time before the solve takes

/** Between the points `xs` -> `ys` (both rising) on straight lines, and on past the ends. */
function along(x: number, xs: number[], ys: number[]): number {
  let k = 1;
  while (k < xs.length - 1 && xs[k] < x) k++;
  const f = (x - xs[k - 1]) / (xs[k] - xs[k - 1] || 1);
  return ys[k - 1] + f * (ys[k] - ys[k - 1]);
}

/** Whether healing changed anything, so that there are two lists to switch between. */
export function hasDiff(d: FilmedDetail): boolean {
  if (!d.read) return false;
  if ((d.changes || []).some((c) => c.kind !== 'kept')) return true;
  const text = (list?: TimedMove[]) => (list || []).map((m) => m.move).join(' ');
  return text(d.moves) !== text(d.read);
}

/** Healing's changes lined up with the best moves: `index` is the best move each became (null:
 * removed, or cancelled out). Healed moves are tidied, so several changes can make one move
 * (U' U' -> U2) or none (U U'). Null when they do not line up. */
export function alignChanges(changes: Change[] | null | undefined, moves: TimedMove[], cube: CubeModel) {
  const best = moves.map((m) => cube.parse(m.move));
  if (!changes?.length || best.some((b) => !b)) return null;
  const out = changes.map((change) => ({ change, index: null as number | null }));
  const kept = out.filter((o) => o.change.kind !== 'removed').map((o) => ({ o, mv: cube.parse(o.change.move) }));
  if (kept.some((k) => !k.mv)) return null;
  let i = 0, j = 0;
  while (i < kept.length) {
    const { base } = kept[i].mv!;
    const want = best[j]?.base === base ? best[j]!.turns % 4 : 0;
    let sum = 0;
    const group = [];
    while (i < kept.length && kept[i].mv!.base === base) {
      sum += kept[i].mv!.turns;
      group.push(kept[i++]);
      if (sum % 4 === want) break;
    }
    if (sum % 4 !== want) return null;
    if (want) {
      for (const g of group) g.o.index = j;
      j++;
    }
  }
  return j === best.length ? out : null;
}

export class SolveModel {
  moves: Move[];
  states: string[]; // states[k]: the cube after the first k moves
  duration: number;
  tMin: number; // where playing starts: the video's first frame, with the inspection
  tFirst: number; // just before the first move: the cube may be turned in the inspection
  tMax: number;
  inspection: number | null; // seconds of inspection the video shows
  private split: number; // share of the timeline before the timer start
  stages: Stage[] | null;
  bestStage: number[]; // stage of each best move
  aligned: ReturnType<typeof alignChanges>;

  constructor(public detail: FilmedDetail, public list: List, cube: CubeModel) {
    const d = detail;
    this.moves = ((list === 'read' ? d.read : d.moves) || []).map((m) => ({ ...m, parsed: cube.parse(m.move) }));
    this.states = cube.states(d.held_state || SOLVED, this.moves.map((m) => m.parsed));
    const { start, end } = d.record || {};
    this.duration = typeof d.time === 'number' ? d.time : start != null && end != null ? end - start : 0;
    const first = this.moves.length ? Math.min(...this.moves.map((m) => m.start)) : 0;
    const last = this.moves.length ? Math.max(...this.moves.map((m) => m.end)) : 0;
    const before = d.video ? d.video_offset || 0 : 0;
    this.tFirst = Math.min(0, first);
    this.tMin = before > 0 ? Math.min(this.tFirst, -before) : this.tFirst - LEAD;
    this.tMax = Math.max(this.duration, last) + LEAD;
    const used = d.record?.inspection;
    this.inspection = typeof used === 'number' && before > 0 ? Math.min(used, before) : null;
    this.split = Math.min(BEFORE, -this.tMin / (this.tMax - this.tMin));
    this.stages = d.stages?.length ? d.stages : null;
    this.bestStage = (d.moves || []).map((m, i) =>
      this.stages && this.inspection !== null && m.end <= 0 ? INSPECTION : this.stageAt(m.start, i));
    this.aligned = list === 'moves' ? alignChanges(d.changes, d.moves || [], cube) : null;
  }

  /** The stage at a time; a best move's (`index`) from the server's index ranges when it sent
   * them. A stage starts where the one before ended; its first move comes after `recognition`. */
  stageAt(t: number, index: number | null = null): number {
    if (!this.stages) return -1;
    if (index !== null) {
      const k = this.stages.findIndex((s) => s.range && index >= s.range[0] && index < s.range[1]);
      if (k >= 0) return k;
    }
    return Math.max(0, this.stages.findLastIndex((s) => t >= s.start - 1e-6));
  }

  /** The stage of a move of the list replayed. */
  stageOf(index: number): number {
    if (!this.stages || !this.moves[index]) return -1;
    return this.list === 'moves' ? this.bestStage[index] : this.stageAt(this.moves[index].start);
  }

  /** Per move of the best list: what healing did to it. */
  changeKinds(): (Change['kind'] | undefined)[] {
    const kinds: (Change['kind'] | undefined)[] = [];
    for (const { change, index } of this.aligned || []) {
      if (index === null || change.kind === 'kept') continue;
      if (kinds[index] !== 'changed') kinds[index] = change.kind;
    }
    return kinds;
  }

  /** The moves as written on the page, removed ones included. */
  shown(): ShownMove[] {
    if (!this.aligned) {
      return this.moves.map((m, i) => ({
        text: m.move, kind: '', index: i, stage: this.list === 'moves' ? this.bestStage[i] : -1,
      }));
    }
    let near = 0; // removed moves are placed by their neighbours
    return this.aligned.map(({ change: c, index }) => {
      if (index !== null) near = this.bestStage[index];
      if (c.kind === 'removed') {
        return { text: c.heard || '', kind: 'removed', stage: near, title: `Read as ${c.heard}, removed in the reconstruction` };
      }
      const whole = index !== null ? this.detail.moves[index].move : null;
      const title = [
        c.kind === 'changed' ? `Read as ${c.heard}` : c.kind === 'added' ? 'Added in the reconstruction' : '',
        whole === null ? '(cancels out)' : whole !== c.move ? `(part of ${whole})` : '',
      ];
      return {
        text: c.move || '', kind: c.kind === 'kept' ? '' : c.kind, index: index ?? undefined, stage: near,
        title: title.filter(Boolean).join(' ') || undefined,
      };
    });
  }

  /** The move under way or last done at `t` (-1: none), the state to show, and the turn. */
  at(t: number) {
    let k = 0;
    while (k < this.moves.length && this.moves[k].start <= t) k++;
    const m = this.moves[k - 1];
    if (m?.parsed && t < m.end) {
      const fraction = Math.max(0, Math.min(1, (t - m.start) / Math.max(1e-3, m.end - m.start)));
      return { current: k - 1, state: this.states[k - 1], turn: { ...m.parsed, fraction }, partial: true };
    }
    return { current: k - 1, state: this.states[k], turn: null, partial: false };
  }

  /** Where a time is on the timeline, in percent. The time before the solve is drawn narrower
   * when it is long, so that an inspection leaves the solve its room. */
  x(t: number): number {
    return 100 * (t < 0 ? this.split * (1 - t / this.tMin) : this.split + (1 - this.split) * (t / this.tMax));
  }

  /** The time at a place on the timeline, in percent. */
  timeAt(x: number): number {
    const f = x / 100;
    return f < this.split ? this.tMin * (1 - f / this.split) : ((f - this.split) / (1 - this.split)) * this.tMax;
  }

  /** The solve's time when the video, `length` seconds long, is at `v`, and the other way round.
   * The file plays its frames evenly; when they were taken says `video_frames`. */
  fromVideo(v: number, length: number): number {
    const f = this.detail.video_frames;
    if (!f || f.marks.length < 2 || !(length > 0)) return v - (this.detail.video_offset || 0);
    return along((v / length) * f.count, f.marks.map((m) => m[0]), f.marks.map((m) => m[1]));
  }

  toVideo(t: number, length: number): number {
    const f = this.detail.video_frames;
    if (!f || f.marks.length < 2 || !(length > 0)) return t + (this.detail.video_offset || 0);
    return (along(t, f.marks.map((m) => m[1]), f.marks.map((m) => m[0])) / f.count) * length;
  }
}
