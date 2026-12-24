// A solve worked out for replaying: the cube after every move, the times the timeline spans, which
// stage each move belongs to, and what healing changed. Pure: no page, no clock.

import { SOLVED, type CubeModel, type Turn } from './cube3d';
import type { Change, Detail, Stage, TimedMove } from './types';

export type List = 'moves' | 'read'; // the best moves (healed), or as read
export type Move = TimedMove & { parsed: Turn | null };

export interface ShownMove {
  text: string;
  kind: '' | 'changed' | 'added' | 'removed';
  index?: number; // in the list replayed
  stage: number;
  title?: string;
}

/** Whether healing changed anything, so that there are two lists to switch between. */
export function hasDiff(d: Detail): boolean {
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
  tMin: number;
  tMax: number;
  stages: Stage[] | null;
  bestStage: number[]; // stage of each best move
  aligned: ReturnType<typeof alignChanges>;

  constructor(public detail: Detail, public list: List, cube: CubeModel) {
    const d = detail;
    this.moves = ((list === 'read' ? d.read : d.moves) || []).map((m) => ({ ...m, parsed: cube.parse(m.move) }));
    this.states = cube.states(d.held_state || SOLVED, this.moves.map((m) => m.parsed));
    const { start, end } = d.record || {};
    this.duration = typeof d.time === 'number' ? d.time : start != null && end != null ? end - start : 0;
    const first = this.moves.length ? Math.min(...this.moves.map((m) => m.start)) : 0;
    const last = this.moves.length ? Math.max(...this.moves.map((m) => m.end)) : 0;
    this.tMin = Math.min(0, first) - 0.25;
    this.tMax = Math.max(this.duration, last) + 0.25;
    this.stages = d.stages?.length ? d.stages : null;
    this.bestStage = (d.moves || []).map((m, i) => this.stageAt(m.start, i));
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

  /** Where a time is on the timeline, in percent. */
  x(t: number): number {
    return ((t - this.tMin) / (this.tMax - this.tMin)) * 100;
  }
}
