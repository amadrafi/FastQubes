// What a solve was made of, stage by stage: recognition (hands still, striped) and execution (turning,
// solid). The solve page shows one solve's, the analytics page the average of many, drawn the same.

import { useEffect, useState } from 'react';
import { broken, mean } from '../src/analytics';
import { api } from '../src/api';
import { PALETTE } from '../src/cube3d';
import { fmtNum } from '../src/format';
import { get, sessionId, useStore } from '../src/store';
import type { Analytics, CaseKind } from '../src/types';
import type { Player } from './playback/player';
import type { SolveModel } from './playback/solve-model';
import { css } from './ui';

export const secs = (x: number | null | undefined) => fmtNum(x, 2);
export type Broken = ReturnType<typeof broken>;

// ---- the session's solves, as the analytics page takes them -------------------------------------------

let kept: Analytics | null = null;

export async function loadAnalytics(sid = sessionId(get())): Promise<Analytics | null> {
  if (!sid) return null;
  return (kept = await api<Analytics>('GET', `/api/analytics?session=${encodeURIComponent(sid)}`));
}

/** Null while they are asked for; read again whenever a solve of the session changes. */
export function useAnalytics(): { data: Analytics | null; failed: boolean } {
  const sid = useStore(sessionId);
  const solves = useStore((s) => s.solves);
  const [data, setData] = useState(kept);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    let alive = true;
    loadAnalytics(sid).then((got) => {
      if (!alive) return;
      setData(got);
      setFailed(false);
    }, () => alive && setFailed(true));
    return () => { alive = false; };
  }, [sid, solves]);
  return { data: data?.session === sid ? data : null, failed };
}

export interface Split {
  look: number | null; // recognition, seconds; null for the cross, which follows the start
  turn: number | null; // execution
}

/** The mean recognition and execution of each stage, over the solves that had to do it. */
export function usual(solves: Broken): Split[] {
  return Array.from({ length: 7 }, (_, k) => {
    const done = solves.map((s) => s.parts.stages[k]).filter((s) => s.look !== null);
    return {
      look: k ? mean(done.map((s) => s.look!)) : null,
      turn: mean(done.map((s) => s.end - s.start - (k ? s.look! : 0))),
    };
  });
}

// ---- drawing ------------------------------------------------------------------------------------------

/** Recognition, then execution, `most` seconds being the whole width. */
export function SplitBar({ look, turn, most }: { look: number | null; turn: number | null; most: number }) {
  const share = (x: number | null) => css({ width: `${(100 * (x || 0)) / most}%` });
  return (
    <span className="split" aria-hidden="true">
      {!!look && <i className="still" style={share(look)} />}
      {!!turn && <i className="turning" style={share(turn)} />}
    </span>
  );
}

export const SplitKeys = () => (
  <span className="keys-row"><span><i className="still" />recognition</span><span><i className="turning" />execution</span></span>
);

/** A last layer from above: its top and the stickers beside it. */
export function CasePicture({ sides, size = 36 }: { sides: Record<string, string>; size?: number }) {
  const at = (i: number) => 6 + i * 11;
  const cell = (key: string, colour: string, x: number, y: number, w: number, h: number) => (
    <rect key={key} x={x} y={y} width={w} height={h} rx="1.8" style={{ fill: PALETTE[colour] ?? 'var(--fill-2)' }} />
  );
  return (
    <svg className="case" width={size} height={size} viewBox="0 0 44 44" aria-hidden="true">
      {[...sides.U].map((c, i) => cell(`U${i}`, c, at(i % 3), at(Math.floor(i / 3)), 10, 10))}
      {[...sides.B].map((c, i) => cell(`B${i}`, c, at(i), 1, 10, 4))}
      {[...sides.F].map((c, i) => cell(`F${i}`, c, at(i), 39, 10, 4))}
      {[...sides.L].map((c, i) => cell(`L${i}`, c, 1, at(i), 4, 10))}
      {[...sides.R].map((c, i) => cell(`R${i}`, c, 39, at(i), 4, 10))}
    </svg>
  );
}

export const caseName = (kind: CaseKind, name: string) => (name === 'skip' ? 'Skipped' : kind === 'oll' ? `Case ${name}` : `${name} perm`);

// ---- one solve's --------------------------------------------------------------------------------------

/** Every stage of the solve; OLL and PLL with their case and what they usually take in the session. */
export function Stages({ id, player, model, stage }: { id: string; player: Player; model: SolveModel; stage: number }) {
  const { data } = useAnalytics();
  const { stages } = model;
  if (!stages) return null; // the timeline says why
  const parts = data?.solves.find((s) => s.id === id)?.parts;
  const typical = data ? usual(broken(data.solves)) : null;
  const splits = stages.map((s, k): Split => (s.moves ? { look: k ? s.recognition : null, turn: s.end - s.start - (k ? s.recognition : 0) } : { look: null, turn: null }));
  const most = Math.max(...stages.map((s) => s.end - s.start));
  return (
    <section className="glass panel sp-stages">
      <div className="panel-head"><h2>Stages</h2><SplitKeys /></div>
      <div className="st-row st-head" aria-hidden="true"><span /><span /><span>Recog.</span><span>Exec.</span><span>Total</span></div>
      {stages.map((s, k) => {
        const kind = ({ OLL: 'oll', PLL: 'pll' } as Record<string, CaseKind>)[s.name];
        const name = kind && parts?.[kind], sides = kind && name ? data?.cases[kind][name] : null;
        const { look, turn } = splits[k], normal = kind && s.moves ? typical?.[k] : null;
        const cell = (now: number | null, was?: number | null) => <span className="num">{secs(now)}{was != null && <small>{secs(was)}</small>}</span>;
        return (
          <button key={k} className={`st-row ${kind ? 'last-layer' : ''} ${k === stage ? 'now' : ''}`}
            aria-label={`${s.name}${name ? `, ${caseName(kind, name)}` : ''}: recognition ${secs(look)} s, execution ${secs(turn)} s${normal ? `, usually ${secs(normal.look)} and ${secs(normal.turn)}` : ''}. Go there.`}
            onClick={() => (s.range && model.list === 'moves' ? player.seekIndex(s.range[0]) : player.seek(s.start))}>
            <span className="st-name">
              {sides && <CasePicture sides={sides} size={34} />}
              <span>{s.name}{kind && <small>{s.moves ? name && caseName(kind, name) : 'Skipped'}</small>}</span>
            </span>
            <span><SplitBar look={look} turn={turn} most={most} />{normal && <small className="usual">usual</small>}</span>
            {cell(look, normal?.look)}{cell(turn, normal?.turn)}
            {cell(s.moves ? s.end - s.start : null, normal ? (normal.look ?? 0) + (normal.turn ?? 0) : null)}
          </button>
        );
      })}
    </section>
  );
}
