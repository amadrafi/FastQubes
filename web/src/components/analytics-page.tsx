// Analytics: how the session goes, and what its solves are made of: stages, pauses, recognition and
// execution, last-layer cases. The numbers are worked out in ../analytics.ts.

import { type ReactNode, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { go, healSolves, openSolve } from '../actions';
import { average, type Average, broken, cases, ENOUGH, type Half, halves, levers, line, looks, mean, ranges, result, spread, STAGES, ticks, unhealed } from '../analytics';
import { fmt, fmtNum, fmtResult } from '../format';
import { useStore } from '../store';
import type { Analysed, Analytics, CaseKind } from '../types';
import { type Broken, caseName, CasePicture, secs, SplitBar, SplitKeys, useAnalytics, usual } from './stages';
import { css, IconButton, Range, Rolling, Segmented } from './ui';

export function AnalyticsPage() {
  const { data, failed } = useAnalytics();
  const [range, setRange] = useState(0);
  const solves = data?.solves || [];
  const options = ranges(solves.length);
  const picked = options.some(([n]) => n === range) ? range : 0;
  const shown = useMemo(() => (picked ? solves.slice(-picked) : solves), [data, picked]);
  const parts = useMemo(() => broken(shown), [shown]);
  const avg = useMemo(() => average(parts), [parts]);
  return (
    <section className="an">
      <header className="an-head">
        <IconButton icon="arrow-left" label="Back to the timer" keys="Esc" className="round glass" onClick={() => go('#/')} />
        <h1>Analytics</h1>
        {options.length > 1 && <Segmented label="Solves to include" options={options} value={picked} onPick={setRange} />}
      </header>
      {!data ? <p className="an-empty">{failed ? 'The analytics could not be loaded. They are asked for again after the next solve.' : ''}</p>
        : !solves.length ? <p className="an-empty">No timed solves in this session yet. Your averages show up here with the first one.</p>
          : (
            <>
              <Times solves={shown} count={solves.length} />
              <LastLayer solves={parts} data={data} />
              <AverageSolve avg={avg} parts={parts} solves={shown} />
              {avg && (
                <>
                  <Recognition solves={parts} />
                  <FastAndSlow solves={parts} />
                  <WhatIf avg={avg} solves={parts} base={spread(shown).mean} />
                  <Moves avg={avg} solves={parts} shown={shown} />
                </>
              )}
            </>
          )}
    </section>
  );
}

const Panel = ({ title, side, say, wide, children }: { title?: string; side?: ReactNode; say?: string; wide?: boolean; children: ReactNode }) => (
  <section className={`glass panel an-panel ${wide ? 'wide' : ''}`} aria-label={title}>
    {title && <div className="panel-head"><h2>{title}</h2>{side}</div>}
    {say && <p className="an-say">{say}</p>}
    {children}
  </section>
);

/** The width an element has, for charts drawn at their real size. */
function useWidth(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current!;
    const measure = () => setWidth(el.clientWidth);
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  return [ref, width];
}

// ---- times -------------------------------------------------------------------------------------------

function Times({ solves, count }: { solves: Analysed[]; count: number }) {
  const st = useStore((s) => s.stats) || {};
  const newest = useStore((s) => s.solves.find((x) => x.time !== null));
  const { mean: m, sd, goal, under } = spread(solves);
  const tile = (name: string, value: string, note: string) => (
    <div key={name}><span>{name}</span><b className={value === '–' ? 'none' : ''}><Rolling text={value} /></b><small>{note}</small></div>
  );
  const ao = (n: 5 | 12 | 50 | 100) => (count < n ? null : tile(`ao${n}`, fmt(st[`ao${n}`], { round: true }), `best ${fmt(st[`best_ao${n}`], { round: true })}`));
  return (
    <Panel wide>
      <div className="an-tiles">
        {tile('Single', newest ? fmtResult(newest.time, newest.penalty).main : '–', `best ${fmt(st.best)}`)}
        {([5, 12, 50, 100] as const).map(ao)}
        {tile('Mean', fmt(m, { round: true }), sd === null ? '' : `give or take ${secs(sd)}`)}
        {goal ? tile(`Under ${goal}`, String(under), `of ${solves.length} solves`) : null}
      </div>
      <TimesChart key={solves.length} solves={solves} first={count - solves.length + 1} />
    </Panel>
  );
}

const HIGH = 210, LEFT = 34, TOP = 12, BOTTOM = 180, RIGHT = 58;
const moment = (when: string) => new Date(when).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

function TimesChart({ solves, first }: { solves: Analysed[]; first: number }) {
  const [box, width] = useWidth();
  const [over, setOver] = useState<number | null>(null);
  const v = solves.map(result), known = v.filter((x) => x !== null);
  if (!known.length) return <div ref={box} />;
  const low = Math.floor(Math.min(...known)) - 1, high = Math.ceil(Math.max(...known)) + 1, best = Math.min(...known);
  const step = (width - LEFT - RIGHT - 12) / Math.max(1, solves.length - 1);
  const x = (i: number) => LEFT + 12 + i * step;
  const y = (t: number) => BOTTOM - ((t - low) / (high - low)) * (BOTTOM - TOP);
  const near = (e: React.MouseEvent) => Math.max(0, Math.min(solves.length - 1, Math.round((e.clientX - box.current!.getBoundingClientRect().left - x(0)) / step) || 0));
  const s = over === null ? null : solves[over];
  const ends = (['ao5', 'ao12'] as const).flatMap((k) => {
    const at = solves[solves.length - 1][k];
    return typeof at === 'number' ? [{ k, y: y(at) + 4 }] : [];
  }).sort((a, b) => a.y - b.y);
  if (ends.length === 2 && ends[1].y - ends[0].y < 14) ends[1].y = ends[0].y + 14; // names side by side stay apart
  const onKey = (e: React.KeyboardEvent) => {
    const at = over ?? solves.length - 1;
    if (e.key === 'ArrowLeft') setOver(Math.max(0, at - 1));
    else if (e.key === 'ArrowRight') setOver(Math.min(solves.length - 1, at + 1));
    else if (e.key === 'Enter') openSolve(solves[at].id);
    else return;
    e.preventDefault();
  };
  return (
    <div ref={box} className="times" tabIndex={0} role="img" onKeyDown={onKey} onFocus={() => setOver((now) => now ?? solves.length - 1)} onBlur={() => setOver(null)}
      aria-label="The time of every solve with the running averages of 5 and of 12. Left and right go through the solves, Enter opens one."
      onPointerMove={(e) => setOver(near(e))} onPointerLeave={() => setOver(null)} onPointerDown={(e) => e.preventDefault()} onClick={(e) => openSolve(solves[near(e)].id)}>
      {width > 0 && (
        <svg width={width} height={HIGH} aria-hidden="true">
          {ticks(low, high).map((t) => (
            <g key={t}>
              <line className="grid" x1={LEFT} x2={width - RIGHT} y1={y(t)} y2={y(t)} />
              <text x={LEFT - 8} y={y(t) + 4} textAnchor="end">{t < 60 ? t : `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`}</text>
            </g>
          ))}
          <text x={x(0)} y={HIGH - 6} textAnchor="middle">{first}</text>
          <text x={x(solves.length - 1)} y={HIGH - 6} textAnchor="middle">{first + solves.length - 1}</text>
          {over !== null && <line className="at" x1={x(over)} x2={x(over)} y1={TOP - 4} y2={BOTTOM} />}
          <g className="drawn">
            {v.map((t, i) => (t === null ? <text key={i} className="dnf" x={x(i)} y={BOTTOM - 2} textAnchor="middle">DNF</text>
              : <circle key={i} className={`${t === best ? 'record' : ''} ${i === over ? 'now' : ''}`} cx={x(i)} cy={y(t)} r={i === over ? 6 : solves.length > 200 ? 2.5 : 4} />))}
            <path className="ao12" d={line(solves.map((one) => one.ao12), x, y)} />
            <path className="ao5" d={line(solves.map((one) => one.ao5), x, y)} />
          </g>
          {ends.map((e) => <text key={e.k} className={`end ${e.k}`} x={width - RIGHT + 10} y={e.y}>{e.k}</text>)}
        </svg>
      )}
      {s && over !== null && (
        <div className="chart-tip" style={css({ left: Math.max(78, Math.min(width - 78, x(over))) })}>
          <b>{fmtResult(s.time, s.penalty).main}{s.penalty === '+2' && '+'}</b><span>Solve {first + over}, {moment(s.when)}</span>
          <span><i className="ao5" />ao5 <b>{fmt(s.ao5, { round: true })}</b></span><span><i className="ao12" />ao12 <b>{fmt(s.ao12, { round: true })}</b></span>
        </div>
      )}
    </div>
  );
}

// ---- the last layer ------------------------------------------------------------------------------------

type Order = 'look' | 'turning' | 'both';
const ORDERS: [Order, string][] = [['look', 'Recognition'], ['turning', 'Execution'], ['both', 'Total']];
const FEW = 5;

function LastLayer({ solves, data }: { solves: Broken; data: Analytics }) {
  const [order, setOrder] = useState<Order>('look');
  if (!solves.length) return null;
  return (
    <Panel wide title="Last layer" side={<div className="an-order"><SplitKeys /><span>Slowest</span><Segmented label="Slowest first by" options={ORDERS} value={order} onPick={setOrder} /></div>}>
      <div className="an-pair">
        <Cases kind="oll" solves={solves} data={data} order={order} />
        <Cases kind="pll" solves={solves} data={data} order={order} />
      </div>
    </Panel>
  );
}

function Cases({ kind, solves, data, order }: { kind: CaseKind; solves: Broken; data: Analytics; order: Order }) {
  const [all, setAll] = useState(false);
  const by = (c: { look: number; turning: number }) => (order === 'both' ? c.look + c.turning : c[order]);
  const rows = cases(solves, kind).sort((a, b) => by(b) - by(a));
  const most = Math.max(0.01, ...rows.map((r) => r.look + r.turning));
  const whole = usual(solves)[kind === 'oll' ? 5 : 6], total = (whole.look ?? 0) + (whole.turn ?? 0);
  return (
    <div className="cases">
      <div className="cases-head">
        <h3>{kind.toUpperCase()}</h3>
        <dl>
          <div><dt>Recognition</dt><dd>{secs(whole.look)}</dd></div><div><dt>Execution</dt><dd>{secs(whole.turn)}</dd></div><div><dt>Total</dt><dd>{secs(total)}</dd></div>
        </dl>
      </div>
      <table>
        <thead><tr><th>Case</th><th>Seen</th><th aria-hidden="true" /><th>Recog.</th><th>Exec.</th><th>Total</th></tr></thead>
        <tbody>
          {rows.slice(0, all ? undefined : FEW).map((r) => (
            <tr key={r.name}>
              <th><span>{data.cases[kind][r.name] && <CasePicture sides={data.cases[kind][r.name]} size={34} />}{caseName(kind, r.name)}</span></th>
              <td>{r.seen}</td>
              <td className="bar"><SplitBar look={r.look} turn={r.turning} most={most} /></td>
              <td className={order === 'look' ? 'by' : ''}>{secs(r.look)}</td><td className={order === 'turning' ? 'by' : ''}>{secs(r.turning)}</td><td className={order === 'both' ? 'by' : ''}>{secs(r.look + r.turning)}</td>
            </tr>
          ))}
        </tbody>
      </table>
      {rows.length > FEW && <button className="btn small ghost" onClick={() => setAll(!all)}>{all ? 'Show fewer' : `Show all ${rows.length}`}</button>}
    </div>
  );
}

// ---- the average solve -----------------------------------------------------------------------------------

function AverageSolve({ avg, parts, solves }: { avg: Average | null; parts: Broken; solves: Analysed[] }) {
  const [asking, setAsking] = useState(false);
  const ids = unhealed(solves), split = usual(parts), most = Math.max(...split.map((s) => (s.look ?? 0) + (s.turn ?? 0)));
  return (
    <Panel wide title="Your average solve" side={avg && <SplitKeys />}
      say={avg ? `You stop ${Math.round(avg.pauses)} times, ${secs(avg.pause)} s each time: ${Math.round((100 * avg.total.paused) / (avg.total.time || 1))}% of the solve. The longest stop is ${secs(avg.longest)} s on average.`
        : 'Stages and recognition need the moves of a whole solve. Reconstructing a solve finds the moves the camera missed.'}>
      {avg && (
        <div className="an-scroll">
          <table className="an-stages">
            <thead><tr><th>Stage</th><th aria-hidden="true" /><th>Recognition</th><th>Execution</th><th>Total</th><th>Paused in all</th><th>Moves</th><th>Turns a second</th><th>Fastest</th></tr></thead>
            <tbody>
              {avg.stages.map((s, k) => (
                <tr key={s.name}>
                  <th>{STAGES[k]}</th><td className="bar"><SplitBar {...split[k]} most={most} /></td>
                  <td>{secs(split[k].look)}</td><td>{secs(split[k].turn)}</td><td className="by">{secs(s.time)}</td><td>{secs(s.paused)}</td>
                  <td>{fmtNum(s.moves)}</td><td>{fmtNum(s.tps)}</td><td>{secs(s.fastest)}</td>
                </tr>
              ))}
            </tbody>
            <tfoot>
              <tr>
                <th>Whole solve</th><td /><td>{secs(avg.total.look)}</td><td>{secs(avg.total.time - avg.total.look)}</td><td className="by">{secs(avg.total.time)}</td><td>{secs(avg.total.paused)}</td>
                <td>{fmtNum(avg.total.moves)}</td><td>{fmtNum(avg.total.tps)}</td><td>{secs(avg.total.fastest)}</td>
              </tr>
            </tfoot>
          </table>
        </div>
      )}
      <div className="an-foot">
        <p>From the {avg?.count ?? 0} of {solves.length} solves whose moves reach solved. {avg && 'A pause is over 0.3 s with no turn.'}</p>
        {ids.length > 0 && (
          <button className="btn" disabled={asking} title="About 2 minutes a solve, on this Mac" onClick={async () => {
            setAsking(true);
            await healSolves(ids);
            setAsking(false);
          }}>{ids.length === 1 ? 'Reconstruct 1 more' : `Reconstruct ${ids.length} more`}</button>
        )}
      </div>
    </Panel>
  );
}

// ---- recognition, halves, what if, moves -------------------------------------------------------------------

function Recognition({ solves }: { solves: Broken }) {
  const rows = looks(solves);
  const all = rows.flatMap((r) => r.each.map((d) => d.seconds)).sort((a, b) => a - b);
  // Up to the 95th percentile: the odd long stop sits at the edge, or the others huddle at 0.
  const most = Math.max(1, Math.ceil((all[Math.floor(0.95 * (all.length - 1))] ?? 1) * 2) / 2);
  const at = (t: number) => css({ left: `${(100 * Math.min(t, most)) / most}%` });
  return (
    <Panel title="Recognition" say="The stop before the first turn. A dot is one solve, the line your average.">
      <div className="dots">
        {rows.map((r) => (
          <div key={r.name} className="dots-row">
            <span>{r.name}</span>
            <div className="dots-line">
              {r.each.map((d) => <button key={d.id} tabIndex={-1} style={at(d.seconds)} title={`${secs(d.seconds)} s. Open the solve.`} onClick={() => openSolve(d.id)} />)}
              {r.mean !== null && <i style={at(r.mean)} />}
            </div>
            <b>{secs(r.mean)}</b>
          </div>
        ))}
        <div className="dots-row scale"><span /><div className="dots-line">{ticks(0, most).map((t) => <span key={t} style={at(t)}>{t}{t === most ? `${(all.at(-1) ?? 0) > most ? '+' : ''} s` : ''}</span>)}</div><b /></div>
      </div>
    </Panel>
  );
}

function FastAndSlow({ solves }: { solves: Broken }) {
  const h = halves(solves);
  if (!h) return <Panel title="Fast and slow solves" say={`Compared once ${ENOUGH} solves have their stages; here ${solves.length} ${solves.length === 1 ? 'has' : 'have'}.`}>{null}</Panel>;
  const bar = (name: string, v: Half) => (
    <div>
      <div className="half-head"><span>{name}</span><b>{secs(v.time)}</b></div>
      <SplitBar look={v.paused} turn={v.time - v.paused} most={h.slow.time} />
      <small>{secs(v.paused)} paused, {secs(v.time - v.paused)} turning</small>
    </div>
  );
  return <Panel title={h.title} say={h.why}><div className="halves">{bar('Faster half', h.fast)}{bar('Slower half', h.slow)}</div></Panel>;
}

function WhatIf({ avg, solves, base }: { avg: Average; solves: Broken; base: number | null }) {
  const [less, setLess] = useState({ f2l: 30, look: 0, cross: 0 });
  if (base === null) return null;
  const rows = levers(solves, avg);
  const saved = rows.reduce((t, r) => t + (r.seconds * less[r.key]) / 100, 0);
  return (
    <Panel title="What if" say="Drag to see what each habit is worth.">
      <div className="levers">
        {rows.map((r) => (
          <div key={r.key}>
            <div className="half-head"><span>{r.name}</span><small>{less[r.key] ? `${less[r.key]}% less, saves ${secs((r.seconds * less[r.key]) / 100)} s` : `${secs(r.seconds)} s now`}</small></div>
            <Range label={r.name} value={less[r.key]} min={0} max={100} step={10} onShow={(v) => setLess({ ...less, [r.key]: v })} onSave={() => {}} />
          </div>
        ))}
      </div>
      <div className="then"><span>Your average of {fmt(base, { round: true })} would be</span><b><Rolling text={fmt(base - saved, { round: true })} /></b></div>
    </Panel>
  );
}

function Moves({ avg, solves, shown }: { avg: Average; solves: Broken; shown: Analysed[] }) {
  const used = mean(shown.map((s) => s.inspection).filter((x) => x !== null));
  const rows: [string, string][] = [
    ['Moves in a solve', fmtNum(avg.total.moves)],
    ['Cross moves', fmtNum(avg.stages[0].moves)],
    ['Fewest the cross needs', fmtNum(mean(solves.map((s) => s.parts.cross_best)))],
    ['Whole-cube turns', fmtNum(mean(solves.map((s) => s.parts.rotations)))],
    ['Turns a second, pauses left out', fmtNum(avg.total.tps)],
    ['Turns a second, whole solve', fmtNum(avg.total.moves / mean(solves.map((s) => s.time))!)],
  ];
  if (used !== null) rows.push(['Inspection used', `${fmtNum(used)} s`]);
  return <Panel title="Moves"><dl className="facts">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl></Panel>;
}
