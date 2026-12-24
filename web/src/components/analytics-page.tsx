// Analytics: a session's times and averages, and what its solves are made of: stages, pauses,
// recognition, last-layer cases. The numbers are worked out in ../analytics.ts.

import { type PointerEvent, type ReactNode, useEffect, useLayoutEffect, useMemo, useRef, useState } from 'react';
import { go, healSolves, openSolve } from '../actions';
import {
  average, type Average, broken, cases, ENOUGH, type Half, halves, levers, line, looks, mean, ranges, result, spread, ticks, unhealed,
} from '../analytics';
import { api } from '../api';
import { PALETTE } from '../cube3d';
import { fmt, fmtNum, fmtResult } from '../format';
import { sessionId, useStore } from '../store';
import type { Analysed, Analytics, CaseKind } from '../types';
import { Icon, Segmented } from './bits';

const back = () => go('#/');
const secs = (x: number | null) => fmtNum(x, 2);
const FEW = 6; // cases shown before "Show all"
const WAITING = ['queued', 'reading', 'healing'];

export function AnalyticsPage() {
  const sid = useStore(sessionId);
  const solves = useStore((s) => s.solves); // changes with any solve of the session
  const [data, setData] = useState<Analytics | null>(null);
  const [failed, setFailed] = useState(false);
  useEffect(() => {
    if (!sid) return;
    let alive = true;
    api<Analytics>('GET', `/api/analytics?session=${encodeURIComponent(sid)}`).then((got) => {
      if (!alive) return;
      setData(got);
      setFailed(false);
    }, () => alive && setFailed(true));
    return () => {
      alive = false;
    };
  }, [sid, solves]);
  const now = data?.session === sid ? data : null; // not the last session's under this one's name
  return (
    <section className="solve-view">
      <div className="an-page">
        {now ? <Page key={sid} data={now} /> : (
          <>
            <Head />
            <p className="an-say">{failed ? 'The analytics could not be loaded. They are asked for again after the next solve.' : 'Loading…'}</p>
          </>
        )}
      </div>
    </section>
  );
}

function Head({ children }: { children?: ReactNode }) {
  return (
    <header className="an-head">
      <button className="btn ghost back" onClick={back} title="Back to the timer (Esc)"><Icon name="arrow-left" size={14} />Timer</button>
      <h1>Analytics</h1>
      {children}
    </header>
  );
}

function Page({ data }: { data: Analytics }) {
  const [range, setRange] = useState(0);
  const { solves } = data;
  const options = ranges(solves.length);
  const picked = options.some(([n]) => n === range) ? range : 0;
  const shown = useMemo(() => (picked ? solves.slice(-picked) : solves), [solves, picked]);
  const parts = useMemo(() => broken(shown), [shown]);
  const avg = useMemo(() => average(parts), [parts]);
  if (!solves.length) {
    return (
      <>
        <Head />
        <p className="an-say">No timed solves in this session yet. Your averages show up here with the first one.</p>
      </>
    );
  }
  return (
    <>
      <Head>{options.length > 1 && <Segmented label="Solves to include" options={options} value={picked} onPick={setRange} />}</Head>
      <Times solves={shown} count={solves.length} />
      <AverageSolve avg={avg} solves={shown} />
      {avg && (
        <>
          <div className="an-two">
            <FastAndSlow solves={parts} />
            <Recognition solves={parts} />
          </div>
          <div className="an-two">
            <Cases kind="oll" solves={parts} data={data} />
            <Cases kind="pll" solves={parts} data={data} />
          </div>
          <div className="an-two">
            <WhatIf avg={avg} solves={parts} base={spread(shown).mean} />
            <Moves avg={avg} solves={parts} shown={shown} />
          </div>
        </>
      )}
    </>
  );
}

function Card({ label, children }: { label: string; children: ReactNode }) {
  return <section className="card an-card" aria-label={label}>{children}</section>;
}

/** The width an element has, for charts drawn at their real size. */
function useWidth(): [React.RefObject<HTMLDivElement | null>, number] {
  const ref = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(0);
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const measure = () => setWidth(el.clientWidth);
    measure();
    if (typeof ResizeObserver === 'undefined') return;
    const watch = new ResizeObserver(measure);
    watch.observe(el);
    return () => watch.disconnect();
  }, []);
  return [ref, width];
}

// ---- times and averages ---------------------------------------------------------------------------

function Times({ solves, count }: { solves: Analysed[]; count: number }) {
  const st = useStore((s) => s.stats) || {};
  const newest = useStore((s) => s.solves.find((x) => x.time !== null));
  const { mean: m, sd, goal, under } = spread(solves);
  const tile = (name: string, value: string, note: string) => (
    <div key={name} className="an-tile">
      <div className="an-label">{name}</div>
      <div className={`an-big ${value === '–' ? 'none' : ''}`}>{value}</div>
      <div className="an-note">{note}</div>
    </div>
  );
  const ao = (n: 5 | 12 | 50 | 100) => (
    count < n ? tile(`ao${n}`, '–', `${n - count} more solve${n - count === 1 ? '' : 's'}`)
      : tile(`ao${n}`, fmt(st[`ao${n}`], { round: true }), `best ${fmt(st[`best_ao${n}`], { round: true })}`)
  );
  return (
    <Card label="Times">
      <div className="an-tiles">
        {tile('Single', newest ? fmtResult(newest.time, newest.penalty).main : '–', `best ${fmt(st.best)}`)}
        {([5, 12, 50, 100] as const).map(ao)}
        {tile('Mean', fmt(m, { round: true }), sd === null ? '' : `± ${secs(sd)}`)}
        {goal ? tile(`Under ${goal}`, String(under), `of ${solves.length} solves`) : null}
      </div>
      <TimesChart solves={solves} first={count - solves.length + 1} />
    </Card>
  );
}

const HIGH = 190, LEFT = 36, TOP = 10, BOTTOM = 164;
const day = (when: string) => new Date(when).toLocaleDateString(undefined, { day: 'numeric', month: 'short' });
const moment = (when: string) => new Date(when).toLocaleString(undefined, { day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });

function TimesChart({ solves, first }: { solves: Analysed[]; first: number }) {
  const [box, width] = useWidth();
  const [over, setOver] = useState<number | null>(null);
  const v = solves.map(result), known = v.filter((x) => x !== null);
  const at = over !== null && over < solves.length ? over : solves.length - 1;
  const s = solves[at];
  const low = Math.floor(Math.min(...known)) - 1, high = Math.ceil(Math.max(...known)) + (known.length > 1 ? 0 : 1);
  const step = (width - LEFT - 24) / Math.max(1, solves.length - 1);
  const x = (i: number) => LEFT + 12 + i * step;
  const y = (t: number) => BOTTOM - ((t - low) / (high - low)) * (BOTTOM - TOP);
  const index = (e: PointerEvent<SVGSVGElement>) =>
    Math.max(0, Math.min(solves.length - 1, Math.round((e.clientX - e.currentTarget.getBoundingClientRect().left - x(0)) / step) || 0));
  const days: { x: number; text: string }[] = [];
  solves.forEach((one, i) => {
    const text = day(one.when);
    const last = days[days.length - 1];
    if (text !== last?.text && (!last || x(i) - last.x > 64) && x(i) < width - 40) days.push({ x: x(i), text });
  });
  const res = fmtResult(s.time, s.penalty);
  return (
    <div ref={box}>
      <div className="an-row an-read">
        <span><b>{res.main}{s.penalty === '+2' ? '+' : ''}</b><span className="an-label">{`Solve ${first + at}, ${moment(s.when)}`}</span></span>
        <span className="an-keys">
          <span className="an-key"><i className="dot" />solve</span>
          <span className="an-key"><i className="line" />{`ao5 ${fmt(s.ao5, { round: true })}`}</span>
          <span className="an-key"><i className="line ao12" />{`ao12 ${fmt(s.ao12, { round: true })}`}</span>
        </span>
      </div>
      {width > 0 && known.length > 0 && (
        <svg className="an-times" width={width} height={HIGH} role="img" aria-label="The time of every solve, with the running averages of 5 and of 12"
          onPointerMove={(e) => setOver(index(e))} onPointerLeave={() => setOver(null)} onClick={(e) => openSolve(solves[index(e as unknown as PointerEvent<SVGSVGElement>)].id)}>
          {ticks(low, high).map((t) => (
            <g key={t}>
              <line className="grid" x1={LEFT} x2={width} y1={y(t)} y2={y(t)} />
              <text x={LEFT - 10} y={y(t) + 4} textAnchor="end">{t < 60 ? t : `${Math.floor(t / 60)}:${String(t % 60).padStart(2, '0')}`}</text>
            </g>
          ))}
          {days.map((d) => <text key={d.x} x={d.x} y={HIGH - 6}>{d.text}</text>)}
          <line className="at" x1={x(at)} x2={x(at)} y1={TOP - 4} y2={BOTTOM} />
          <path className="ao12" d={line(solves.map((one) => one.ao12), x, y)} />
          <path className="ao5" d={line(solves.map((one) => one.ao5), x, y)} />
          {v.map((t, i) => t !== null && (
            <circle key={solves[i].id} className={i === at ? 'now' : ''} cx={x(i)} cy={y(t)} r={i === at ? 5.5 : solves.length > 200 ? 2.5 : 4} />
          ))}
        </svg>
      )}
    </div>
  );
}

// ---- the average solve ----------------------------------------------------------------------------

function AverageSolve({ avg, solves }: { avg: Average | null; solves: Analysed[] }) {
  const [stage, setStage] = useState<number | null>(null);
  return (
    <Card label="Your average solve">
      <div className="an-row">
        <h2>Your average solve</h2>
        {avg && (
          <span className="an-keys">
            <span className="an-key"><i className="paused" />paused</span>
            <span className="an-key"><i className="turning" />turning</span>
          </span>
        )}
      </div>
      {avg ? (
        <>
          <p className="an-say">
            {`You stop ${Math.round(avg.pauses)} times, ${secs(avg.pause)} s each time: ${Math.round((100 * avg.total.paused) / (avg.total.time || 1))}% of the solve. The longest stop is ${secs(avg.longest)} s on average.`}
          </p>
          <div className="an-strip" aria-hidden="true">
            {avg.stages.map((s, k) => (
              <div key={s.name} className={stage !== null && stage !== k ? 'dim' : ''} style={{ flexGrow: Math.max(s.time, 0.01) }}
                onPointerEnter={() => setStage(k)} onPointerLeave={() => setStage(null)}>
                <span>{s.name}</span>
                <div className="an-bar">
                  <i className="paused" style={{ flexGrow: s.paused }} title={`Paused ${secs(s.paused)} s`} />
                  <i className="turning" style={{ flexGrow: Math.max(0, s.time - s.paused) }} title={`Turning ${secs(s.time - s.paused)} s`} />
                </div>
                <b>{secs(s.time)}</b>
              </div>
            ))}
          </div>
          <div className="an-scroll">
            <table className="an-table">
              <thead>
                <tr><th>Seconds</th><th>Time</th><th>Before first turn</th><th>Paused in all</th><th>Moves</th><th>Turns a second</th><th>Fastest</th><th>Slowest</th></tr>
              </thead>
              <tbody>
                {avg.stages.map((s, k) => (
                  <tr key={s.name} className={stage === k ? 'on' : ''} onPointerEnter={() => setStage(k)} onPointerLeave={() => setStage(null)}>
                    <th>{s.name}</th>
                    <td>{secs(s.time)}</td><td>{secs(s.look)}</td><td>{secs(s.paused)}</td><td>{fmtNum(s.moves)}</td>
                    <td>{fmtNum(s.tps)}</td><td>{secs(s.fastest)}</td><td>{secs(s.slowest)}</td>
                  </tr>
                ))}
              </tbody>
              <tfoot>
                <tr>
                  <th>Whole solve</th>
                  <td>{secs(avg.total.time)}</td><td>{secs(avg.total.look)}</td><td>{secs(avg.total.paused)}</td><td>{fmtNum(avg.total.moves)}</td>
                  <td>{fmtNum(avg.total.tps)}</td><td>{secs(avg.total.fastest)}</td><td />
                </tr>
              </tfoot>
            </table>
          </div>
        </>
      ) : (
        <p className="an-say">
          Stages, pauses and recognition need the moves of a whole solve. Reconstructing a solve finds the moves the camera missed.
        </p>
      )}
      <Coverage avg={avg} solves={solves} />
    </Card>
  );
}

/** How many of the solves the breakdown is from, and healing for the others. */
function Coverage({ avg, solves }: { avg: Average | null; solves: Analysed[] }) {
  const [asking, setAsking] = useState(false);
  const ids = unhealed(solves);
  const waiting = solves.filter((s) => s.status && WAITING.includes(s.status)).length;
  const heal = async () => {
    setAsking(true);
    await healSolves(ids);
    setAsking(false);
  };
  return (
    <div className="an-row an-foot">
      <p className="an-note">
        {`From the ${avg?.count ?? 0} of ${solves.length} solves whose moves reach solved.`}
        {avg && ` A pause is over 0.3 s with no turn. ${secs(avg.total.fastest)} is your fastest go at each stage, added up.`}
        {waiting > 0 && ` ${waiting} in the reconstruction queue.`}
      </p>
      {ids.length > 0 && (
        <button className="btn" disabled={asking} title="About 2 minutes a solve, on this Mac" onClick={() => void heal()}>
          {ids.length === 1 ? 'Reconstruct 1 solve' : `Reconstruct ${ids.length} solves`}
        </button>
      )}
    </div>
  );
}

// ---- fast and slow, recognition -------------------------------------------------------------------

type Broken = ReturnType<typeof broken>;

function FastAndSlow({ solves }: { solves: Broken }) {
  const h = halves(solves);
  if (!h) {
    return (
      <Card label="Fast and slow solves">
        <h2>Fast and slow solves</h2>
        <p className="an-say">{`Compared once ${ENOUGH} solves have their stages; here ${solves.length} ${solves.length === 1 ? 'has' : 'have'}.`}</p>
      </Card>
    );
  }
  const bar = (name: string, x: Half) => (
    <div>
      <div className="an-row"><span className="an-label">{name}</span><b>{secs(x.time)}</b></div>
      <div className="an-bar" aria-hidden="true">
        <i className="paused" style={{ width: `${(100 * x.paused) / h.slow.time}%` }} />
        <i className="turning" style={{ width: `${(100 * (x.time - x.paused)) / h.slow.time}%` }} />
      </div>
      <div className="an-note">{`${secs(x.paused)} paused, ${secs(x.time - x.paused)} turning`}</div>
    </div>
  );
  return (
    <Card label="Fast and slow solves">
      <h2>{h.title}</h2>
      <p className="an-say">{h.why}</p>
      <div className="an-halves">{bar('Faster half', h.fast)}{bar('Slower half', h.slow)}</div>
    </Card>
  );
}

const ROW = 40, NAME = 96, VALUE = 48;

function Recognition({ solves }: { solves: Broken }) {
  const [box, width] = useWidth();
  const rows = looks(solves);
  const all = rows.flatMap((r) => r.each.map((d) => d.seconds)).sort((a, b) => a - b);
  // Up to the 95th percentile: the odd long stop sits at the edge, or the others huddle at 0.
  const most = Math.max(1, Math.ceil((all[Math.floor(0.95 * (all.length - 1))] ?? 1) * 2) / 2);
  const right = width - VALUE - 12, beyond = (all[all.length - 1] ?? 0) > most;
  const x = (t: number) => NAME + (Math.min(t, most) / most) * (right - NAME);
  const high = rows.length * ROW + 28, marks = ticks(0, most);
  return (
    <Card label="Recognition">
      <h2>Recognition</h2>
      <p className="an-say">The stop before the first turn of each step. A dot is one solve, the line your average.</p>
      <div ref={box}>
        {width > 0 && (
          <svg className="an-looks" width={width} height={high} role="img"
            aria-label={rows.map((r) => `${r.name}: ${secs(r.mean)} seconds`).join(', ')}>
            {marks.map((t, i) => (
              <g key={t}>
                <line className="grid" x1={x(t)} x2={x(t)} y1={4} y2={rows.length * ROW} />
                <text x={x(t)} y={high - 8} textAnchor="middle">{i < marks.length - 1 ? t : `${t}${beyond ? '+' : ''} s`}</text>
              </g>
            ))}
            {rows.map((r, i) => {
              const y = ROW * (i + 0.5);
              return (
                <g key={r.name}>
                  <text className="name" x={0} y={y + 5}>{r.name}</text>
                  {r.each.map((d) => <circle key={d.id} cx={x(d.seconds)} cy={y} r={4.5}><title>{`${secs(d.seconds)} s`}</title></circle>)}
                  {r.mean !== null && <line className="mean" x1={x(r.mean)} x2={x(r.mean)} y1={y - 11} y2={y + 11} />}
                  <text className="value" x={width} y={y + 5} textAnchor="end">{secs(r.mean)}</text>
                </g>
              );
            })}
          </svg>
        )}
      </div>
    </Card>
  );
}

// ---- last-layer cases -----------------------------------------------------------------------------

/** A last layer from above: its top and the stickers beside it. */
function CasePicture({ sides }: { sides: Record<string, string> }) {
  const at = (i: number) => 6 + i * 11;
  const cell = (key: string, colour: string, x: number, y: number, w: number, h: number) => (
    <rect key={key} x={x} y={y} width={w} height={h} rx="1.5" fill={PALETTE[colour] ?? 'var(--line-strong)'} />
  );
  return (
    <svg width="36" height="36" viewBox="0 0 44 44" aria-hidden="true">
      {[...sides.U].map((c, i) => cell(`U${i}`, c, at(i % 3), at(Math.floor(i / 3)), 10, 10))}
      {[...sides.B].map((c, i) => cell(`B${i}`, c, at(i), 1, 10, 4))}
      {[...sides.F].map((c, i) => cell(`F${i}`, c, at(i), 39, 10, 4))}
      {[...sides.L].map((c, i) => cell(`L${i}`, c, 1, at(i), 4, 10))}
      {[...sides.R].map((c, i) => cell(`R${i}`, c, 39, at(i), 4, 10))}
    </svg>
  );
}

function Cases({ kind, solves, data }: { kind: CaseKind; solves: Broken; data: Analytics }) {
  const [all, setAll] = useState(false);
  const rows = cases(solves, kind), name = kind.toUpperCase();
  const most = Math.max(0.01, ...rows.map((r) => r.look));
  return (
    <Card label={`${name} cases`}>
      <h2>{`${name} cases`}</h2>
      <p className="an-say">{rows.length ? 'Slowest to recognise first.' : `No ${name} in these solves.`}</p>
      {rows.length > 0 && (
        <table className="an-table cases">
          <thead><tr><th>Case</th><th>Seen</th><th>Recognition</th><th>Turning</th></tr></thead>
          <tbody>
            {rows.slice(0, all ? undefined : FEW).map((r) => (
              <tr key={r.name}>
                <th>
                  <span className="an-case">
                    {data.cases[kind][r.name] && <CasePicture sides={data.cases[kind][r.name]} />}
                    {kind === 'oll' ? `OLL ${r.name}` : `${r.name} perm`}
                  </span>
                </th>
                <td>{r.seen}</td>
                <td><span className="an-look"><i><i className="paused" style={{ width: `${(100 * r.look) / most}%` }} /></i>{secs(r.look)}</span></td>
                <td>{secs(r.turning)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
      {rows.length > FEW && <button className="an-more" onClick={() => setAll(!all)}>{all ? `Show the slowest ${FEW}` : `Show all ${rows.length}`}</button>}
    </Card>
  );
}

// ---- what if, moves -------------------------------------------------------------------------------

function WhatIf({ avg, solves, base }: { avg: Average; solves: Broken; base: number | null }) {
  const [less, setLess] = useState({ f2l: 30, look: 0, cross: 0 });
  if (base === null) return null;
  const rows = levers(solves, avg);
  const saved = rows.reduce((t, r) => t + (r.seconds * less[r.key]) / 100, 0);
  return (
    <Card label="What if">
      <h2>What if</h2>
      <p className="an-say">{`Your average is ${secs(base)}. Drag to see what each habit is worth.`}</p>
      <div className="an-levers">
        {rows.map((r) => (
          <label key={r.key}>
            <span className="an-row">
              {r.name}
              <span className="an-label">{less[r.key] ? `${less[r.key]}% less, saves ${secs((r.seconds * less[r.key]) / 100)} s` : `${secs(r.seconds)} s now`}</span>
            </span>
            <input type="range" min={0} max={100} step={10} value={less[r.key]} onChange={(e) => setLess({ ...less, [r.key]: Number(e.target.value) })} />
          </label>
        ))}
      </div>
      <div className="an-row an-then"><span className="an-label">You would average</span><span className="an-big">{fmt(base - saved, { round: true })}</span></div>
    </Card>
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
  return (
    <Card label="Moves">
      <h2>Moves</h2>
      <dl className="an-facts">{rows.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
    </Card>
  );
}
