// One solve: video next to the 3D cube replaying the tracked moves, timeline with CFOP stage
// bands, the moves (reconstructed or as read), stages table, stats, penalty and delete.

import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { deleteSolve, go, openSolve, setPenalty } from '../actions';
import { api } from '../api';
import { Cube3D } from '../cube3d';
import { fmt, fmtNum, fmtResult } from '../format';
import { page } from '../keys';
import { Player, SPEEDS } from '../player';
import { hasDiff, INSPECTION, type List, type ShownMove, SolveModel } from '../solve-model';
import { neighbours, session, useStore } from '../store';
import type { Detail } from '../types';
import { Icon, PenaltyControl, Segmented } from './bits';
import { Reconstruction } from './reconstruction';

const PAUSE = 0.3; // seconds between moves that count as a pause (analytics/solve.py PAUSE)

const back = () => go('#/');

export function SolvePage({ id }: { id: string }) {
  const [detail, setDetail] = useState<Detail | null>(null);
  const [missing, setMissing] = useState(false);
  const summary = useStore((s) => s.solves.find((x) => x.id === id)); // changes with the solve
  useEffect(() => {
    let alive = true;
    api<Detail>('GET', `/api/solves/${id}`).then((d) => alive && setDetail(d), () => alive && setMissing(true));
    return () => {
      alive = false;
    };
  }, [id, summary]);
  if (detail) return <section className="solve-view"><Solve detail={detail} /></section>;
  return (
    <section className="solve-view">
      {missing ? (
        <div className="sp-missing">
          <p>This solve could not be loaded. It may have been deleted.</p>
          <button className="btn" onClick={back}><Icon name="arrow-left" size={14} />Back to the timer</button>
        </div>
      ) : <div className="sp-loading">Loading solve…</div>}
    </section>
  );
}

function Solve({ detail: d }: { detail: Detail }) {
  const cube = useStore((s) => s.cube)!;
  const [asked, setList] = useState<List>('moves');
  const diff = hasDiff(d);
  const list = diff ? asked : 'moves';
  const model = useMemo(() => new SolveModel(d, list, cube), [d, list, cube]);
  const [player] = useState(() => new Player());
  const { playing, rate, current, before } = useSyncExternalStore(player.subscribe, () => player.view);
  useLayoutEffect(() => player.setModel(model), [player, model]);
  useEffect(() => {
    page.player = player;
    const stop = player.start();
    return () => {
      stop();
      page.player = null;
    };
  }, [player]);
  player.onToggleList = () => diff && setList(list === 'moves' ? 'read' : 'moves');
  return (
    <div className="solve-page">
      <Head detail={d} model={model} />
      <Reconstruction detail={d} />
      <Info detail={d} />
      <div className={`sp-media ${d.video ? '' : 'no-video'}`}>
        {d.video && <Video src={d.video} player={player} />}
        <div className="card sp-cube">
          <CubeCanvas player={player} />
          <div className="cube-hint">Drag to turn · double-click to reset</div>
          {!d.video && <div className="no-video-note">No video was recorded for this solve.</div>}
        </div>
      </div>
      <Transport player={player} model={model} playing={playing} rate={rate} />
      <Timeline player={player} model={model} stage={before ? -1 : model.stageOf(current)} before={before} />
      <Moves player={player} model={model} current={current} toggle={diff ? setList : null} />
      <div className="sp-grid">
        <Stages player={player} model={model} stage={before ? -1 : model.stageOf(current)} before={before} />
        <Statistics detail={d} />
      </div>
    </div>
  );
}

// ---- the head --------------------------------------------------------------------------------------

function whenText(when: string): string {
  const t = new Date(when);
  return Number.isNaN(t.getTime()) ? ''
    : t.toLocaleString(undefined, { weekday: 'short', day: 'numeric', month: 'short', hour: '2-digit', minute: '2-digit' });
}

function Verdict({ detail: d }: { detail: Detail }) {
  const { solved, out_of_place: out } = d.outcome || {};
  if (solved === true) return <span className="verdict ok"><Icon name="check" size={14} />Tracked moves reach solved</span>;
  if (solved === false) return <span className="verdict bad"><Icon name="warn" size={14} />{`Not solved by the tracked moves${out ? ` · ${out} stickers out of place` : ''}`}</span>;
  return <span className="verdict">No start state: moves not checked</span>;
}

function Head({ detail: d, model }: { detail: Detail; model: SolveModel }) {
  const nb = useStore((s) => neighbours(s, d.id));
  const name = useStore((s) => session(s)?.name);
  const timed = typeof d.time === 'number';
  const res = timed ? fmtResult(d.time, d.penalty) : { main: fmt(model.duration), note: '' };
  return (
    <header className="sp-head">
      <button className="btn ghost back" onClick={back} title="Back to the timer (Esc)"><Icon name="arrow-left" size={14} />Timer</button>
      <div className="sp-title">
        <div className="sp-time-row">
          <span className={`sp-time ${d.penalty === 'DNF' ? 'dnf' : ''}`}>{res.main}</span>
          {res.note && <span className="sp-time-note">{d.penalty === '+2' ? `${fmt(d.time)} + 2` : res.note}</span>}
          {!timed && <span className="sp-time-note">tracked, not timed</span>}
          <Verdict detail={d} />
        </div>
        <div className="sp-meta">{[nb.number && `Solve ${nb.number}`, whenText(d.when), name].filter(Boolean).join(' · ')}</div>
      </div>
      <div className="sp-actions">
        {timed && <PenaltyControl value={d.penalty || ''} onPick={(p) => setPenalty(d.id, p)} />}
        <div className="sp-nav">
          <button className="btn icon-only ghost" title="Newer solve (↑)" aria-label="Newer solve" disabled={!nb.newer}
            onClick={() => nb.newer && openSolve(nb.newer)}><Icon name="chevron-up" /></button>
          <button className="btn icon-only ghost" title="Older solve (↓)" aria-label="Older solve" disabled={!nb.older}
            onClick={() => nb.older && openSolve(nb.older)}><Icon name="chevron-down" /></button>
        </div>
        <button className="btn icon-only ghost danger-hover" title="Delete this solve (Ctrl+Z)" aria-label="Delete this solve"
          onClick={() => deleteSolve(d.id)}><Icon name="trash" /></button>
      </div>
    </header>
  );
}

const CHECKED: Record<string, string> = { ok: 'Checked', mismatch: 'Does not match', unchecked: 'Not checked' };

function Info({ detail: d }: { detail: Detail }) {
  const check = d.start_check || d.record?.start_check;
  const inspection = d.record?.inspection;
  return (
    <div className="sp-info">
      <div className="info-item scramble-item">
        <span className="info-key">Scramble</span>
        <span className="info-val mono">{d.scramble || d.record?.scramble || '–'}</span>
      </div>
      {check && (
        <div className="info-item">
          <span className="info-key">Start</span>
          <span className={`info-val check-${check.status}`}>
            {`${CHECKED[check.status || ''] || check.status}${check.note ? `: ${check.note}` : ''} (${check.mode === 'scan' ? 'scan' : 'scramble'})`}
          </span>
        </div>
      )}
      {typeof inspection === 'number' && (
        <div className="info-item"><span className="info-key">Inspection</span><span className="info-val">{inspection.toFixed(1)} s</span></div>
      )}
    </div>
  );
}

// ---- video and cube --------------------------------------------------------------------------------

const Video = memo(({ src, player }: { src: string; player: Player }) => {
  const video = useRef<HTMLVideoElement>(null);
  const [failed, setFailed] = useState(false);
  useLayoutEffect(() => {
    player.setVideo(video.current);
    if (video.current && video.current.readyState >= 1) player.videoReady();
    return () => player.setVideo(null);
  }, [player, src]);
  return (
    <div className={`card sp-video ${failed ? 'failed' : ''}`}>
      <video ref={video} className="sp-video-el" src={src} preload="auto" playsInline muted onClick={player.toggle}
        onLoadedMetadata={() => player.videoReady()} onSeeked={() => player.videoSeeked()} onPause={() => player.videoPaused()}
        onError={() => {
          player.videoFailed();
          setFailed(true);
        }} />
      <div className="video-failed">The video could not be loaded</div>
    </div>
  );
});

const CubeCanvas = memo(({ player }: { player: Player }) => {
  const canvas = useRef<HTMLCanvasElement>(null);
  const model = useStore((s) => s.cube)!;
  useLayoutEffect(() => {
    const cube = new Cube3D(canvas.current!, model);
    player.cube = cube;
    player.draw();
    return () => {
      player.cube = null;
      cube.destroy();
    };
  }, [player, model]);
  return <canvas ref={canvas} className="cube-canvas" aria-label="3D cube replaying the solve" />;
});

// ---- transport ------------------------------------------------------------------------------------

function Transport({ player, model, playing, rate }: { player: Player; model: SolveModel; playing: boolean; rate: number }) {
  const button = (icon: string, label: string, onClick: () => void) => (
    <button className="btn icon-only ghost" aria-label={label} title={label} onClick={onClick}><Icon name={icon} /></button>
  );
  const play = playing ? 'Pause (Space)' : 'Play (Space)';
  return (
    <div className="sp-transport">
      {button('skip-start', model.inspection === null ? 'To the start (Home)' : 'To the start of the inspection (Home)', player.toStart)}
      {button('step-back', 'Previous move (←)', () => player.step(-1))}
      <button className="btn icon-only play" aria-label={play} title={play} onClick={player.toggle}><Icon name={playing ? 'pause' : 'play'} /></button>
      {button('step-forward', 'Next move (→)', () => player.step(1))}
      <Clock player={player} model={model} />
      <span className="grow" />
      <span className="sp-label">Speed</span>
      <Segmented label="Speed" className="small" options={SPEEDS.map((s) => [s, `${s}×`] as const)} value={rate}
        onPick={(s) => player.setRate(s)} title={(s, i) => `${s}× (${i + 1})`} />
    </div>
  );
}

function Clock({ player, model }: { player: Player; model: SolveModel }) {
  const time = useRef<HTMLElement>(null);
  const of = useRef<HTMLSpanElement>(null);
  const move = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => player.onDraw((t, current) => {
    const n = model.moves.length;
    const inspecting = model.inspection !== null && t < 0;
    // Tracked moves can end a little after the timer stopped; the clock stays within the solve.
    time.current!.textContent = inspecting ? fmtNum(Math.max(0, model.inspection! + t), 1)
      : fmt(Math.max(0, model.duration ? Math.min(t, model.duration) : t));
    of.current!.textContent = ` / ${inspecting ? `${fmtNum(model.inspection, 1)} s` : fmt(model.duration || model.tMax)}`;
    move.current!.textContent = inspecting ? ' · inspection' : current >= 0 ? ` · move ${current + 1} of ${n}` : ` · ${n} moves`;
  }), [player, model]);
  return (
    <span className="sp-clock">
      <b ref={time} /><span ref={of} /><span ref={move} className="sp-clock-move" />
    </span>
  );
}

// ---- timeline -------------------------------------------------------------------------------------

function Timeline({ player, model, stage, before }: { player: Player; model: SolveModel; stage: number; before: boolean }) {
  const line = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  const [hover, setHover] = useState<{ x: number; text: string } | null>(null);
  useLayoutEffect(() => player.onDraw((t) => {
    head.current!.style.left = `${model.x(t)}%`;
  }), [player, model]);
  const at = (e: React.PointerEvent) => {
    const r = line.current!.getBoundingClientRect();
    const f = Math.max(0, Math.min(1, (e.clientX - r.left) / r.width));
    return { t: model.timeAt(100 * f), x: e.clientX - r.left, width: r.width };
  };
  const onDown = (e: React.PointerEvent) => {
    if (e.button !== 0) return;
    line.current!.setPointerCapture(e.pointerId);
    setHover(null);
    player.drag(at(e).t);
  };
  const onMove = (e: React.PointerEvent) => {
    const { t, x, width } = at(e);
    if (line.current!.hasPointerCapture(e.pointerId)) return player.drag(t);
    const near = model.moves.find((m) => Math.abs((model.x(m.start) / 100) * width - x) < 5 || (t >= m.start && t <= m.end));
    const text = !near && model.inspection !== null && t < 0
      ? `Inspection ${fmtNum(Math.max(0, model.inspection + t), 1)} s` : `${fmtNum(t, 2)} s${near ? ` · ${near.move}` : ''}`;
    setHover({ x, text });
  };
  return (
    <div ref={line} className="tl" tabIndex={-1} onPointerDown={onDown} onPointerMove={onMove} onPointerUp={() => player.drop()}
      onPointerCancel={() => player.drop()} onPointerLeave={() => setHover(null)}>
      <Bands model={model} stage={stage} before={before} />
      <Track model={model} />
      <div ref={head} className="tl-head" />
      {hover && <div className="tl-hover" style={{ left: hover.x }}>{hover.text}</div>}
    </div>
  );
}

const span = (model: SolveModel, a: number, b: number) => ({ left: `${model.x(a)}%`, width: `${Math.max(0, model.x(b) - model.x(a))}%` });

const Bands = memo(({ model, stage, before }: { model: SolveModel; stage: number; before: boolean }) => (
  <div className="tl-stages">
    {model.inspection !== null && (
      <div className={`tl-stage tl-inspection ${before ? 'now' : ''}`} style={span(model, model.tMin, 0)}
        title={`Inspection: ${fmtNum(model.inspection, 1)} s`}><span>Inspection</span></div>
    )}
    {model.stages?.map((s, i) => (
      <div key={i} className={`tl-stage s${i % 2} ${i === stage ? 'now' : ''}`} style={span(model, s.start, s.end)}
        title={`${s.name}: ${fmtNum(s.end - s.start, 2)} s (recognition ${fmtNum(s.recognition, 2)} s), ${s.moves} moves`}>
        <span>{s.name}</span>
      </div>
    )) || <div className="tl-nostages" style={{ left: `${model.x(0)}%` }}>{model.detail.outcome?.solved === false ? 'No CFOP stages: the moves do not reach solved' : 'No CFOP stages'}</div>}
  </div>
));

const Track = memo(({ model }: { model: SolveModel }) => {
  const kinds = model.changeKinds();
  const pauses: [number, number][] = [];
  let last: number | null = null;
  for (const m of model.moves) {
    if (m.end <= 0) continue; // in the inspection
    if (last !== null && m.start - last > PAUSE) pauses.push([last, m.start]);
    last = last === null ? m.end : Math.max(last, m.end);
  }
  const total = model.tMax;
  const every = total > 60 ? 10 : total > 24 ? 5 : total > 10 ? 2 : 1;
  const ticks = [];
  for (let s = 0; s <= model.tMax; s += every) ticks.push(s || 0); // not "-0"
  return (
    <>
      <div className="tl-track">
        {model.inspection !== null && <div className="tl-looking" style={span(model, model.tMin, 0)} />}
        {pauses.map(([a, b]) => <div key={`p${a}`} className="tl-pause" style={span(model, a, b)} title={`Pause ${fmtNum(b - a, 2)} s`} />)}
        {model.moves.map((m, i) => <div key={i} className={`tl-move ${kinds[i] || ''}`} style={span(model, m.start, m.end)} />)}
        {model.duration > 0 && (
          <>
            <div className="tl-mark" style={{ left: `${model.x(0)}%` }} title="Timer start" />
            <div className="tl-mark" style={{ left: `${model.x(model.duration)}%` }} title="Timer stop" />
          </>
        )}
      </div>
      <div className="tl-axis">{ticks.map((s) => <span key={s} style={{ left: `${model.x(s)}%` }}>{s}s</span>)}</div>
    </>
  );
});

// ---- moves ----------------------------------------------------------------------------------------

const LISTS: [List, string][] = [['moves', 'Reconstructed'], ['read', 'As read']];

const Moves = memo(({ player, model, current, toggle }: {
  player: Player; model: SolveModel; current: number; toggle: ((list: List) => void) | null;
}) => {
  const shown = useMemo(() => model.shown(), [model]);
  const counts = { changed: 0, added: 0, removed: 0 };
  for (const c of model.detail.changes || []) if (c.kind !== 'kept') counts[c.kind]++;
  const move = (m: ShownMove, k: number) => {
    const { index } = m;
    const time = index === undefined ? '' : index === current ? 'now' : index < current ? 'past' : '';
    return (
      <span key={k} className={`mv ${m.kind} ${time}`} title={m.title} data-i={index}
        onClick={index === undefined ? undefined : () => player.seekIndex(index + 1)}>{m.text}</span>
    );
  };
  const label = model.list === 'read' ? 'Moves as read' : model.detail.healed ? 'Moves, reconstructed' : 'Moves';
  return (
    <section className="card sp-moves">
      <div className="card-head">
        <h2>{label}<span className="card-count">{model.moves.length}</span></h2>
        {model.aligned && (
          <div className="mv-legend">
            {(['changed', 'added', 'removed'] as const).map((k) => counts[k] > 0 && (
              <span key={k}><span className={`mv ${k}`}>R</span>{counts[k]} {k}</span>
            ))}
          </div>
        )}
        <span className="grow" />
        {toggle && <Segmented label="Which moves" className="small" options={LISTS} value={model.list} onPick={toggle} title={() => 'Switch moves (H)'} />}
      </div>
      {model.stages && model.list === 'moves' ? (
        <div className="mv-rows">
          {shown.some((m) => m.stage === INSPECTION) && (
            <div className="mv-row">
              <span className="mv-stage">Inspection</span>
              <span className="mv-list">{shown.map((m, i) => m.stage === INSPECTION && move(m, i))}</span>
            </div>
          )}
          {model.stages.map((s, k) => (
            <div key={k} className="mv-row">
              <span className="mv-stage">{s.name}</span>
              <span className="mv-list">{shown.map((m, i) => m.stage !== INSPECTION && Math.max(0, m.stage) === k && move(m, i))}</span>
            </div>
          ))}
        </div>
      ) : <div className="mv-flow">{shown.map(move)}</div>}
    </section>
  );
});

// ---- stages and stats -----------------------------------------------------------------------------

const Stages = memo(({ player, model, stage, before }: { player: Player; model: SolveModel; stage: number; before: boolean }) => {
  const { stages } = model;
  if (!stages) {
    return (
      <section className="card sp-stages">
        <div className="card-head"><h2>CFOP stages</h2></div>
        <p className="empty">{model.detail.outcome?.solved === false ? 'Stages are found only when the moves reach solved.' : 'No stages for this solve.'}</p>
      </section>
    );
  }
  const total = { all: 0, recognition: 0, moves: 0 };
  for (const s of stages) {
    total.all += s.end - s.start;
    total.recognition += s.recognition || 0;
    total.moves += s.moves || 0;
  }
  return (
    <section className="card sp-stages">
      <div className="card-head"><h2>CFOP stages</h2></div>
      <table className="table">
        <thead><tr>{['Stage', 'Time', 'Recog.', 'Exec.', 'Moves', 'TPS'].map((x) => <th key={x}>{x}</th>)}</tr></thead>
        <tbody>
          {model.inspection !== null && (
            <tr className={`inspection ${before ? 'now' : ''}`} tabIndex={0} title="Go to the start of the inspection" onClick={player.toStart}
              onKeyDown={(e) => e.key === 'Enter' && player.toStart()}>
              <th>Inspection</th><td>{fmtNum(model.inspection, 2)}</td><td colSpan={4} />
            </tr>
          )}
          {stages.map((s, i) => {
            const open = () => (i > 0 && s.range && model.list === 'moves' ? player.seekIndex(s.range[0]) : player.seek(s.start));
            return (
              <tr key={i} className={i === stage ? 'now' : ''} tabIndex={0} title={`Go to the start of ${s.name}`} onClick={open}
                onKeyDown={(e) => e.key === 'Enter' && open()}>
                <th>{s.name}</th>
                <td>{fmtNum(s.end - s.start, 2)}</td>
                <td className="muted">{fmtNum(s.recognition, 2)}</td>
                <td className="muted">{fmtNum(s.end - s.start - (s.recognition || 0), 2)}</td>
                <td>{s.moves ?? '–'}</td>
                <td>{fmtNum(s.tps, 1)}</td>
              </tr>
            );
          })}
        </tbody>
        <tfoot>
          <tr>
            <th>Total</th>
            <td>{fmtNum(total.all, 2)}</td>
            <td className="muted">{fmtNum(total.recognition, 2)}</td>
            <td className="muted">{fmtNum(total.all - total.recognition, 2)}</td>
            <td>{total.moves}</td>
            <td />
          </tr>
        </tfoot>
      </table>
    </section>
  );
});

function Statistics({ detail: d }: { detail: Detail }) {
  const st = d.stats || {};
  const rows: [string, string][] = [
    ['Moves', `${st.stm ?? '–'} STM · ${st.etm ?? '–'} ETM · ${st.htm ?? '–'} HTM · ${st.qtm ?? '–'} QTM`],
    ['TPS', `${fmtNum(st.tps, 2)} over the moves · ${fmtNum(st.solve_tps, 2)} over the solve`],
    ['Execution TPS', `${fmtNum(st.execution_tps, 2)} without pauses`],
    ['Move time', `${fmtNum(st.move_time, 2)} s`],
    ['Pauses', st.pauses ? `${st.pauses.length} · ${fmtNum(st.pause_time, 2)} s in all · longest ${fmtNum(st.longest_pause, 2)} s` : '–'],
  ];
  return (
    <section className="card sp-stats">
      <div className="card-head"><h2>Stats</h2></div>
      <dl className="kv">{rows.flatMap(([k, v]) => [<dt key={k}>{k}</dt>, <dd key={`${k}:`}>{v}</dd>])}</dl>
      <p className="stats-note">
        Counted on the {d.healed ? 'reconstructed moves' : 'moves as read'}. TPS over the solve divides by the official time.
      </p>
    </section>
  );
}
