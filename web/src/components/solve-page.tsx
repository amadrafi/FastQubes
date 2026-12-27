// One solve: the cube replaying it, lit by its own top face, beside the reconstruction and the moves.

import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { deleteSolve, go, openSolve } from '../actions';
import { api } from '../api';
import { Cube3D } from '../cube3d';
import { fmt, fmtNum, fmtResult } from '../format';
import { page } from '../keys';
import { neighbours, session, useStore } from '../store';
import { shine } from '../light';
import { Player, SPEEDS } from '../player';
import type { Detail, Moment, StartCheck } from '../types';
import { hasDiff, INSPECTION, type List, type ShownMove, SolveModel } from '../solve-model';
import { Reconstruction } from './reconstruction';
import { Stages } from './stages';
import { PenaltyControl } from './timer-view';
import { css, IconButton, Segmented } from './ui';

const PAUSE = 0.3; // seconds between moves that count as a pause (analytics/solve.py PAUSE)

export function SolvePage({ id, first }: { id: string; first: Detail | null }) {
  const [detail, setDetail] = useState(first);
  const [missing, setMissing] = useState(false);
  const summary = useStore((s) => s.solves.find((x) => x.id === id)); // changes with the solve
  useEffect(() => {
    let alive = true;
    api<Detail>('GET', `/api/solves/${id}`).then((d) => alive && setDetail(d), () => alive && setMissing(true));
    return () => { alive = false; };
  }, [id, summary]);
  if (detail) return <Solve detail={detail} onDetail={setDetail} />;
  return (
    <section className="not-there">
      {missing && <><p>This solve could not be loaded. It may have been deleted.</p><button className="btn" onClick={() => go('#/')}>Back to the timer</button></>}
    </section>
  );
}

function Solve({ detail: d, onDetail }: { detail: Detail; onDetail: (d: Detail) => void }) {
  const cube = useStore((s) => s.cube)!;
  const [asked, setList] = useState<List>('moves');
  const diff = hasDiff(d);
  const list = diff ? asked : 'moves';
  const model = useMemo(() => new SolveModel(d, list, cube), [d, list, cube]);
  const [player] = useState(() => new Player());
  const { playing, rate, current, before } = useSyncExternalStore(player.subscribe, () => player.view);
  const moments = d.doubts?.moments || [];
  const [landed, setLanded] = useState(false); // a reconstruction finished while the page was open
  const healed = useRef(d.healed);
  useEffect(() => {
    if (d.healed && !healed.current) setLanded(true);
    healed.current = d.healed;
  }, [d.healed]);
  useLayoutEffect(() => player.setModel(model), [player, model]);
  useEffect(() => {
    page.player = player;
    const stop = player.start();
    return () => {
      stop();
      page.player = null;
    };
  }, [player]);
  const face = model.states[current + 1]?.slice(0, 9);
  useEffect(() => {
    if (face) shine(face, { ms: playing ? 160 : 420 });
  }, [face, playing]);
  player.onToggleList = () => diff && setList(list === 'moves' ? 'read' : 'moves');
  const stage = before ? -1 : model.stageOf(current);
  return (
    <section className="solve-view">
      <Head detail={d} model={model} />
      <div className={`sp-stage ${d.video ? 'filmed' : ''}`}>
        {d.video && <Film src={d.video} player={player} />}
        <CubeCanvas player={player} />
        <Transport player={player} model={model} playing={playing} rate={rate} />
      </div>
      <div className="sp-side">
        <Reconstruction detail={d} player={player} model={model} onDetail={onDetail} />
        <Stages id={d.id} player={player} model={model} stage={stage} />
        <Moves player={player} model={model} current={current} toggle={diff ? setList : null} landed={landed} moments={moments} />
        <Statistics detail={d} />
      </div>
      <Timeline player={player} model={model} stage={stage} before={before} moments={moments} />
    </section>
  );
}

function whenText(when: string): string {
  const t = new Date(when);
  return Number.isNaN(t.getTime()) ? '' : t.toLocaleString(undefined, { weekday: 'long', day: 'numeric', month: 'long', hour: '2-digit', minute: '2-digit' });
}

function Head({ detail: d, model }: { detail: Detail; model: SolveModel }) {
  const nb = useStore((s) => neighbours(s, d.id));
  const name = useStore((s) => session(s)?.name);
  const timed = typeof d.time === 'number';
  const res = timed ? fmtResult(d.time, d.penalty) : { main: fmt(model.duration), note: '' };
  return (
    <header className="sp-head">
      <IconButton icon="arrow-left" label="Back to the timer" keys="Esc" className="round glass" onClick={() => go('#/')} />
      <span className={`sp-time ${d.penalty === 'DNF' ? 'dnf' : ''}`}>{res.main}</span>
      <div className="sp-meta">
        <b>{[nb.number && `Solve ${nb.number}`, name].filter(Boolean).join(' in ')}{d.penalty === '+2' && `, ${fmt(d.time)} and a +2`}{d.penalty === 'DNF' && `, ${fmt(d.time)} did not finish`}</b>
        <span>{whenText(d.when)}{!timed && ', tracked, not timed'}</span>
      </div>
      <div className="sp-actions">
        {timed && <PenaltyControl id={d.id} value={d.penalty || ''} />}
        <IconButton icon="chevron-up" label="Newer solve" keys="↑" className="ghost" disabled={!nb.newer} onClick={() => nb.newer && openSolve(nb.newer)} />
        <IconButton icon="chevron-down" label="Older solve" keys="↓" className="ghost" disabled={!nb.older} onClick={() => nb.older && openSolve(nb.older)} />
        <IconButton icon="trash" label="Delete this solve" keys="Ctrl Z" className="ghost" onClick={() => deleteSolve(d.id)} />
      </div>
    </header>
  );
}

/** The solve's video, which starts with the inspection when that was filmed. */
const Film = memo(({ src, player }: { src: string; player: Player }) => {
  const video = useRef<HTMLVideoElement>(null);
  const [failed, setFailed] = useState(false);
  useLayoutEffect(() => {
    player.setVideo(video.current);
    if (video.current && video.current.readyState >= 1) player.videoReady();
    return () => player.setVideo(null);
  }, [player, src]);
  return (
    <div className="film">
      <video ref={video} src={src} preload="auto" playsInline muted aria-label="Video of the solve" onClick={player.toggle}
        onLoadedMetadata={() => player.videoReady()} onSeeked={() => player.videoSeeked()} onPause={() => player.videoPaused()}
        onError={() => {
          player.videoFailed();
          setFailed(true);
        }} />
      {failed && <div className="film-failed">The video could not be loaded</div>}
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
  return <canvas ref={canvas} className="cube-canvas" aria-label="3D cube replaying the solve. Drag to turn it, double-click to reset." />;
});

function Transport({ player, model, playing, rate }: { player: Player; model: SolveModel; playing: boolean; rate: number }) {
  const time = useRef<HTMLElement>(null);
  const of = useRef<HTMLSpanElement>(null);
  useLayoutEffect(() => player.onDraw((t) => {
    const looking = model.inspection !== null && t < 0;
    time.current!.textContent = looking ? fmtNum(Math.max(0, model.inspection! + t), 1) : fmt(Math.max(0, model.duration ? Math.min(t, model.duration) : t));
    of.current!.textContent = looking ? `of ${fmtNum(model.inspection, 1)} s inspection` : `of ${fmt(model.duration || model.tMax)}`;
  }), [player, model]);
  return (
    <div className="transport glass">
      <IconButton icon="skip-start" label={model.inspection === null ? 'To the start' : 'To the start of the inspection'} keys="Home" className="ghost" onClick={player.toStart} />
      <IconButton icon="step-back" label="Previous move" keys="←" className="ghost" onClick={() => player.step(-1)} />
      <IconButton key={String(playing)} icon={playing ? 'pause' : 'play'} label={playing ? 'Pause' : 'Play'} keys="Space" className="play" onClick={player.toggle} />
      <IconButton icon="step-forward" label="Next move" keys="→" className="ghost" onClick={() => player.step(1)} />
      <span className="transport-time"><b ref={time} /> <span ref={of} /></span>
      <Segmented label="Speed" value={rate} onPick={(s) => player.setRate(s)} options={SPEEDS.map((s, i) => [s, `${s}×`, `${s}× (${i + 1})`] as const)} />
    </div>
  );
}

// ---- the timeline ------------------------------------------------------------------------------------

const span = (m: SolveModel, a: number, b: number) => ({ left: `${m.x(a)}%`, width: `${Math.max(0, m.x(b) - m.x(a))}%` });

function Timeline({ player, model, stage, before, moments }: { player: Player; model: SolveModel; stage: number; before: boolean; moments: Moment[] }) {
  const line = useRef<HTMLDivElement>(null);
  const head = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => player.onDraw((t) => {
    head.current!.style.transform = `translateX(${model.x(t)}%)`;
  }), [player, model]);
  const [tip, setTip] = useState<{ x: number; text: string } | null>(null);
  const place = (e: React.PointerEvent) => {
    const r = line.current!.getBoundingClientRect();
    return { x: Math.max(0, Math.min(r.width, e.clientX - r.left)), width: r.width };
  };
  const at = (e: React.PointerEvent) => {
    const { x, width } = place(e);
    return model.timeAt((100 * x) / width);
  };
  const onMove = (e: React.PointerEvent) => {
    if (line.current!.hasPointerCapture(e.pointerId)) return player.drag(at(e));
    const { x, width } = place(e), t = at(e);
    const near = model.moves.find((m) => Math.abs((model.x(m.start) / 100) * width - x) < 5 || (t >= m.start && t <= m.end));
    const inspecting = !near && model.inspection !== null && t < 0;
    setTip({ x, text: inspecting ? `Inspection ${fmtNum(Math.max(0, model.inspection! + t), 1)} s` : `${fmtNum(t, 2)} s${near ? `, ${near.move}` : ''}` });
  };
  return (
    <div className="timeline glass panel">
      <div ref={line} className="tl" onPointerDown={(e) => {
        if (e.button !== 0) return;
        line.current!.setPointerCapture(e.pointerId);
        setTip(null);
        player.drag(at(e));
      }} onPointerMove={onMove} onPointerUp={() => player.drop()} onPointerCancel={() => player.drop()} onPointerLeave={() => setTip(null)}>
        <Marks model={model} stage={stage} before={before} />
        {model.list === 'moves' && moments.map((m) => <i key={m.start} className={`tl-doubt ${m.mark || ''}`} style={span(model, m.start, m.end)} />)}
        <div ref={head} className="tl-head"><i /></div>
      </div>
      {tip && <div className="tl-tip" style={{ left: tip.x + 16 }}>{tip.text}</div>}
    </div>
  );
}

const Marks = memo(({ model, stage, before }: { model: SolveModel; stage: number; before: boolean }) => {
  const kinds = model.changeKinds();
  const pauses: [number, number][] = [];
  let last: number | null = null;
  for (const m of model.moves) {
    if (m.end <= 0) continue; // in the inspection
    if (last !== null && m.start - last > PAUSE) pauses.push([last, m.start]);
    last = last === null ? m.end : Math.max(last, m.end);
  }
  const every = model.tMax > 60 ? 10 : model.tMax > 24 ? 5 : model.tMax > 10 ? 2 : 1;
  const ticks = Array.from({ length: Math.floor(model.tMax / every) + 1 }, (_, i) => i * every);
  return (
    <>
      <div className="tl-stages">
        {model.inspection !== null && (
          <div className={`tl-stage looking ${before ? 'now' : ''}`} style={span(model, model.tMin, 0)} title={`Inspection: ${fmtNum(model.inspection, 1)} s`}>
            <span>Inspection</span><small>{fmtNum(model.inspection, 1)}</small>
          </div>
        )}
        {model.stages?.map((s, i) => (
          <div key={i} className={`tl-stage ${i === stage ? 'now' : ''}`} style={span(model, s.start, s.end)}
            title={`${s.name}: ${fmtNum(s.end - s.start, 2)} s, ${s.moves} moves, ${fmtNum(s.recognition, 2)} s to recognise`}>
            <span>{s.name}</span><small>{fmtNum(s.end - s.start, 1)}</small>
          </div>
        )) || <div className="tl-none" style={{ marginLeft: `${model.x(0)}%` }}>{model.detail.outcome?.solved == null ? 'No start state, so no stages.' : 'Stages show once the moves reach solved.'}</div>}
      </div>
      <div className="tl-track">
        {pauses.map(([a, b]) => <b key={a} className="still" style={span(model, a, b)} title={`Pause ${fmtNum(b - a, 2)} s`} />)}
        {model.moves.map((m, i) => <i key={i} className={kinds[i] || ''} style={span(model, m.start, m.end)} />)}
        {model.duration > 0 && [0, model.duration].map((t) => <u key={t} style={{ left: `${model.x(t)}%` }} />)}
      </div>
      <div className="tl-axis">{ticks.map((t) => <span key={t} style={{ left: `${model.x(t)}%` }}>{t} s</span>)}</div>
    </>
  );
});

// ---- the moves ---------------------------------------------------------------------------------------

const Moves = memo(({ player, model, current, toggle, landed, moments }: {
  player: Player; model: SolveModel; current: number; toggle: ((list: List) => void) | null; landed: boolean; moments: Moment[];
}) => {
  const shown = useMemo(() => model.shown(), [model]);
  const counts = { changed: 0, added: 0, removed: 0 };
  for (const c of model.detail.changes || []) if (c.kind !== 'kept') counts[c.kind]++;
  let fixes = 0;
  const move = (m: ShownMove, k: number) => {
    const { index } = m;
    const moment = index === undefined || model.list === 'read' ? undefined : moments.find((x) => index >= x.first && index <= x.last);
    const doubt = !moment ? '' : moment.mark === 'wrong' ? 'wrong' : moment.mark ? '' : 'doubt';
    const time = index === undefined ? '' : index === current ? 'now' : index < current ? 'past' : '';
    return (
      <button key={k} className={`mv ${m.kind} ${time} ${doubt}`} title={m.title} disabled={index === undefined} tabIndex={-1}
        style={m.kind ? css({ '--k': fixes++ }) : undefined} onClick={() => player.seekIndex(index! + 1)}>{m.text}</button>
    );
  };
  const staged = model.stages && model.list === 'moves';
  return (
    <section className={`glass panel sp-moves ${landed ? 'landed' : ''}`}>
      <div className="panel-head">
        <h2>{model.list === 'read' || !model.detail.healed ? 'Moves as read' : 'Moves'} <small>{model.moves.length}</small></h2>
        {toggle && <Segmented label="Which moves" value={model.list} onPick={toggle} options={[['moves', 'Reconstructed', 'Switch (H)'], ['read', 'As read', 'Switch (H)']]} />}
      </div>
      {staged ? [INSPECTION, ...model.stages!.keys()].map((k) => (k !== INSPECTION || shown.some((m) => m.stage === k)) && (
        <div key={k} className="mv-row">
          <span className="mv-stage">{k === INSPECTION ? 'Before' : model.stages![k].name}</span>
          <span className="mv-list">{shown.map((m, i) => (m.stage === INSPECTION ? INSPECTION : Math.max(0, m.stage)) === k && move(m, i))}</span>
        </div>
      )) : <div className="mv-list">{shown.map(move)}</div>}
      {model.detail.outcome?.solved === false && model.list === 'moves' && (
        <p className="mv-note">They do not end solved{model.detail.outcome.out_of_place ? `: ${model.detail.outcome.out_of_place} stickers are out of place` : ''}.</p>
      )}
      {model.aligned && (
        <p className="mv-legend">
          {(['added', 'changed', 'removed'] as const).map((k) => counts[k] > 0 && <span key={k} className={k}>{counts[k]} {k}</span>)}
          {moments.some((m) => !m.mark) && <span className="doubt">to check</span>}
        </p>
      )}
    </section>
  );
});

const CHECKED: Record<string, string> = { ok: 'Checked', mismatch: 'Does not match', unchecked: 'Not checked' };

const startText = (c: StartCheck) => `${CHECKED[c.status || ''] || c.status}${c.note ? `: ${c.note}` : ''}`;

function Statistics({ detail: d }: { detail: Detail }) {
  const st = d.stats || {}, check = d.start_check || d.record?.start_check;
  const cells: [string, string, string?][] = [
    ['Moves', String(st.stm ?? '–'), `${st.stm ?? '–'} STM, ${st.etm ?? '–'} ETM, ${st.htm ?? '–'} HTM, ${st.qtm ?? '–'} QTM`],
    ['TPS over the solve', fmtNum(st.solve_tps, 1), `${fmtNum(st.tps, 2)} from the first move to the last`], ['TPS without pauses', fmtNum(st.execution_tps, 1)],
    ['Paused', `${fmtNum(st.pause_time, 1)} s`, st.pauses && `${st.pauses.length} pauses over ${PAUSE} s`], ['Longest pause', `${fmtNum(st.longest_pause, 1)} s`],
    ['Inspection', typeof d.record?.inspection === 'number' ? `${d.record.inspection.toFixed(1)} s` : '–'],
  ];
  return (
    <section className="glass panel sp-stats">
      <dl>{cells.map(([k, v, more]) => <div key={k} title={more}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <dl className="sp-from">
        <dt>Scramble</dt><dd>{d.scramble || d.record?.scramble || '–'}</dd>
        {check && <><dt>Start</dt><dd>{startText(check)}</dd></>}
      </dl>
    </section>
  );
}
