// One solve: the cube replaying it, lit by its own top face, beside the reconstruction and the moves.

import { memo, useEffect, useLayoutEffect, useMemo, useRef, useState, useSyncExternalStore } from 'react';
import { deleteSolve, go, openSolve } from '../src/actions';
import { api } from '../src/api';
import { Icon } from '../src/components/bits';
import { Cube3D } from '../src/cube3d';
import { fmt, fmtNum, fmtResult } from '../src/format';
import { page } from '../src/keys';

import { neighbours, session, useStore } from '../src/store';
import type { Player as PagePlayer } from '../src/player';
import { DeskVideo } from './desk';
import { filmed } from './fake';
import { shine } from './light';
import { type Moment, momentsOf, useMarks } from './marks';
import { Player, SPEEDS } from './playback/player';
import { type FilmedDetail as Detail, hasDiff, type List, type ShownMove, SolveModel } from './playback/solve-model';
import { Reconstruction } from './reconstruction';
import { Stages } from './stages';
import { PenaltyControl } from './timer';
import { css, IconButton, Segmented } from './ui';

export function SolvePage({ id, first }: { id: string; first: Detail | null }) {
  const [detail, setDetail] = useState(first);
  const summary = useStore((s) => s.solves.find((x) => x.id === id)); // changes with the solve
  useEffect(() => {
    let alive = true;
    api<Detail>('GET', `/api/solves/${id}`).then((d) => alive && setDetail(d), () => {});
    return () => { alive = false; };
  }, [id, summary]);
  if (detail) return <Solve detail={detail} />;
  return (
    <section className="not-drawn">
      <p>This solve could not be loaded. It may have been deleted.</p>
      <button className="btn" onClick={() => go('#/')}>Back to the timer</button>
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
  const moments = momentsOf(d, useMarks());
  const [check, setCheck] = useState<number | null>(null); // the moment being checked
  const [landed, setLanded] = useState(false); // a reconstruction finished while the page was open
  const healed = useRef(d.healed);
  useEffect(() => {
    if (d.healed && !healed.current) setLanded(true);
    healed.current = d.healed;
  }, [d.healed]);
  useLayoutEffect(() => player.setModel(model), [player, model]);
  useEffect(() => {
    page.player = player as unknown as PagePlayer; // the same, a little newer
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
        {d.video && <Film id={d.id} model={model} player={player} />}
        <CubeCanvas player={player} />
        <Transport player={player} model={model} playing={playing} rate={rate} />
      </div>
      <div className="sp-side">
        <Reconstruction detail={d} player={player} model={model} check={check} setCheck={setCheck} />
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
        <span>{whenText(d.when)}</span>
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

/** The solve's video, which starts with the inspection when that was filmed. Drawn here (desk.ts), from
 * the moves really made, whatever the list beside it says. */
const Film = memo(({ id, model, player }: { id: string; model: SolveModel; player: Player }) => {
  const canvas = useRef<HTMLCanvasElement>(null);
  const cube = useStore((s) => s.cube)!;
  const offset = model.detail.video_offset || 0, length = offset + model.duration + 0.4;
  useLayoutEffect(() => {
    const truth = new SolveModel(filmed(id) || model.detail, 'moves', cube);
    const video = new DeskVideo(canvas.current!, cube, length, (v) => truth.at(v - offset));
    player.setVideo(video as unknown as HTMLVideoElement);
    player.videoReady();
    return () => {
      player.setVideo(null);
      video.destroy();
    };
  }, [id, cube, player, offset, length]);
  return <canvas ref={canvas} className="film" aria-label="Video of the solve" onClick={player.toggle} />;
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
  const at = (e: React.PointerEvent) => {
    const r = line.current!.getBoundingClientRect();
    return model.timeAt(100 * Math.max(0, Math.min(1, (e.clientX - r.left) / r.width)));
  };
  return (
    <div className="timeline glass panel">
      <div ref={line} className="tl" onPointerDown={(e) => {
        if (e.button !== 0) return;
        line.current!.setPointerCapture(e.pointerId);
        player.drag(at(e));
      }} onPointerMove={(e) => line.current!.hasPointerCapture(e.pointerId) && player.drag(at(e))}
      onPointerUp={() => player.drop()} onPointerCancel={() => player.drop()}>
        <Marks model={model} stage={stage} before={before} />
        {moments.map((m) => <i key={m.key} className={`tl-doubt ${m.mark || ''}`} style={span(model, m.from, m.to)} />)}
        <div ref={head} className="tl-head"><i /></div>
      </div>
    </div>
  );
}

const Marks = memo(({ model, stage, before }: { model: SolveModel; stage: number; before: boolean }) => {
  const kinds = model.changeKinds();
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
        )) || <div className="tl-none" style={{ marginLeft: `${model.x(0)}%` }}>Stages show once the moves reach solved.</div>}
      </div>
      <div className="tl-track">{model.moves.map((m, i) => <i key={i} className={kinds[i] || ''} style={span(model, m.start, m.end)} />)}</div>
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
      {staged ? model.stages!.map((s, k) => (
        <div key={k} className="mv-row">
          <span className="mv-stage">{s.name}</span>
          <span className="mv-list">{shown.map((m, i) => Math.max(0, m.stage) === k && move(m, i))}</span>
        </div>
      )) : <div className="mv-list">{shown.map(move)}</div>}
      {model.aligned && (
        <p className="mv-legend">
          {(['added', 'changed', 'removed'] as const).map((k) => counts[k] > 0 && <span key={k} className={k}>{counts[k]} {k}</span>)}
          {moments.some((m) => !m.mark) && <span className="doubt">to check</span>}
        </p>
      )}
    </section>
  );
});

function Statistics({ detail: d }: { detail: Detail }) {
  const st = d.stats || {};
  const cells: [string, string][] = [
    ['Moves', String(st.stm ?? '–')], ['TPS over the solve', fmtNum(st.solve_tps, 1)], ['TPS without pauses', fmtNum(st.execution_tps, 1)],
    ['Paused', `${fmtNum(st.pause_time, 1)} s`], ['Longest pause', `${fmtNum(st.longest_pause, 1)} s`],
    ['Inspection', typeof d.record?.inspection === 'number' ? `${d.record.inspection.toFixed(1)} s` : '–'],
  ];
  return (
    <section className="glass panel sp-stats">
      <dl>{cells.map(([k, v]) => <div key={k}><dt>{k}</dt><dd>{v}</dd></div>)}</dl>
      <p className="sp-scramble"><Icon name="cube" size={14} />{d.scramble || '–'}</p>
    </section>
  );
}
