// The timer: scramble, the big clock, the camera, the start check and the moves heard live.

import { useEffect, useRef, useState } from 'react';
import { deleteSolve, openSolve, scramble, send, setPenalty } from '../actions';
import { api } from '../api';
import { timerFace } from '../clock';
import { PALETTE } from '../cube3d';
import { fmtNum, sentence } from '../format';
import { get, isIdle, phaseOf, useStore } from '../store';
import type { StartCheck } from '../types';
import { alerts } from '../voice';
import { Icon, Net, PenaltyControl } from './bits';

export function TimerView() {
  const state = useStore((s) => s.snap?.scramble?.state);
  return (
    <section className="timer-view">
      <ScrambleBar />
      <button className="btn cancel-btn" title="Cancel (Esc)" onClick={() => send('escape')}>Cancel <kbd>Esc</kbd></button>
      <div className="timer-area">
        <Clock />
        <LastActions />
      </div>
      <Camera />
      <CheckCard />
      <div className="card net-card" title="The scrambled cube, white top and green front">
        <Net colours={state} label="Scrambled cube" />
      </div>
      <LiveStrip />
    </section>
  );
}

function ScrambleBar() {
  const { text, can_prev } = useStore((s) => s.snap?.scramble) || {};
  const idle = useStore(isIdle);
  return (
    <header className="scramble-bar">
      <button className="btn icon-only ghost" title="Previous scramble (←)" aria-label="Previous scramble"
        disabled={!idle || !can_prev} onClick={() => scramble('prev')}><Icon name="chevron-left" size={18} /></button>
      <div className="scramble" aria-live="polite" title={text ? 'Scramble (WCA orientation: white top, green front)' : ''}>{text}</div>
      <button className="btn icon-only ghost" title="Next scramble (→)" aria-label="Next scramble"
        disabled={!idle} onClick={() => scramble('next')}><Icon name="chevron-right" size={18} /></button>
    </header>
  );
}

/** Written on every frame, past React: it changes a hundred times a second. */
function Clock() {
  const timer = useRef<HTMLDivElement>(null);
  const sub = useRef<HTMLDivElement>(null);
  useEffect(() => {
    let raf = 0, shown = '';
    const tick = () => {
      raf = requestAnimationFrame(tick);
      const now = performance.now();
      alerts(now);
      const { snap, solves } = get();
      const last = solves.find((s) => s.id === snap?.last_solve) || null;
      const face = timerFace(snap, last, now);
      const key = `${face.text}|${face.cls}|${face.hint}`;
      if (key === shown || !timer.current || !sub.current) return;
      shown = key;
      timer.current.textContent = face.text;
      timer.current.className = `timer ${face.cls}`;
      sub.current.textContent = face.hint;
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, []);
  return (
    <>
      <div ref={timer} className="timer" aria-live="off" />
      <div ref={sub} className="timer-sub" />
    </>
  );
}

function LastActions() {
  const id = useStore((s) => (phaseOf(s) === 'stopped' ? s.snap?.last_solve : null));
  const penalty = useStore((s) => s.solves.find((x) => x.id === id)?.penalty ?? s.snap?.timer?.result?.penalty ?? '');
  if (!id) return null;
  return (
    <div className="last-actions">
      <PenaltyControl value={penalty} onPick={(p) => setPenalty(id, p)} />
      <button className="btn" title="Open this solve" onClick={() => openSolve(id)}>Replay <Icon name="arrow-right" size={14} /></button>
      <button className="btn icon-only ghost" title="Delete this solve (Ctrl+Z)" aria-label="Delete this solve" onClick={() => deleteSolve(id)}>
        <Icon name="trash" />
      </button>
    </div>
  );
}

// The server keeps one camera stream per page and ends it when told: WebKit goes on receiving the
// stream of a removed image, until no connection is left for anything else.
const PAGE = Math.random().toString(36).slice(2);
let streams = 0;

/** The live picture (MJPEG). It runs only while this view shows; asked for again when it fails. */
function Camera() {
  const { fps, camera, camera_error: error } = useStore((s) => {
    const live = s.snap?.live || {};
    return { fps: Math.round(live.fps || 0), camera: live.camera, camera_error: live.camera_error };
  });
  const [off, setOff] = useState(false);
  const [fails, setFails] = useState(0);
  const [stream, setStream] = useState(() => ++streams); // in the address: a new one is a new stream
  const img = useRef<HTMLImageElement>(null);
  useEffect(() => {
    const el = img.current;
    return () => el?.removeAttribute('src');
  }, []);
  useEffect(() => () => {
    api('POST', '/api/camera/stop', { page: PAGE, stream }).catch(() => {}); // the next stream ends it too
  }, [stream]);
  useEffect(() => {
    if (!fails) return;
    const again = setTimeout(() => setStream(++streams), 3000);
    return () => clearTimeout(again);
  }, [fails]);
  const ok = !camera || camera === 'ok';
  const rate = fps ? `${fps} fps` : '';
  const trouble = camera === 'slow' ? 'quick turns may be missed' : `camera ${camera}`;
  const src = window.MLCUBE_MOCK?.camera || `/camera.mjpg?page=${PAGE}&stream=${stream}`;
  return (
    <div className={`card camera-card ${off ? 'off' : ''} ${error ? 'down' : ''}`}>
      <img ref={img} className="camera" alt="Live camera" src={src} onLoad={() => setOff(false)}
        onError={() => {
          setOff(true);
          setFails((n) => n + 1);
        }} />
      <span className={`camera-badge ${ok ? '' : 'bad'}`}>{ok ? rate : [rate, trouble].filter(Boolean).join(' · ')}</span>
      <div className="camera-off" role="status">{error || 'Camera not available. Trying again…'}</div>
    </div>
  );
}

// ---- the start check ------------------------------------------------------------------------------

const CHECK_TEXT: Record<NonNullable<StartCheck['status']>, [string, string]> = {
  waiting: ['Checking the start state', 'Show the top face to the camera.'],
  ok: ['Start state checked', 'The top face matches the scramble.'],
  mismatch: ['Does not match the scramble', 'Scan the cube: show all six faces to the camera.'],
  scanning: ['Scanning the cube', 'Show each face to the camera.'],
  unchecked: ['Start state not checked', 'The solve will be saved as unchecked.'],
};
const GLYPH: Record<string, string> = { ok: 'check', mismatch: 'warn', unchecked: 'x' };
const NAMED: Record<string, string> = { white: 'U', red: 'R', green: 'F', yellow: 'D', orange: 'L', blue: 'B' };

function Facing({ colour, where }: { colour: string; where: string }) {
  return <><span className="swatch" style={{ background: PALETTE[NAMED[colour]] || '#666' }} />{`${colour} ${where}`}</>;
}

function CheckCard() {
  const check = useStore((s) => s.snap?.check) || {};
  const up = useStore((s) => s.snap?.live?.up);
  const front = useStore((s) => s.snap?.live?.front);
  const idle = useStore((s) => isIdle(s) || phaseOf(s) === 'scanning');
  const status = check.status || 'unchecked';
  const [title, fallback] = CHECK_TEXT[status] || [status, ''];
  return (
    <div className="card check-card" aria-live="polite" data-status={status}>
      <div className="check-head">
        <span className={`check-icon ${status}`}>{GLYPH[status] ? <Icon name={GLYPH[status]} size={14} /> : <span className="spin" />}</span>
        <span className="check-title">{title}</span>
        {idle && (
          <button className="btn ghost small" title="Start the check again (Esc)" onClick={() => send('escape')}>
            {status === 'scanning' ? 'Restart scan' : 'Check again'}
          </button>
        )}
      </div>
      <p className="check-note">{sentence(check.note) || fallback}</p>
      {status === 'scanning' && check.scan && <Scan facelets={check.scan.facelets} faces={check.scan.faces || {}} />}
      <div className="check-foot">
        <span>{check.mode === 'scan' ? 'Scan each solve' : 'Scramble, checked by camera'}</span>
        {(up || front) && (
          <span className="facing">
            {up && <Facing colour={up} where="on top" />}
            {front && <Facing colour={front} where="in front" />}
          </span>
        )}
      </div>
    </div>
  );
}

function Scan({ facelets, faces }: { facelets?: (string | null)[]; faces: Record<string, number> }) {
  const seen = Object.values(faces).filter((n) => n > 0).length;
  return (
    <>
      <Net className="scan-net" colours={facelets} label="Faces scanned so far" />
      <div className="scan-progress">
        <span>{seen} of 6 faces seen</span>
        <span className="scan-faces">
          {[...'URFDLB'].map((f) => (
            <span key={f} className={`scan-face ${faces[f] ? 'seen' : ''}`} title={`${f}: ${faces[f] || 0} readings`}
              style={{ '--c': PALETTE[f] } as React.CSSProperties} />
          ))}
        </span>
      </div>
    </>
  );
}

function LiveStrip() {
  const moves = useStore((s) => s.snap?.live?.moves) || [];
  const tps = useStore((s) => fmtNum(s.snap?.live?.tps, 1));
  const from = Math.max(0, moves.length - 28);
  return (
    <div className="live-strip">
      <div className="live-moves">
        {moves.slice(from).map((m, i) => <span key={from + i} className={from + i === moves.length - 1 ? 'mv last' : 'mv'}>{m}</span>)}
      </div>
      <div className="live-side">
        <span className="live-count">{moves.length ? `${moves.length} moves` : ''}</span>
        <span className="live-tps"><b>{tps}</b> TPS</span>
      </div>
    </div>
  );
}
