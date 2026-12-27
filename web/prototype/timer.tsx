// The timer. The time stands in one place through every phase; what is around it comes and goes.

import { useEffect, useLayoutEffect, useRef } from 'react';
import { deleteSolve, openSolve, scramble, send, setPenalty } from '../src/actions';
import { timerFace } from '../src/clock';
import { Icon, Net } from '../src/components/bits';
import { openSettings } from './settings';
import { PALETTE } from '../src/cube3d';
import { fmt, fmtNum, sentence } from '../src/format';
import { get, isIdle, phaseOf, useStore } from '../src/store';
import type { Penalty, StartCheck } from '../src/types';
import { alerts } from '../src/voice';
import { useLateFocus } from './late';
import { reduced } from './look';
import { useBest } from './moments';
import { css, IconButton, Segmented } from './ui';

export function TimerView() {
  const state = useStore((s) => s.snap?.scramble?.state);
  return (
    <section className="timer-view">
      <Camera />
      <ScrambleBar />
      <div className="timer-area">
        <div className="slab glass" />
        <Clock />
        <After />
      </div>
      <div className="side">
        <CheckCard />
        <div className="glass panel net-card">
          <Net colours={state} label="Scrambled cube, white top and green front" />
        </div>
      </div>
      <button className="btn cancel-btn" onClick={() => send('escape')}>Cancel <kbd>Esc</kbd></button>
      <LiveStrip />
    </section>
  );
}

function ScrambleBar() {
  const { text, can_prev } = useStore((s) => s.snap?.scramble) || {};
  const idle = useStore(isIdle);
  return (
    <header className="scramble-bar glass">
      <IconButton className="ghost rail-open" icon="chart" label="Solves" onClick={() => document.body.classList.toggle('rail-shown')} />
      <IconButton className="ghost" icon="chevron-left" label="Previous scramble" keys="←" disabled={!idle || !can_prev} onClick={() => scramble('prev')} />
      <div className="scramble" aria-live="polite" aria-label={text}>
        {text?.split(' ').map((m, i) => <span key={`${text}${i}`} style={css({ '--k': i })}>{m}</span>)}
      </div>
      <IconButton className="ghost" icon="chevron-right" label="Next scramble" keys="→" disabled={!idle} onClick={() => scramble('next')} />
      <IconButton className="ghost rail-open" icon="sliders" label="Settings" keys="," onClick={() => void openSettings()} />
    </header>
  );
}

/** Written on every frame, past React, as on the shipping page: no animation ever touches it. */
function Clock() {
  const time = useRef<HTMLDivElement>(null);
  const hint = useRef<HTMLDivElement>(null);
  const left = useRef<HTMLElement>(null);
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
      if (key === shown || !time.current || !hint.current) return;
      shown = key;
      time.current.textContent = face.text;
      time.current.className = `time ${face.cls}`;
      hint.current.textContent = face.hint;
    };
    tick();
    return () => cancelAnimationFrame(raf);
  }, []);
  return (
    <>
      <div ref={time} className="time" aria-live="off" />
      <div className="under">
        <i ref={left} className="hold-bar" aria-hidden="true" />
        <i className="inspect-bar" aria-hidden="true" />
        <div ref={hint} className="timer-sub" />
      </div>
    </>
  );
}

const PENALTIES: [Penalty, string, string][] = [['', 'OK', 'No penalty (Ctrl+1)'], ['+2', '+2', 'Ctrl+2'], ['DNF', 'DNF', 'Did not finish (Ctrl+3)']];

export const PenaltyControl = ({ id, value }: { id: string; value: Penalty }) => (
  <Segmented label="Penalty" className={`penalty p${PENALTIES.findIndex(([p]) => p === value)}`} options={PENALTIES} value={value} onPick={(p) => setPenalty(id, p)} />
);

/** After the stop: what the solve was, and what can be done with it. */
function After() {
  const id = useStore((s) => (phaseOf(s) === 'stopped' ? s.snap?.last_solve : null));
  const penalty = useStore((s) => s.solves.find((x) => x.id === id)?.penalty ?? s.snap?.timer?.result?.penalty ?? '');
  const best = useBest();
  const focus = useLateFocus();
  if (!id || focus) return null;
  return (
    <div className="after">
      {best && (
        <div className="best" role="status">
          <span className="best-stickers" aria-hidden="true">{Array.from({ length: 9 }, (_, i) => <i key={i} style={css({ '--k': (i % 3) + Math.floor(i / 3) })} />)}</span>
          New best{best.by !== null && <span>{fmt(best.by)} s faster</span>}
        </div>
      )}
      <div className="last-actions">
        <PenaltyControl id={id} value={penalty} />
        <button className="btn" onClick={() => openSolve(id)}><Icon name="play" size={13} />Replay</button>
        <IconButton icon="trash" label="Delete this solve" keys="Ctrl Z" className="ghost" onClick={() => deleteSolve(id)} />
      </div>
    </div>
  );
}

/** One picture: a card under the time, which grows to the whole window when the solve starts. The
 * layout changes at once and the way there is a transform, so the clock waits for nothing. */
function Camera() {
  const { fps, ok, error } = useStore((s) => {
    const live = s.snap?.live || {};
    return { fps: Math.round(live.fps || 0), ok: !live.camera || live.camera === 'ok', error: live.camera_error };
  });
  const display = useStore((s) => s.snap?.settings?.solve_display);
  const focus = useLateFocus() && display !== 'timer';
  const status = useStore((s) => s.snap?.check?.status);
  const card = useRef<HTMLDivElement>(null);
  const was = useRef<DOMRect | null>(null);
  useLayoutEffect(() => {
    const el = card.current!;
    const now = el.getBoundingClientRect(), before = was.current;
    was.current = now;
    if (!before?.width || !now.width || reduced()) return;
    const k = Math.max(before.width / now.width, before.height / now.height);
    const x = before.x + before.width / 2 - now.x - now.width / 2, y = before.y + before.height / 2 - now.y - now.height / 2;
    const move = el.animate([{ transform: `translate(${x}px, ${y}px) scale(${k})` }, { transform: 'none' }],
      { duration: 380, easing: 'cubic-bezier(.22, 1, .36, 1)' });
    return () => move.cancel();
  }, [focus]);
  useEffect(() => {
    const el = card.current!;
    const seen = new ResizeObserver(() => { was.current = el.getBoundingClientRect(); });
    seen.observe(el);
    return () => seen.disconnect();
  }, []);
  const src = window.MLCUBE_MOCK?.camera;
  return (
    <div ref={card} className={`camera-card ${error ? 'down' : ''}`}>
      <img className="camera" alt="Live camera" src={src} />
      <span className={`camera-badge ${ok ? '' : 'bad'}`}>{fps ? `${fps} fps` : ''}</span>
      <span className="camera-check" data-status={status}>{status === 'ok' && <Icon name="check" size={13} />}{CHECK_TEXT[status || 'unchecked'][0]}</span>
      {error && <div className="camera-off" role="status">{error}</div>}
    </div>
  );
}

// ---- the start check -------------------------------------------------------------------------------

const CHECK_TEXT: Record<NonNullable<StartCheck['status']>, [string, string]> = {
  waiting: ['Checking the start state', 'Show the top face to the camera.'],
  ok: ['Start state checked', 'The top face matches the scramble.'],
  mismatch: ['Does not match the scramble', 'Scan the cube: show all six faces to the camera.'],
  scanning: ['Scanning the cube', 'Show each face to the camera.'],
  unchecked: ['Start state not checked', 'The solve will be saved as unchecked.'],
};
const GLYPH: Record<string, string> = { ok: 'check', mismatch: 'warn', unchecked: 'x' };
const NAMED: Record<string, string> = { white: 'U', red: 'R', green: 'F', yellow: 'D', orange: 'L', blue: 'B' };

const Facing = ({ colour, where }: { colour: string; where: string }) => (
  <span><span className="swatch" style={{ background: PALETTE[NAMED[colour]] || '#666' }} />{`${colour} ${where}`}</span>
);

function CheckCard() {
  const check = useStore((s) => s.snap?.check) || {};
  const up = useStore((s) => s.snap?.live?.up);
  const front = useStore((s) => s.snap?.live?.front);
  const idle = useStore((s) => isIdle(s) || phaseOf(s) === 'scanning');
  const status = check.status || 'unchecked';
  const [title, fallback] = CHECK_TEXT[status];
  const scan = status === 'scanning' ? check.scan : null;
  const seen = Object.values(scan?.faces || {}).filter((n) => n > 0).length;
  return (
    <div className="glass panel check-card" aria-live="polite" data-status={status}>
      <div className="check-head">
        <span key={status} className={`check-icon ${status}`}>{GLYPH[status] ? <Icon name={GLYPH[status]} size={14} /> : <span className="spin" />}</span>
        <span className="check-title">{title}</span>
      </div>
      <p className="check-note">{sentence(check.note) || fallback}</p>
      {scan && (
        <>
          <Net className="scan-net" colours={scan.facelets} label="Faces scanned so far" />
          <p className="check-note">{seen} of 6 faces seen</p>
        </>
      )}
      <div className="check-foot">
        <span className="facing">
          {up && <Facing colour={up} where="on top" />}
          {front && <Facing colour={front} where="in front" />}
        </span>
        {idle && <button className="btn small ghost" title="Start the check again (Esc)" onClick={() => send('escape')}>{scan ? 'Restart scan' : 'Check again'}</button>}
      </div>
    </div>
  );
}

// ---- the moves heard live ----------------------------------------------------------------------------

function LiveStrip() {
  const moves = useStore((s) => s.snap?.live?.moves) || [];
  const tps = useStore((s) => fmtNum(s.snap?.live?.tps, 1));
  const from = Math.max(0, moves.length - 24);
  return (
    <div className="live-strip glass">
      <div className="live-moves">{moves.slice(from).map((m, i) => <span key={from + i}>{m}</span>)}</div>
      <span className="live-count"><b>{moves.length}</b> moves</span>
      <span className="live-count"><b>{tps}</b> TPS</span>
    </div>
  );
}
