// The left side: sessions, statistics, the solves and the healing queue.

import { memo, useEffect, useRef } from 'react';
import { deleteSession, deleteSolve, healSolve, newSession, openAnalytics, openSolve, renameSession, setPenalty, switchSession } from '../actions';
import { ROW_STEP } from '../clock';
import { fmt, fmtResult, HEAL_STATES, healAction, pct, place, queueInfo, type QueueInfo, roughly, startsIn, STEP_LABEL } from '../format';
import { session, sessionId, set, useStore } from '../store';
import type { Seconds, Step, Summary } from '../types';
import { Icon, ProgressBar, Ring } from './bits';
import { openSettings } from './settings';
import { openShortcuts } from './shortcuts';

export function Rail() {
  const name = useStore((s) => session(s)?.name) || 'Session';
  const menu = useStore((s) => s.menu);
  const button = useRef<HTMLButtonElement>(null);
  return (
    <aside className="rail">
      <div className="rail-top">
        <button ref={button} className="session-btn" aria-haspopup="menu" aria-expanded={menu} title="Sessions"
          onClick={() => set({ menu: !menu })}>
          <span className="session-name">{name}</span>
          <Icon name="chevron-down" size={14} />
        </button>
        <button className="btn icon-only ghost" title="Keyboard shortcuts (?)" aria-label="Keyboard shortcuts" onClick={openShortcuts}>
          <Icon name="keyboard" />
        </button>
        <button className="btn icon-only ghost" title="Settings (,)" aria-label="Settings" onClick={openSettings}>
          <Icon name="sliders" />
        </button>
        {menu && <SessionsMenu back={() => button.current?.focus()} />}
      </div>
      <Statistics />
      <AnalyticsLink />
      <Solves />
      <QueueNote />
    </aside>
  );
}

// ---- sessions -------------------------------------------------------------------------------------

function SessionsMenu({ back }: { back: () => void }) {
  const sessions = useStore((s) => s.sessions);
  const current = useStore(sessionId);
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const at = box.current?.querySelector<HTMLElement>('[aria-checked="true"]') || box.current?.querySelector('button');
    at?.focus();
  }, []);
  const close = () => set({ menu: false });
  const pick = (f: () => unknown) => () => {
    close();
    back();
    f();
  };
  const onKeyDown = (e: React.KeyboardEvent) => {
    const items = [...(box.current?.querySelectorAll('button') || [])];
    const i = items.indexOf(document.activeElement as HTMLButtonElement);
    if (e.key === 'ArrowDown' || e.key === 'ArrowUp') {
      e.preventDefault();
      items[(i + (e.key === 'ArrowDown' ? 1 : -1) + items.length) % items.length].focus();
    } else if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      close();
      back();
    } else if (e.key === 'Tab') close();
  };
  const action = (icon: string, label: string, f: () => unknown, cls = '') => (
    <button className={`menu-item ${cls}`} role="menuitem" onClick={pick(f)}>
      <span className="menu-check"><Icon name={icon} size={14} /></span>
      <span className="menu-label">{label}</span>
    </button>
  );
  return (
    <div ref={box} className="menu" role="menu" onKeyDown={onKeyDown}>
      {sessions.map((s) => (
        <button key={s.id} className="menu-item" role="menuitemradio" aria-checked={s.id === current} onClick={pick(() => switchSession(s.id))}>
          <span className="menu-check">{s.id === current && <Icon name="check" size={14} />}</span>
          <span className="menu-label">{s.name}</span>
          <span className="menu-count">{s.count ?? ''}</span>
        </button>
      ))}
      <div className="menu-sep" role="separator" />
      {action('plus', 'New session', newSession)}
      {action('pencil', 'Rename session', renameSession)}
      {action('trash', 'Delete session', deleteSession, 'danger')}
    </div>
  );
}

// ---- statistics ----------------------------------------------------------------------------------

function Statistics() {
  const st = useStore((s) => s.stats) || {};
  const latest = useStore((s) => s.solves.find((x) => x.time !== null && x.time !== undefined));
  const count = useStore((s) => s.solves.length);
  const single: Seconds = !latest ? null : latest.penalty === 'DNF' ? 'DNF' : latest.time! + (latest.penalty === '+2' ? 2 : 0);
  const rows: [string, Seconds, Seconds][] = [
    ['single', single, st.best],
    ['ao5', st.ao5, st.best_ao5],
    ['ao12', st.ao12, st.best_ao12],
    ['ao50', st.ao50, st.best_ao50],
    ['ao100', st.ao100, st.best_ao100],
  ];
  return (
    <section className="stats" aria-label="Statistics">
      <table className="stats-table">
        <thead><tr><th /><th>current</th><th>best</th></tr></thead>
        <tbody>
          {rows.map(([name, ...cells]) => (
            <tr key={name}>
              <th>{name}</th>
              {cells.map((v, i) => <td key={i} className={v === null || v === undefined ? 'none' : ''}>{fmt(v, { round: name !== 'single' })}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="stats-foot">
        <span>mean <b>{fmt(st.mean, { round: true })}</b></span>
        <span><b>{st.count ?? count}</b> solves</span>
      </div>
    </section>
  );
}

function AnalyticsLink() {
  const here = useStore((s) => s.route.view === 'analytics');
  return (
    <div className="rail-nav">
      <button className={`rail-link ${here ? 'on' : ''}`} aria-current={here ? 'page' : undefined} onClick={openAnalytics}>
        <Icon name="chart" />Analytics<kbd>A</kbd>
      </button>
    </div>
  );
}

// ---- solves -------------------------------------------------------------------------------------

function Solves() {
  const solves = useStore((s) => s.solves);
  const active = useStore((s) => s.route.id);
  const list = useRef<HTMLOListElement>(null);
  useEffect(() => {
    if (active) list.current?.querySelector('.active')?.scrollIntoView({ block: 'nearest' });
  }, [active]);
  return (
    <ol ref={list} className="solves" aria-label="Solves, newest first">
      {solves.length === 0 && <li className="solves-empty">No solves in this session yet.</li>}
      {solves.map((s, i) => <SolveRow key={s.id} solve={s} number={solves.length - i} active={s.id === active} />)}
    </ol>
  );
}

const SolveRow = memo(({ solve: s, number, active }: { solve: Summary; number: number; active: boolean }) => {
  const info = useStore((x) => queueInfo(x.snap?.queue, s.id));
  const healing = useStore((x) => (x.snap?.healing || []).includes(s.id));
  const res = fmtResult(s.time, s.penalty);
  const heal = useStore((x) => (x.snap?.queue ? healAction(s, info) : null));
  const plus = s.penalty === '+2', dnf = s.penalty === 'DNF';
  return (
    <li className={`solve-row ${active ? 'active' : ''}`}>
      <button className="solve-open" onClick={() => openSolve(s.id)} title={`Open solve ${number}`}>
        <span className="n">{number}</span>
        <span className={`t ${dnf ? 'dnf' : ''}`}>{res.main}{plus && res.note && <span className="plus">+</span>}</span>
        <Pace solve={s} info={info} />
        <Status solve={s} info={info} healing={healing} />
      </button>
      {info?.kind === 'current' && info.progress && (
        <ProgressBar fraction={info.progress.overall} className={`row-bar ${info.paused ? 'paused' : ''}`} />
      )}
      <div className="solve-actions">
        {heal && (
          <button className={`mini heal ${heal.action}`} title={heal.title} aria-label={heal.label} onClick={() => healSolve(s.id, heal.action)}>
            <Icon name={heal.icon} size={14} />
          </button>
        )}
        <button className={`mini ${plus ? 'on' : ''}`} title={plus ? 'Remove +2' : 'Add +2'} onClick={() => setPenalty(s.id, plus ? '' : '+2')}>+2</button>
        <button className={`mini ${dnf ? 'on' : ''}`} title={dnf ? 'Remove DNF' : 'Mark DNF'} onClick={() => setPenalty(s.id, dnf ? '' : 'DNF')}>DNF</button>
        <button className="mini icon" title="Delete solve" aria-label="Delete solve" onClick={() => deleteSolve(s.id)}><Icon name="trash" size={14} /></button>
      </div>
    </li>
  );
});

/** As `ROW_STEP`, where the row has no room for the long word. */
const short = (step: Step | null) => (step && step !== 'healing' ? ROW_STEP[step] : 'recon');

/** Turns a second, or how far the solve's healing is. */
function Pace({ solve: s, info }: { solve: Summary; info: QueueInfo | null }) {
  if (info?.kind === 'current') {
    const p = info.progress;
    const what = p ? `${short(p.step)} ${pct(p.overall)}` : short(info.stage);
    return <span className={`tps q now ${info.paused ? 'paused' : ''}`}>{info.paused ? 'paused' : what}</span>;
  }
  if (info) return <span className="tps q">{place(info.position)} in queue</span>;
  return <span className="tps">{s.time === null || s.time === undefined ? 'tracked' : s.tps ? `${s.tps.toFixed(1)} tps` : ''}</span>;
}

function Status({ solve: s, info, healing }: { solve: Summary; info: QueueInfo | null; healing: boolean }) {
  if (info?.kind === 'current') {
    const p = info.progress;
    const left = p && p.left > 0 && !info.paused ? ` · ${roughly(p.left)} left` : '';
    const title = p ? `${STEP_LABEL[p.step] || 'Reconstructing'} · ${pct(p.overall)}${left}` : info.stage ? STEP_LABEL[info.stage] : 'Reconstructing';
    return <span className="st busy" title={title}><Ring fraction={p?.overall} /></span>;
  }
  if (info) return <span className="st queued" title={`${place(info.position)} in the reconstruction queue · ${startsIn(info)}`}><Icon name="clock" size={13} /></span>;
  const state = s.status && HEAL_STATES[s.status] ? s.status : s.healing || healing ? 'queued' : null;
  if (state) {
    const st = HEAL_STATES[state];
    return <span className={`st ${state}`} title={st.title}>{st.icon ? <Icon name={st.icon} size={13} /> : <Ring />}</span>;
  }
  if (s.solved === true) return <span className="st ok" title={s.healed ? 'Tracked moves reach solved (reconstructed)' : 'Tracked moves reach solved'}><Icon name="check" size={13} /></span>;
  if (s.solved === false) return <span className="st bad" title="Tracked moves do not reach solved"><Icon name="x" size={13} /></span>;
  return <span className="st" />;
}

// ---- the healing queue ---------------------------------------------------------------------------

/** Quietly under the solves: what runs now and how far it has got, the time left, and how many
 * wait after it. */
function QueueNote() {
  const q = useStore((s) => s.snap?.queue);
  if (!q?.length) return null;
  const p = q.current ? q.progress : null;
  const waiting = (q.queued || []).length;
  const { current } = q;
  let what, count = null, more = null;
  if (p) {
    what = `${STEP_LABEL[p.step] || 'Reconstructing'} · ${pct(p.overall)}`;
    more = (
      <>
        <ProgressBar fraction={p.overall} className={q.paused ? 'paused' : ''} />
        <span className="queue-sub">
          <span>{q.paused ? 'Paused while you solve' : p.left > 0 ? `${roughly(p.left)} left` : 'Finishing'}</span>
          {waiting > 0 && <span className="queue-count" title="Solves waiting after this one">{waiting} waiting</span>}
        </span>
      </>
    );
  } else { // nothing runs yet, or a server that sends no progress
    what = q.paused ? 'Reconstruction waits for the solve' : q.stage ? STEP_LABEL[q.stage] : 'Reconstruction queued';
    count = <span className="queue-count">{q.length} {q.length === 1 ? 'solve' : 'solves'}</span>;
  }
  const title = q.paused ? 'Reconstruction pauses while you solve, so the camera keeps every frame'
    : current ? `Open the solve being reconstructed${p?.text ? ` (${p.text})` : ''}` : '';
  return (
    <div className="queue-note" aria-live="polite" title={title}>
      <button className={`queue-btn ${p ? 'with-progress' : ''}`} disabled={!current} onClick={() => current && openSolve(current)}>
        <span className="queue-line">
          {p || (q.stage && !q.paused) ? <Ring fraction={p?.overall} /> : <Icon name="clock" size={13} />}
          <span className="queue-what">{what}</span>
          {count}
        </span>
        {more}
      </button>
    </div>
  );
}
