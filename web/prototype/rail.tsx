// The left side: sessions, statistics, the solves and the reconstruction queue.

import { memo, useEffect, useRef, useState } from 'react';
import { deleteSession, deleteSolve, healSolve, newSession, openAnalytics, openSolve, renameSession, setPenalty, switchSession } from '../src/actions';
import { Icon, ProgressBar, Ring } from '../src/components/bits';
import { openShortcuts } from '../src/components/shortcuts';
import { fmt, fmtResult, healAction, pct, place, queueInfo, type QueueInfo, roughly } from '../src/format';
import { session, sessionId, set, type State, useStore } from '../src/store';
import type { Seconds, Summary } from '../src/types';
import { STEPS } from './reconstruction';
import { openSettings } from './settings';
import { IconButton, Menu, Rolling } from './ui';

export function Rail({ shown }: { shown: State['route'] }) {
  return (
    <aside className="rail glass">
      <div className="rail-top">
        <Sessions />
        <IconButton className="ghost" icon="keyboard" label="Keyboard shortcuts" keys="?" onClick={openShortcuts} />
        <IconButton className="ghost" icon="sliders" label="Settings" keys="," onClick={() => void openSettings()} />
      </div>
      <Statistics />
      <button className={`rail-link ${shown.view === 'analytics' ? 'on' : ''}`} onClick={openAnalytics}><Icon name="chart" />Analytics<kbd>A</kbd></button>
      <Solves active={shown.id} />
      <QueueNote />
    </aside>
  );
}

function Sessions() {
  const open = useStore((s) => s.menu);
  const sessions = useStore((s) => s.sessions);
  const current = useStore(sessionId);
  const name = useStore((s) => session(s)?.name) || 'Session';
  const act = (icon: string, label: string, f: () => unknown, cls = '') => (
    <Menu.Item className={`pop-item ${cls}`} onClick={() => void f()}><span className="pop-check"><Icon name={icon} size={14} /></span>{label}</Menu.Item>
  );
  return (
    <Menu.Root open={open} onOpenChange={(menu) => set({ menu })} modal={false}>
      <Menu.Trigger className="session-btn"><span className="session-name">{name}</span><Icon name="chevron-down" size={14} /></Menu.Trigger>
      <Menu.Portal>
        <Menu.Positioner className="floating menu" align="start" sideOffset={6}>
          <Menu.Popup className="pop glass">
            <Menu.RadioGroup value={current} onValueChange={(id) => void switchSession(id as string)}>
              {sessions.map((s) => (
                <Menu.RadioItem key={s.id} value={s.id} closeOnClick className="pop-item">
                  <span className="pop-check"><Menu.RadioItemIndicator><Icon name="check" size={14} /></Menu.RadioItemIndicator></span>
                  <span className="pop-label">{s.name}</span><span className="pop-count">{s.count}</span>
                </Menu.RadioItem>
              ))}
            </Menu.RadioGroup>
            <Menu.Separator className="pop-sep" />
            {act('plus', 'New session', newSession)}
            {act('pencil', 'Rename session', renameSession)}
            {act('trash', 'Delete session', deleteSession, 'danger')}
          </Menu.Popup>
        </Menu.Positioner>
      </Menu.Portal>
    </Menu.Root>
  );
}

function Statistics() {
  const st = useStore((s) => s.stats) || {};
  const latest = useStore((s) => s.solves.find((x) => x.time !== null && x.time !== undefined));
  const single: Seconds = !latest ? null : latest.penalty === 'DNF' ? 'DNF' : latest.time! + (latest.penalty === '+2' ? 2 : 0);
  const rows: [string, Seconds, Seconds][] = [
    ['single', single, st.best], ['ao5', st.ao5, st.best_ao5], ['ao12', st.ao12, st.best_ao12],
    ['ao50', st.ao50, st.best_ao50], ['ao100', st.ao100, st.best_ao100],
  ];
  return (
    <section className="stats" aria-label="Statistics">
      <table>
        <thead><tr><th /><th>current</th><th>best</th></tr></thead>
        <tbody>
          {rows.filter(([, now], i) => i < 3 || (now !== null && now !== undefined)).map(([name, ...cells]) => (
            <tr key={name}>
              <th>{name}</th>
              {cells.map((v, i) => (
                <td key={i} className={[v === null || v === undefined ? 'none' : '', i === 0 && typeof v === 'number' && v === cells[1] ? 'top' : ''].join(' ')}>
                  <Rolling text={fmt(v, { round: name !== 'single' })} />
                </td>
              ))}
            </tr>
          ))}
        </tbody>
      </table>
      <div className="stats-foot"><span>mean <b><Rolling text={fmt(st.mean, { round: true })} /></b></span><span><b>{st.count ?? 0}</b> solves</span></div>
    </section>
  );
}

function Solves({ active }: { active: string | null }) {
  const solves = useStore((s) => s.solves);
  const best = useStore((s) => s.stats?.best);
  const list = useRef<HTMLOListElement>(null);
  const [first] = useState(() => new Set<string>()); // there when the list was first drawn: no entrance
  if (!first.size) for (const s of solves) first.add(s.id);
  useEffect(() => {
    if (active) list.current?.querySelector('.active')?.scrollIntoView({ block: 'nearest' });
  }, [active]);
  return (
    <ol ref={list} className="solves" aria-label="Solves, newest first">
      {solves.length === 0 && <li className="solves-empty">Solves show up here. Hold space to do the first.</li>}
      {solves.map((s, i) => (
        <SolveRow key={s.id} solve={s} number={solves.length - i} active={s.id === active} fresh={!first.has(s.id) && i === 0}
          best={s.penalty !== 'DNF' && s.time !== null && s.time + (s.penalty === '+2' ? 2 : 0) === best} />
      ))}
    </ol>
  );
}

const SolveRow = memo(({ solve: s, number, active, fresh, best }: { solve: Summary; number: number; active: boolean; fresh: boolean; best: boolean }) => {
  const info = useStore((x) => queueInfo(x.snap?.queue, s.id));
  const res = fmtResult(s.time, s.penalty);
  const heal = useStore((x) => (x.snap?.queue ? healAction(s, info) : null));
  const plus = s.penalty === '+2', dnf = s.penalty === 'DNF';
  return (
    <li className={`solve-row ${active ? 'active' : ''} ${fresh ? 'fresh' : ''}`}>
      <button className="solve-open" onClick={() => openSolve(s.id)} aria-current={active || undefined}>
        <span className="n">{number}</span>
        <span className={`t ${dnf ? 'dnf' : ''} ${best ? 'top' : ''}`} data-time={s.id} title={best ? 'Best of the session' : undefined}>
          {res.main}{plus && res.note && <span className="plus">+</span>}
        </span>
        <Pace solve={s} info={info} />
        <Status solve={s} info={info} />
      </button>
      <div className="solve-actions">
        {heal && <button className={`mini heal ${heal.action}`} title={heal.title} aria-label={heal.label} onClick={() => healSolve(s.id, heal.action)}><Icon name={heal.icon} size={14} /></button>}
        <button className={`mini ${plus ? 'on' : ''}`} title={plus ? 'Remove +2' : 'Add +2'} onClick={() => setPenalty(s.id, plus ? '' : '+2')}>+2</button>
        <button className={`mini ${dnf ? 'on' : ''}`} title={dnf ? 'Remove DNF' : 'Mark DNF'} onClick={() => setPenalty(s.id, dnf ? '' : 'DNF')}>DNF</button>
        <button className="mini" title="Delete solve" aria-label="Delete solve" onClick={() => deleteSolve(s.id)}><Icon name="trash" size={14} /></button>
      </div>
    </li>
  );
});

function Pace({ solve: s, info }: { solve: Summary; info: QueueInfo | null }) {
  if (info?.kind === 'current') return <span className="tps now">{info.paused ? 'paused' : pct(info.progress?.overall)}</span>;
  if (info) return <span className="tps">{place(info.position)} in queue</span>;
  return <span className="tps">{s.time === null ? 'tracked' : s.tps ? `${s.tps.toFixed(1)} tps` : ''}</span>;
}

/** The ring of a reconstruction under way closes into how it ended. */
function Status({ solve: s, info }: { solve: Summary; info: QueueInfo | null }) {
  if (info?.kind === 'current') return <span className="st busy"><Ring fraction={info.progress?.overall} /></span>;
  if (info) return <span className="st" title="Waiting to be reconstructed"><Icon name="clock" size={13} /></span>;
  const ended = s.status === 'failed' || s.status === 'verified' || s.status === 'unsure';
  if (ended && (s.status === 'failed' || !(s.healed || s.solved))) return <span className="st failed" title="Could not be reconstructed"><Icon name="warn" size={14} /></span>;
  if (ended) return <span className="st done" title="Reconstructed"><Icon name="verified" size={14} /></span>;
  if (s.solved) return <span className="st ok" title="Tracked moves reach solved"><Icon name="check" size={13} /></span>;
  return <span className="st" />;
}

/** What runs now and how far it has got, the time left, and how many wait. */
function QueueNote() {
  const q = useStore((s) => s.snap?.queue);
  const p = q?.current ? q.progress : null;
  const waiting = q?.queued?.length || 0;
  return (
    <div className="queue-note" data-open={!!q?.length || undefined}>
      {q && q.length > 0 && (
        <button className="queue-btn" disabled={!q.current} onClick={() => q.current && openSolve(q.current)}>
          <span className="queue-line">
            <span>{p ? STEPS.find(([k]) => k === p.step)![2] : q.paused ? 'Waits for the solve' : 'Queued'}</span>
            <span>{waiting > 0 ? `${waiting} waiting` : ''}</span>
          </span>
          <ProgressBar fraction={p?.overall} className={q.paused ? 'paused' : ''} />
          <span className="queue-line faint">
            <span>{q.paused ? 'Paused while you solve' : p && p.left > 0 ? `${roughly(p.left)} left` : 'Finishing'}</span>
            <span>{pct(p?.overall)}</span>
          </span>
        </button>
      )}
    </div>
  );
}
