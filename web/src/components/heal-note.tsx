// What healing says of a solve: how far it has got or its place in the queue (from the snapshot),
// else verified, unsure or failed, and on what it rests; with the button that starts, retries or
// stops it (healing runs when asked for, or for every new solve: Settings, Healing).

import { type ReactNode, useState } from 'react';
import { healSolve } from '../actions';
import { clockText, HEAL_STATES, pct, place, type QueueInfo, roughly, startsIn, STEP_LABEL } from '../format';
import type { Detail, Healing, Step } from '../types';
import { Icon, ProgressBar, Ring } from './bits';

/** Disabled once pressed, until the server has answered. */
function HealButton({ id, action, title, kind = '', children }: {
  id: string; action: 'start' | 'stop'; title: string; kind?: string; children: ReactNode;
}) {
  const [asked, setAsked] = useState(false);
  const ask = async () => {
    setAsked(true);
    await healSolve(id, action);
    setAsked(false);
  };
  return <button className={`btn small ${kind}`} title={title} disabled={asked} onClick={ask}>{children}</button>;
}

export function HealBadge({ detail: d, info }: { detail: Detail; info: QueueInfo | null }) {
  if (info?.kind === 'current') {
    const p = info.progress;
    const title = info.paused ? 'Healing pauses while you solve' : p?.text || HEAL_STATES.healing.title;
    const what = p ? `${STEP_LABEL[p.step] || 'Healing'} · ${pct(p.overall)}` : info.stage ? STEP_LABEL[info.stage] : 'Healing';
    return <span className="heal-badge busy" title={title}><Ring fraction={p?.overall} size={12} />{what}</span>;
  }
  if (info) return <span className="heal-badge queued" title={HEAL_STATES.queued.title}><Icon name="clock" size={14} />Queued · {place(info.position)}</span>;
  const state = d.status && HEAL_STATES[d.status];
  if (!state) return null;
  return (
    <span className={`heal-badge ${d.status}`} title={state.title}>
      {state.icon ? <Icon name={state.icon} size={14} /> : <Ring size={12} />}{state.label}
    </span>
  );
}

export function HealNote({ detail: d, info }: { detail: Detail; info: QueueInfo | null }) {
  const healing = d.record?.healing;
  const shown = `Shown meanwhile: ${d.healed ? 'the healed moves' : 'the moves as read'}${healing?.status ? ` (last healing: ${healing.status})` : ''}.`;
  const stop = <HealButton id={d.id} action="stop" kind="ghost" title="Stop healing this solve: what it found so far is dropped">Stop</HealButton>;
  if (info?.kind === 'current') {
    if (info.progress) return <Progressing detail={d} info={info} shown={shown} stop={stop} />;
    const what = info.stage === 'reading' ? 'Reading the solve again from its video…' : 'Healing the tracked moves…';
    return <div className="heal-note"><Ring size={14} />{`${what} ${shown}`}{stop}</div>;
  }
  if (info) {
    return (
      <div className="heal-live queued">
        <div className="heal-live-head">
          <Icon name="clock" size={14} />
          <span className="heal-live-title">{info.position === 1 ? 'Next' : place(info.position)} in the healing queue</span>
          <HealButton id={d.id} action="stop" kind="ghost" title="Take this solve out of the healing queue">Cancel</HealButton>
          <span className="heal-live-time">{startsIn(info)}</span>
        </div>
        <p className="heal-live-note">Solves are read again and healed one at a time, and healing pauses while you solve. {shown}</p>
      </div>
    );
  }
  const waiting: Partial<Record<string, string>> = {
    queued: 'Waiting in the healing queue…', reading: 'Reading the solve again from its video…', healing: 'Healing the tracked moves…',
  };
  if (d.healing || waiting[d.status || '']) {
    return <div className="heal-note"><Icon name="clock" size={14} />{`${waiting[d.status || ''] || waiting.healing} ${shown}`}{stop}</div>;
  }
  if (healing) return <Outcome detail={d} healing={healing} />;
  if (!d.can_heal) return <div className="heal-note">{d.heal_why_not ? `Not healed: ${d.heal_why_not}.` : 'Not healed.'}</div>;
  return (
    <div className="heal-ask">
      <div className="heal-ask-text">
        <span>Not healed.</span>
        <span className="heal-facts">Healing reads the solve again and corrects its moves, one solve at a time, paused while you solve.</span>
      </div>
      <HealButton id={d.id} action="start" kind="primary" title="Read this solve again and heal its moves">Heal</HealButton>
    </div>
  );
}

const plural = (n: number, what: string) => `${n} ${what}${n === 1 ? '' : 's'}`;
const CHECKS: [string, (n: number) => string][] = [
  ['checkpoints', (n) => plural(n, 'checkpoint')],
  ['stickers', (n) => `${n} stickers checked`],
  ['contradictions', (n) => plural(n, 'contradiction')],
  ['margin', (n) => `${n >= 999 ? 'no' : n.toFixed(1)} nats over the next best`],
];
const SOURCES: Record<string, string> = { video: 'the video, read again', live: 'the live reading', moves: 'the moves as read alone' };

/** How a healing ended and why to believe it, with Retry or Heal again where that can help. */
function Outcome({ detail: d, healing: h }: { detail: Detail; healing: Healing }) {
  const note = h.note ? `: ${h.note}` : '';
  const text = {
    verified: `Verified${note}.`,
    unsure: `Healed but not verified${note}. ${d.healed ? 'The healed moves are shown.' : 'The moves as read are shown.'}`,
    failed: `Not healed${note}.`,
  }[h.status as string] || `${d.healed ? 'Healed' : 'Not healed'}${note}.`;
  const facts = [h.source && SOURCES[h.source] ? `from ${SOURCES[h.source]}` : ''];
  for (const [key, say] of CHECKS) {
    const n = h.verification?.[key];
    if (typeof n === 'number') facts.push(say(n));
  }
  facts.push(h.read_error || '', h.models || '');
  let action = null;
  const start = (label: string, title: string) => <HealButton id={d.id} action="start" title={title}>{label}</HealButton>;
  if (d.can_heal && h.status === 'failed') {
    action = start('Retry', h.retried
      ? 'Heal again: the usual healing, then the other settings once more'
      : 'Heal again: the usual healing, then from the live reading and with healing 4.0’s assumptions; takes longer');
    facts.push(h.retried ? 'retried with other settings too' : 'Retry also tries other settings');
  } else if (d.can_heal && d.heal_stale) {
    action = start('Heal again', 'Healed with other models than the current ones: heal it with these');
    facts.push('healed with older models');
  } else if (d.can_heal && h.status === 'unsure') {
    action = start('Retry', 'Look for a surer healing: tries the other settings too and keeps a verified result, else the surest; takes longer');
    facts.push(h.retried ? 'retried with other settings too' : 'Retry looks for a surer healing');
  }
  const said = facts.filter(Boolean).join(' · ');
  const body = <><span>{text}</span>{said && <span className="heal-facts">{said}</span>}</>;
  const cls = `${h.status || ''} ${d.healed ? 'kept' : ''}`;
  if (!action) return <div className={`heal-note ${cls}`}>{body}</div>;
  return <div className={`heal-ask ${cls}`}><div className="heal-ask-text">{body}</div>{action}</div>;
}

const STEPS: [Step, string][] = [['reading', 'Read video'], ['healing', 'Heal'], ['verifying', 'Verify']];

/** The solve being worked on: its steps, the one under way with its own bar and text, the finished
 * ones ticked; the time spent and a rough time left. */
function Progressing({ detail: d, info, shown, stop }: {
  detail: Detail; info: Extract<QueueInfo, { kind: 'current' }>; shown: string; stop: ReactNode;
}) {
  const p = info.progress!;
  const at = STEPS.findIndex(([k]) => k === p.step);
  const time = info.paused ? 'Paused while you solve' : p.left > 0 ? `${roughly(p.left)} left` : 'Finishing';
  return (
    <div className={`heal-live ${info.paused ? 'paused' : ''}`}>
      <div className="heal-live-head">
        <Ring fraction={p.overall} size={14} />
        <span className="heal-live-title">Healing this solve · {pct(p.overall)}</span>
        {stop}
        <span className="heal-live-time">{time} · {clockText(p.elapsed)} so far</span>
      </div>
      <div className="heal-steps">
        {STEPS.map(([key, name], i) => {
          const skipped = key === 'reading' && !(p.stages || []).includes('reading');
          const state = skipped ? 'skip' : i < at ? 'done' : i === at ? 'now' : 'todo';
          const detail = skipped
            ? d.video ? 'read before with these models' : 'no video: healed from the live reading'
            : state !== 'now' ? '' : info.paused ? 'paused while you solve' : p.text === 'verifying' ? 'weighing the other explanations' : p.text || '';
          return [
            <span key={key} className={`heal-step-mark ${state}`}>
              {{ done: <Icon name="check" size={13} />, now: <Ring fraction={p.fraction} />, skip: <span className="heal-step-dash">–</span>, todo: <span className="heal-step-dot" /> }[state]}
            </span>,
            <span key={`${key} name`} className={`heal-step-name ${state}`}>{name}</span>,
            <span key={`${key} pct`} className={`heal-step-pct ${state}`}>{{ now: pct(p.fraction), done: 'done', skip: 'skipped', todo: '' }[state]}</span>,
            state === 'now' && <ProgressBar key={`${key} bar`} fraction={p.fraction} className={`heal-step-bar ${info.paused ? 'paused' : ''}`} />,
            detail && <span key={`${key} detail`} className={`heal-step-detail ${state}`} title={detail}>{detail}</span>,
          ];
        })}
      </div>
      <p className="heal-live-note">{shown}</p>
    </div>
  );
}
