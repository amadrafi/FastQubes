// The reconstruction of a solve ("healing" in the code: docs/design/healing-v2.md), at the top of
// its page: a call to do it, how far it has got or its place in the queue (from the snapshot), or
// how it ended and on what that rests. It runs when asked for, here or in the list of solves, or
// for every new solve (Settings, Reconstruction).

import { type ReactNode, useState } from 'react';
import { healSolve } from '../actions';
import { clockText, type HealAction, healAction, pct, place, type QueueInfo, queueInfo, roughly, sentence } from '../format';
import { useStore } from '../store';
import type { Detail, Healing, Step } from '../types';
import { Icon, ProgressBar, Ring } from './bits';

/** Disabled once pressed, until the server has answered. */
function ActionButton({ id, does, kind = '' }: { id: string; does: HealAction; kind?: string }) {
  const [asked, setAsked] = useState(false);
  const ask = async () => {
    setAsked(true);
    await healSolve(id, does.action);
    setAsked(false);
  };
  return (
    <button className={`btn ${does.action === 'stop' ? 'ghost' : kind}`} title={does.title} disabled={asked} onClick={ask}>
      {does.action === 'start' && <Icon name={does.icon} />}{does.label}
    </button>
  );
}

function Panel({ state, mark, title, children, facts, action, more }: {
  state: string; mark: ReactNode; title: string; children?: ReactNode; facts?: string; action?: ReactNode; more?: ReactNode;
}) {
  return (
    <section className={`card recon ${state}`} aria-label="Reconstruction">
      <div className="recon-row">
        <span className="recon-mark">{mark}</span>
        <div className="recon-text">
          <h2>{title}</h2>
          {children && <p>{children}</p>}
          {facts && <p className="recon-facts">{facts}</p>}
        </div>
        {action}
      </div>
      {more}
    </section>
  );
}

export function Reconstruction({ detail: d }: { detail: Detail }) {
  const info = useStore((s) => queueInfo(s.snap?.queue, d.id));
  const does = healAction(d, info);
  const button = (kind?: string) => does && <ActionButton key={does.action} id={d.id} does={does} kind={kind} />;
  const healing = d.record?.healing;
  const shown = `Shown meanwhile: ${d.healed ? 'the last reconstruction' : 'the moves as read'}.`;
  if (info?.kind === 'current' && info.progress) return <Progressing detail={d} info={info} shown={shown} stop={button()} />;
  if (info?.kind === 'queued') {
    return (
      <Panel state="busy" mark={<Icon name="clock" size={20} />} action={button()}
        title={info.position === 1 ? 'Next to be reconstructed' : `${place(info.position)} in the reconstruction queue`}>
        {`${info.paused ? 'Waits while you solve' : info.wait > 0 ? `Starts in ${roughly(info.wait)}` : 'Starts now'}. ${shown}`}
      </Panel>
    );
  }
  if (info || d.healing) {
    const reading = (info?.kind === 'current' ? info.stage : d.status) === 'reading';
    return (
      <Panel state="busy" mark={<Ring size={20} />} action={button()} title={reading ? 'Reading the video again…' : 'Reconstructing the moves…'}>
        {shown}
      </Panel>
    );
  }
  if (healing) return <Outcome detail={d} healing={healing} button={button} />;
  if (!does) {
    return <Panel state="off" mark={<Icon name="cube" size={20} />} title="Not reconstructed">{d.heal_why_not ? `It cannot be: ${d.heal_why_not}.` : ''}</Panel>;
  }
  const how = `${d.video ? 'Reads the video again' : 'Goes over the live reading again'} and finds the moves the camera missed. Takes about 2 minutes, and waits while you solve.`;
  return d.outcome?.solved ? ( // read right as it is: nothing to press for
    <Panel state="off" mark={<Icon name="cube" size={20} />} title="The moves already reach solved" action={button()}>
      Reconstructing checks them against the colours the camera saw.
    </Panel>
  ) : (
    <Panel state="todo" mark={<Icon name="cube" size={20} />} title="Reconstruct this solve" action={button('primary')}>{how}</Panel>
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
const ENDS: Record<string, [mark: string, title: string]> = {
  verified: ['verified', 'Reconstructed and verified'],
  unsure: ['unsure', 'Reconstructed, not verified'],
  failed: ['warn', 'Could not be reconstructed'],
};

/** How it ended and why to believe it, with Retry where that can help. */
function Outcome({ detail: d, healing: h, button }: { detail: Detail; healing: Healing; button: (kind?: string) => ReactNode }) {
  const [mark, title] = ENDS[h.status || ''] || (d.healed ? ['cube', 'Reconstructed'] : ['warn', 'Not reconstructed']);
  const said = h.note ? `${h.note.charAt(0).toUpperCase()}${h.note.slice(1)}. ` : '';
  const moves = h.status === 'unsure' && !d.healed ? 'The moves as read are shown.' : '';
  const facts = [h.source && SOURCES[h.source] ? `from ${SOURCES[h.source]}` : ''];
  for (const [key, say] of CHECKS) {
    const n = h.verification?.[key];
    if (typeof n === 'number') facts.push(say(n));
  }
  facts.push(h.read_error || '', (h.models || '').replace(/\bheal (?=\d)/, 'reconstruction '));
  if (d.heal_stale) facts.push('made with older models');
  if (h.retried) facts.push('retried with other settings too');
  return (
    <Panel state={h.status || (d.healed ? 'unsure' : 'failed')} mark={<Icon name={mark} size={20} />} title={title}
      facts={facts.filter(Boolean).join(' · ')} action={button(h.status === 'failed' ? 'primary' : '')}>
      {said + moves}
    </Panel>
  );
}

const STEPS: [Step, string][] = [['reading', 'Read video'], ['healing', 'Reconstruct'], ['verifying', 'Verify']];

/** The solve being worked on: its steps side by side, the one under way with its own bar and text,
 * the finished ones ticked; the time spent and a rough time left. */
function Progressing({ detail: d, info, shown, stop }: {
  detail: Detail; info: Extract<QueueInfo, { kind: 'current' }>; shown: string; stop: ReactNode;
}) {
  const p = info.progress!;
  const at = STEPS.findIndex(([k]) => k === p.step);
  const time = info.paused ? 'Paused while you solve' : p.left > 0 ? `${roughly(p.left)} left` : 'Finishing';
  const steps = STEPS.map(([key, name], i) => {
    const skipped = key === 'reading' && !(p.stages || []).includes('reading');
    const state = skipped ? 'skip' : i < at ? 'done' : i === at ? 'now' : 'todo';
    const detail = skipped
      ? d.video ? 'read before with these models' : 'no video: the live reading is used'
      : state !== 'now' ? '' : info.paused ? 'paused while you solve' : p.text === 'verifying' ? 'weighing the other explanations' : p.text || '';
    return (
      <li key={key} className={state}>
        <span className="recon-step">
          {{ done: <Icon name="check" size={13} />, now: <Ring fraction={p.fraction} />, skip: <span>–</span>, todo: <i /> }[state]}
          <b>{name}</b>
          <span className="recon-pct">{{ now: pct(p.fraction), done: 'done', skip: 'skipped', todo: '' }[state]}</span>
        </span>
        <ProgressBar fraction={{ done: 1, now: p.fraction, skip: 0, todo: 0 }[state]} className={info.paused ? 'paused' : ''} />
        <span className="recon-detail" title={detail}>{detail}</span>
      </li>
    );
  });
  return (
    <Panel state={`busy ${info.paused ? 'paused' : ''}`} mark={<Ring fraction={p.overall} size={20} />} title={`Reconstructing this solve · ${pct(p.overall)}`}
      action={stop} more={<ol className="recon-steps">{steps}</ol>}>
      {`${sentence(time)} · ${clockText(p.elapsed)} so far. ${shown}`}
    </Panel>
  );
}
