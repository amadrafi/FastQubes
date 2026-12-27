// The reconstruction on the solve page: an offer, one bar while it works, and its result. A result is
// "Reconstructed", with the moments worth a look if there are any: the person checks those against the
// video. What the engine calls verified or unsure is its own business and is not shown.

import { type ReactNode, useEffect, useState } from 'react';
import { healSolve } from '../src/actions';
import { Icon } from '../src/components/bits';
import { type HealAction, healAction, pct, place, type QueueInfo, queueInfo, roughly, sentence } from '../src/format';
import { useStore } from '../src/store';
import type { Step } from '../src/types';
import { type Moment, momentsOf, setMark, useMarks } from './marks';
import type { Player } from './playback/player';
import type { FilmedDetail, SolveModel } from './playback/solve-model';
import { css } from './ui';

export function Reconstruction({ detail: d, player, model, check, setCheck }: {
  detail: FilmedDetail; player: Player; model: SolveModel; check: number | null; setCheck: (at: number | null) => void;
}) {
  const info = useStore((s) => queueInfo(s.snap?.queue, d.id));
  const moments = momentsOf(d, useMarks());
  const does = healAction(d as never, info);
  const status = d.record?.healing?.status;
  const checking = check !== null && moments[check];
  const kind = info?.kind === 'current' || (!info && d.healing) ? 'busy' : info ? 'queued' : checking ? 'checking'
    : status && !kept(d) ? 'failed' : status ? 'done' : does ? 'todo' : 'off';
  const act = does && kind !== 'checking' && <Action key={does.label} id={d.id} does={does} main={kind === 'todo' || kind === 'failed'} />;
  const wrong = kind === 'done' && moments.some((m) => m.mark === 'wrong');
  let body: ReactNode;
  if (info?.kind === 'current' && info.progress) body = <><Working info={info} />{act}</>;
  else if (kind === 'busy') body = <><Line icon="cube" title="Starting" />{act}</>;
  else if (info?.kind === 'queued') {
    body = <><Line icon="clock" title={info.position === 1 ? 'Next to be reconstructed' : `${sentence(place(info.position))} in the queue`}>{info.paused ? 'Waits while you solve.' : info.wait > 0 ? `Starts in ${roughly(info.wait)}.` : 'Starts now.'}</Line>{act}</>;
  } else if (checking) body = <Checking moment={checking} at={check} of={moments.length} model={model} player={player} go={setCheck} moments={moments} />;
  else if (kind === 'done') body = <Done d={d} moments={moments} act={act} start={() => setCheck(Math.max(0, moments.findIndex((m) => !m.mark)))} />;
  else if (kind === 'failed') body = <><Line icon="warn" title="Could not be reconstructed">No clear answer was found, so these are the moves as read. Retry tries other settings.</Line>{act}</>;
  else if (kind === 'todo') body = <><Line icon="cube" title="Find the moves the camera missed">Takes about 2 minutes, and waits while you solve. Until then these are the moves as read.</Line>{act}</>;
  else body = <Line icon="cube" title="Not reconstructed">{d.heal_why_not ? `It cannot be: ${d.heal_why_not}.` : ''}</Line>;
  return (
    <section className={`glass panel recon ${kind} ${wrong ? 'marked' : ''}`} aria-label="Reconstruction">
      <div key={kind} className="recon-body">{body}</div>
    </section>
  );
}

/** Whether there is an answer to show: one that was found and taken, or moves read right as they were. */
const kept = (d: FilmedDetail) => d.record?.healing?.status !== 'failed' && (d.healed || !!d.outcome?.solved);

function Action({ id, does, main }: { id: string; does: HealAction; main: boolean }) {
  const [asked, setAsked] = useState(false);
  return (
    <button className={`btn recon-act ${main ? 'primary' : 'ghost'}`} title={does.title.replace(/: keeps a verified one.*/, '')} disabled={asked} onClick={async () => {
      setAsked(true);
      await healSolve(id, does.action);
      setAsked(false);
    }}>{does.action === 'start' && <Icon name={does.icon} />}{does.label === 'Retry' && !main ? 'Reconstruct again' : does.label}</button>
  );
}

const Line = ({ icon, title, children }: { icon: string; title: string; children?: ReactNode }) => (
  <div className="recon-line">
    <span className="recon-mark"><Icon name={icon} size={22} /></span>
    <div><h2>{title}</h2>{children && <p>{children}</p>}</div>
  </div>
);

// ---- under way: one bar, three steps, never back ------------------------------------------------------

export const STEPS: [Step, string, string][] = [
  ['reading', 'Read the video', 'Reading the video'], ['healing', 'Work out the moves', 'Working out the moves'], ['verifying', 'Check', 'Checking the moves'],
];

function Working({ info }: { info: Extract<QueueInfo, { kind: 'current' }> }) {
  const p = info.progress!;
  const at = STEPS.findIndex(([k]) => k === p.step);
  return (
    <div className={`work ${info.paused ? 'paused' : ''}`}>
      <div className="work-head"><h2>{STEPS[at][2]}</h2><b>{pct(p.overall)}</b></div>
      <div className="work-bar" role="progressbar" aria-label="Reconstruction" aria-valuemin={0} aria-valuemax={100} aria-valuenow={Math.floor(p.overall * 100)}>
        <i style={css({ '--f': p.overall })} />
      </div>
      <ol>
        {STEPS.map(([k, name], i) => <li key={k} className={i < at ? 'past' : i === at ? 'now' : ''}>{i < at && <Icon name="check" size={12} />}{name}</li>)}
      </ol>
      <p>{info.paused ? 'Paused while you solve.' : p.left > 0 ? `${sentence(roughly(p.left))} left. You can go on solving.` : 'Finishing.'}</p>
    </div>
  );
}

// ---- done, and checking it ------------------------------------------------------------------------------

function Done({ d, moments, act, start }: { d: FilmedDetail; moments: Moment[]; act: ReactNode; start: () => void }) {
  const open = moments.filter((m) => !m.mark).length, wrong = moments.filter((m) => m.mark === 'wrong').length;
  const fixes = (d.changes || []).filter((c) => c.kind !== 'kept').length;
  const found = fixes ? `${fixes} ${fixes === 1 ? 'move' : 'moves'} found or corrected.` : 'The moves as read were right.';
  if (open) {
    return (
      <>
        <Line icon="verified" title="Reconstructed">{found} {open === 1 ? 'One moment' : `${open} moments`} could also be something else: compare {open === 1 ? 'it' : 'them'} with the video if the exact moves matter.</Line>
        <div className="recon-acts"><button className="btn primary" onClick={start}><Icon name="play" size={13} />Check {open === 1 ? 'it' : `${open} moments`}</button>{act}</div>
      </>
    );
  }
  if (!moments.length) return <><Line icon="verified" title="Reconstructed">{found}</Line>{act}</>;
  return (
    <>
      <Line icon={wrong ? 'warn' : 'verified'} title={wrong ? `Reconstructed, ${wrong} ${wrong === 1 ? 'moment' : 'moments'} wrong` : 'Reconstructed and checked by you'}>
        {wrong ? 'The moves you marked are underlined below.' : `${found} You compared the rest with the video.`}
      </Line>
      <div className="recon-acts"><button className="btn" onClick={start}>Check again</button>{wrong > 0 && act}</div>
    </>
  );
}

const AROUND = 0.5; // seconds shown before and after a moment
const SLOW = 0.5;

/** One moment, over and over at half speed, with the moves it is said to be. */
function Checking({ moment: m, moments, at, of, model, player, go }: {
  moment: Moment; moments: Moment[]; at: number; of: number; model: SolveModel; player: Player; go: (at: number | null) => void;
}) {
  useEffect(() => {
    const before = player.view.rate;
    player.setRate(SLOW);
    player.seek(m.from - AROUND);
    player.setPlaying(true);
    const stop = player.onDraw((t) => t > m.to + AROUND && queueMicrotask(() => player.seek(m.from - AROUND)));
    return () => {
      stop();
      player.setPlaying(false);
      player.setRate(before);
    };
  }, [player, m.from, m.to]);
  const say = (mark: 'right' | 'wrong') => {
    setMark(m.key, mark);
    const next = moments.findIndex((x, i) => i > at && !x.mark);
    go(next >= 0 ? next : null);
  };
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => { // before the page's own keys (src/keys.ts)
      if (e.metaKey || e.ctrlKey || e.altKey) return;
      const does: Record<string, () => void> = {
        y: () => say('right'), n: () => say('wrong'), Escape: () => go(null),
        ArrowRight: () => go(Math.min(of - 1, at + 1)), ArrowLeft: () => go(Math.max(0, at - 1)),
      };
      const run = does[e.key.length === 1 ? e.key.toLowerCase() : e.key];
      if (!run) return;
      e.preventDefault();
      e.stopPropagation();
      run();
    };
    window.addEventListener('keydown', onKey, true);
    return () => window.removeEventListener('keydown', onKey, true);
  });
  const stage = model.stages?.[model.stageOf(m.first)]?.name;
  return (
    <div className="check" key={m.key}>
      <div className="work-head"><h2>Is this what you did?</h2><span>{at + 1} of {of}</span></div>
      <div className="check-moves">
        {model.moves.slice(Math.max(0, m.first - 2), m.last + 3).map((x, i) => {
          const k = Math.max(0, m.first - 2) + i;
          return <span key={k} className={k >= m.first && k <= m.last ? 'ask' : ''}>{x.move}</span>;
        })}
      </div>
      <p>{stage ? `In ${stage}, ` : ''}{m.from.toFixed(1)} s into the solve. It repeats at half speed.</p>
      <div className="recon-acts">
        <button className="btn primary" onClick={() => say('right')}>Yes <kbd>Y</kbd></button>
        <button className="btn" onClick={() => say('wrong')}>No <kbd>N</kbd></button>
        <button className="btn ghost" onClick={() => go(null)}>Stop checking</button>
      </div>
    </div>
  );
}
