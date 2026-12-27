// The prototype's own panel, not part of the design: brings up the moments worth looking at, and
// measures frames.

import { useEffect, useRef, useState, useSyncExternalStore } from 'react';
import { healSolve, send, setPenalty } from '../src/actions';
import { get, useStore, phaseOf } from '../src/store';
import { demo, type Ending } from './fake';
import { getLook, NATIVE, setLook, subscribe } from './look';
import { Segmented } from './ui';

const wait = (ms: number) => new Promise((done) => setTimeout(done, ms));

/** A whole solve without the space bar. */
export async function solve(seconds: number) {
  if (get().snap?.settings?.inspection) {
    send('press');
    await wait(80);
    send('release');
    await wait(1500);
  }
  send('press');
  await wait((get().snap?.settings?.hold_time ?? 0.3) * 1000 + 250);
  send('release');
  await wait(seconds * 1000);
  if (phaseOf(get()) !== 'running') return;
  send('press');
  await wait(60);
  send('release');
}

export function Demo() {
  const [open, setOpen] = useState(false);
  const [frames, setFrames] = useState(new URLSearchParams(location.search).has('frames'));
  const [ends, setEnds] = useState(demo.ends);
  const look = useSyncExternalStore(subscribe, getLook);
  const last = useStore((s) => (s.route.id || s.snap?.last_solve || s.solves[0]?.id));
  const timer = useStore((s) => s.route.view === 'timer');
  return (
    <div className="demo" data-open={open || undefined}>
      {frames && <Frames />}
      <button className="demo-tab" aria-expanded={open} onClick={() => setOpen(!open)}>Prototype</button>
      {open && (
        <div className="demo-body">
          <div className="demo-row"><span>Try</span>
            <button disabled={!timer} onClick={() => void solve(3.4)}>New best</button>
            <button disabled={!timer} onClick={() => void solve(8)}>Solve</button>
            <button disabled={!last} onClick={() => void setPenalty(last!, '+2')}>+2</button>
            <button disabled={!last} onClick={() => void setPenalty(last!, 'DNF')}>DNF</button>
            <button disabled={!last} onClick={() => void healSolve(last!, 'start')}>Reconstruct</button>
          </div>
          <div className="demo-row"><span>Ends</span>
            <Segmented<Ending> label="How reconstructions end" value={ends} onPick={(v) => setEnds((demo.ends = v))} options={[['sure', 'All clear'], ['doubts', 'To check'], ['failed', 'Failed']]} />
          </div>
          <div className="demo-row"><span>Theme</span>
            <Segmented label="Theme" value={look.theme} onPick={(theme) => setLook({ theme })} options={[['system', 'System'], ['light', 'Light'], ['dark', 'Dark']]} />
          </div>
          <div className="demo-row"><span>Glass</span>
            <Segmented label="Glass" value={look.glass} onPick={(glass) => setLook({ glass })} options={[['auto', NATIVE ? 'Apple' : 'Auto'], ['css', 'CSS'], ['solid', 'Solid']]} />
          </div>
          <div className="demo-row"><span>Motion</span>
            <Segmented label="Motion" value={look.motion} onPick={(motion) => setLook({ motion })} options={[['system', 'System'], ['reduced', 'Reduced']]} />
          </div>
          <div className="demo-row"><span>Frames</span><button onClick={() => setFrames(!frames)}>{frames ? 'Hide' : 'Show'} the frame rate</button></div>
        </div>
      )}
    </div>
  );
}

function Frames() {
  const out = useRef<HTMLSpanElement>(null);
  useEffect(() => {
    let raf = 0, last = 0, n = 0, worst = 0, since = 0;
    const tick = (now: number) => {
      raf = requestAnimationFrame(tick);
      if (last) {
        n++;
        worst = Math.max(worst, now - last);
      } else since = now;
      last = now;
      if (now - since < 500) return;
      out.current!.textContent = `${Math.round((n * 1000) / (now - since))} fps, slowest ${worst.toFixed(0)} ms`;
      [n, worst, since] = [0, 0, now];
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, []);
  return <span ref={out} className="demo-frames" />;
}
