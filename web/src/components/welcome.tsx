// The first screen of an app that has not been told how to heal: what healing does, and whether
// every new solve gets it. It stands in the app's place until answered (`toAsk` in store.ts), so it
// comes up once, for new and updated apps alike.

import { useEffect, useRef, useState } from 'react';
import { saveSettings } from '../actions';
import { Icon } from './bits';

// A T perm, the moves as a fast one may be read live and as they were: null is a missed turn.
const EXAMPLE: [read: string | null, healed: string][] = [
  ['R', 'R'], ['U', 'U'], ["R'", "R'"], [null, "U'"], ["R'", "R'"], ['F', 'F'], ['R', 'R2'],
  ["U'", "U'"], [null, "R'"], ["U'", "U'"], ['R', 'R'], ['U', 'U'], [null, "R'"], ["F'", "F'"],
];

const FACTS: [icon: string, what: string, more: string][] = [
  ['mac', 'Stays on this Mac.', 'Reconstruction runs here, and nothing is sent to a server.'],
  ['clock', 'About 2 minutes a solve, on average.', 'It pauses while you’re solving.'],
  ['sliders', 'Not final.', 'You can change this in Settings at any time.'],
];

function Example() {
  return (
    <div className="welcome-example" role="img"
      aria-label="Example, a T perm: read live, three turns are missing and one is wrong; reconstructed, they are added and corrected">
      <div className="welcome-moves">
        <span className="welcome-row">Read live</span>
        {EXAMPLE.map(([read], i) => <span key={i} className={read ? 'read' : 'missed'}>{read}</span>)}
        <span className="welcome-row">Reconstructed</span>
        {EXAMPLE.map(([read, healed], i) => (
          <span key={i} className={!read ? 'added' : read !== healed ? 'changed' : ''}>{healed}</span>
        ))}
      </div>
      <div className="welcome-key">
        <span className="added">Added</span>
        <span className="changed">Changed</span>
        <span>Example: a T perm</span>
      </div>
    </div>
  );
}

const PICKS: [mode: 'auto' | 'manual', what: string, more: string][] = [
  ['auto', 'Every solve, automatically', 'Each new solve joins the reconstruction queue.'],
  ['manual', 'Only the ones I pick', 'You press Reconstruct on the solves you want.'],
];

export function Welcome() {
  const [mode, setMode] = useState<'auto' | 'manual'>('auto');
  const [saving, setSaving] = useState(false);
  const page = useRef<HTMLElement>(null);
  useEffect(() => page.current?.focus({ preventScroll: true }), []); // Tab starts here
  const save = async (e: React.FormEvent) => {
    e.preventDefault();
    if (saving) return;
    setSaving(true);
    await saveSettings({ heal_mode: mode }); // saved: the app takes this screen's place
    setSaving(false);
  };
  return (
    <main ref={page} className="welcome" tabIndex={-1} aria-labelledby="welcome-title">
      <div className="welcome-body">
        <h1 id="welcome-title">Get back the moves the camera missed</h1>
        <p className="welcome-lead">
          Fast turns can slip past the camera. Reconstruction reads the solve’s video again and tries to find the exact
          moves from scramble to solved.
        </p>
        <Example />
        <h2 id="welcome-question">Which solves should FastQubes reconstruct?</h2>
        <form id="welcome-form" className="welcome-picks" role="radiogroup" aria-labelledby="welcome-question" onSubmit={save}>
          {PICKS.map(([value, what, more]) => (
            <label key={value} className="welcome-pick">
              <input type="radio" name="heal_mode" value={value} checked={mode === value} onChange={() => setMode(value)} />
              <span><b>{what}</b>{more}</span>
            </label>
          ))}
        </form>
        <ul className="welcome-facts">
          {FACTS.map(([icon, what, more]) => (
            <li key={icon}><Icon name={icon} /><span><b>{what}</b> {more}</span></li>
          ))}
        </ul>
        <button type="submit" form="welcome-form" className="btn primary welcome-go" disabled={saving}>Continue</button>
      </div>
    </main>
  );
}
