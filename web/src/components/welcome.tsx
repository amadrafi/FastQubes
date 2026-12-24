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
  ['mac', 'Stays on this Mac.', 'Healing runs here, and nothing is sent to a server.'],
  ['clock', 'About 2 minutes a solve, on average.', 'It pauses while you’re solving.'],
  ['sliders', 'Not final.', 'You can change this in Settings at any time.'],
];

function Example() {
  return (
    <div className="welcome-example" role="img"
      aria-label="Example, a T perm: read live, three turns are missing and one is wrong; healed, they are added and corrected">
      <div className="welcome-moves">
        <span className="welcome-row">Read live</span>
        {EXAMPLE.map(([read], i) => <span key={i} className={read ? 'read' : 'missed'}>{read}</span>)}
        <span className="welcome-row">Healed</span>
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

export function Welcome() {
  const [saving, setSaving] = useState(false);
  const page = useRef<HTMLElement>(null);
  useEffect(() => page.current?.focus({ preventScroll: true }), []); // Tab starts here
  const pick = async (heal_mode: 'auto' | 'manual') => {
    setSaving(true);
    await saveSettings({ heal_mode }); // saved: the app takes this screen's place
    setSaving(false);
  };
  return (
    <main ref={page} className="welcome" tabIndex={-1} aria-labelledby="welcome-title">
      <div className="welcome-body">
        <h1 id="welcome-title">Get back the moves the camera missed</h1>
        <p className="welcome-lead">
          Fast turns can slip past the camera. Healing reads the solve’s video again and tries to find the exact moves
          from scramble to solved.
        </p>
        <Example />
        <h2 id="welcome-question">Which solves should FastQubes heal?</h2>
        <div className="welcome-picks" role="group" aria-labelledby="welcome-question">
          <button type="button" className="welcome-pick primary" disabled={saving} onClick={() => pick('auto')}>
            <b>Every solve, automatically</b>
            <span>Each new solve joins the healing queue.</span>
          </button>
          <button type="button" className="welcome-pick" disabled={saving} onClick={() => pick('manual')}>
            <b>Only the ones I pick</b>
            <span>Press Heal on a solve when you want its exact moves.</span>
          </button>
        </div>
        <ul className="welcome-facts">
          {FACTS.map(([icon, what, more]) => (
            <li key={icon}><Icon name={icon} /><span><b>{what}</b> {more}</span></li>
          ))}
        </ul>
      </div>
    </main>
  );
}
