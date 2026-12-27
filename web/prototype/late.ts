// The stopped time is on screen before anything else moves: what comes back after a solve waits two
// frames, so that its work is never in the way of the frame that shows the time.

import { useEffect, useState } from 'react';
import { inFocus, useStore } from '../src/store';

/** `inFocus`, true at once and false two frames late. */
export function useLateFocus(): boolean {
  const now = useStore((s) => s.route.view === 'timer' && inFocus(s));
  const [late, setLate] = useState(now);
  useEffect(() => {
    if (now) return setLate(true);
    let raf = requestAnimationFrame(() => { raf = requestAnimationFrame(() => setLate(false)); });
    return () => cancelAnimationFrame(raf);
  }, [now]);
  return now || late;
}
