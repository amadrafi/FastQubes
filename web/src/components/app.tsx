// The page's frame: the light, the rail, and the screens with the way between them.

import { useEffect, useLayoutEffect, useRef, useState } from 'react';
import { flushSync } from 'react-dom';
import { api } from '../api';
import { isIdle, get, phaseOf, type State, toAsk, useStore } from '../store';
import type { Detail } from '../types';
import { Welcome } from './welcome';
import { AnalyticsPage } from './analytics-page';
import { Dialogs, Toasts } from './dialogs';
import { shine } from '../light';
import { applyLook, reduced } from '../look';
import { useLateFocus } from '../late';
import { useBest, useMoments } from '../moments';
import { Rail } from './rail';
import { SolvePage } from './solve-page';
import { loadAnalytics } from './stages';
import { TimerView } from './timer-view';
import { Tips } from './ui';

export function App() {
  const ask = useStore(toAsk);
  const lost = useStore((s) => s.lost);
  useBody();
  useLook();
  useMoments();
  return (
    <Tips delay={500}>
      <Light />
      {ask ? <Welcome /> : <Screens />}
      {lost && <div className="conn glass">Reconnecting to the timer…</div>}
      <Dialogs />
      <Toasts />
    </Tips>
  );
}

function useLook() {
  const look = useStore(({ snap }) => {
    const { theme = 'system', glass = true, reduce_motion = false } = snap?.settings || {};
    return { theme, glass, reduce_motion };
  });
  useLayoutEffect(() => applyLook(look), [look]);
}

/** The layouts are chosen by the page's state (app.css, `body[data-phase]`, `.focus`). */
function useBody() {
  const phase = useStore(phaseOf);
  const display = useStore((s) => s.snap?.settings?.solve_display || 'camera');
  const hold = useStore((s) => s.snap?.settings?.hold_time ?? 0.3);
  const focus = useLateFocus();
  useLayoutEffect(() => {
    Object.assign(document.body.dataset, { phase, display });
    document.body.classList.toggle('focus', focus);
    document.body.style.setProperty('--hold', `${hold}s`);
  }, [phase, display, focus, hold]);
}

// ---- the light -------------------------------------------------------------------------------------

/** Red while holding, green when ready, a yellow wave for a new best; else the scramble's top face.
 * The solve page lights itself, from the cube it replays. */
function Light() {
  const phase = useStore(phaseOf);
  const face = useStore((s) => s.snap?.scramble?.state?.slice(0, 9));
  const timer = useStore((s) => s.route.view !== 'solve');
  const best = useBest();
  useEffect(() => {
    if (!timer || !face) return;
    if (phase === 'holding') return shine('RRRRRRRRR', { ms: 90 });
    if (phase === 'ready') return shine('FFFFFFFFF', { ms: 60 });
    if (phase === 'running') return; // it goes out by itself (app.css); nothing is painted
    if (!best) return shine(face, { ms: 420, wave: 50 });
    shine('DDDDDDDDD', { ms: 260, wave: 90 });
    const back = setTimeout(() => shine(face, { ms: 700, wave: 90 }), 2600);
    return () => clearTimeout(back);
  }, [timer, phase, face, best]);
  return null;
}

// ---- the screens -----------------------------------------------------------------------------------

type Route = State['route'];
const details = new Map<string, Detail>(); // read before their page opens, so that it opens whole

/** Follows the route. The next screen is made ready first, then the browser moves from one to the
 * other (View Transitions), the solve's time travelling along. Never while the timer is in use. */
function Screens() {
  const route = useStore((s) => s.route);
  const cube = useStore((s) => s.cube);
  const [shown, setShown] = useState<Route>(route);
  const wanted = useRef(route);
  const from = useRef(route);
  useEffect(() => {
    if (wanted.current === route) return;
    wanted.current = route;
    document.body.classList.remove('rail-shown'); // small windows: it opened over the page
    void (async () => {
      if (route.id) {
        const got = await api<Detail>('GET', `/api/solves/${route.id}`).catch(() => null);
        if (got) details.set(route.id, got);
      } else if (route.view === 'analytics') await loadAnalytics().catch(() => {});
      if (wanted.current !== route) return;
      const before = from.current;
      from.current = route;
      const change = () => flushSync(() => setShown(route));
      if (!document.startViewTransition || reduced() || !isIdle(get())) return change();
      const travels = before.view !== route.view ? (route.id || before.id) : null;
      const old = travels ? timeOf(travels, before) : null;
      old?.style.setProperty('view-transition-name', 'solve-time');
      document.documentElement.dataset.way = before.view === route.view ? (isNewer(route, before) ? 'up' : 'down') : route.view === 'timer' ? 'back' : 'in';
      const moving = document.startViewTransition(() => {
        change();
        old?.style.removeProperty('view-transition-name');
        const now = travels ? timeOf(travels, route) : null;
        now?.style.setProperty('view-transition-name', 'solve-time');
        now?.setAttribute('data-moving', '');
      });
      const skip = () => moving.skipTransition(); // the timer goes first
      addEventListener('keydown', skip, { once: true });
      await moving.finished.catch(() => {});
      removeEventListener('keydown', skip);
      const now = document.querySelector<HTMLElement>('[data-moving]');
      now?.style.removeProperty('view-transition-name');
      now?.removeAttribute('data-moving');
    })();
  }, [route]);
  return (
    <div id="app" data-view={shown.view} onPointerDown={(e) => {
      if (e.target instanceof Element && !e.target.closest('.rail, .rail-open')) document.body.classList.remove('rail-shown');
    }}>
      <Rail shown={shown} />
      <main className="main">
        {shown.view === 'timer' ? <TimerView />
          : shown.view === 'solve' ? cube && <SolvePage key={shown.id} id={shown.id!} first={details.get(shown.id!) || null} />
            : <AnalyticsPage />}
      </main>
    </div>
  );
}

/** Where a solve's time is written on a screen: the page's title, the big timer, or its row. */
function timeOf(id: string, on: Route): HTMLElement | null {
  if (on.view === 'solve') return document.querySelector('.sp-time');
  const big = get().snap?.last_solve === id && phaseOf(get()) === 'stopped' ? document.querySelector<HTMLElement>('.time') : null;
  return big || document.querySelector(`[data-time="${CSS.escape(id)}"]`);
}

function isNewer(a: Route, b: Route) {
  const at = (r: Route) => get().solves.findIndex((s) => s.id === r.id);
  return at(a) < at(b);
}
