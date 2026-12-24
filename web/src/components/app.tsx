import { useLayoutEffect } from 'react';
import { inFocus, phaseOf, toAsk, useStore } from '../store';
import { AnalyticsPage } from './analytics-page';
import { Dialogs, Toasts } from './dialogs';
import { Rail } from './rail';
import { SolvePage } from './solve-page';
import { TimerView } from './timer-view';
import { Welcome } from './welcome';

export function App() {
  const route = useStore((s) => s.route);
  const cube = useStore((s) => s.cube);
  const lost = useStore((s) => s.lost);
  const ask = useStore(toAsk);
  useBody();
  return (
    <>
      {ask ? <Welcome /> : (
        <div id="app">
          <Rail />
          <main className="main">
            {route.view === 'timer' ? <TimerView />
              : route.view === 'analytics' ? <AnalyticsPage />
                : cube && <SolvePage key={route.id} id={route.id!} />}
          </main>
        </div>
      )}
      {lost && <div className="conn">Reconnecting to the timer…</div>}
      <Dialogs />
      <Toasts />
    </>
  );
}

/** The layouts are chosen by the page's state (app.css, `body[data-phase]`, `.focus`). */
function useBody() {
  const view = useStore((s) => s.route.view);
  const phase = useStore(phaseOf);
  const display = useStore((s) => s.snap?.settings?.solve_display || 'camera');
  const focus = useStore((s) => s.route.view === 'timer' && inFocus(s));
  useLayoutEffect(() => {
    Object.assign(document.body.dataset, { view, phase, display });
    document.body.classList.toggle('focus', focus);
  }, [view, phase, display, focus]);
}
