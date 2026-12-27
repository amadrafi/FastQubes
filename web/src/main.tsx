// The timer's page. The server owns the timer (docs/design/timer-app.md, "Timer rules"); the page
// sends key and mouse presses and draws the snapshots it gets back, running its own clock between.

import { createRoot } from 'react-dom/client';
import { connect, loadSessions, loadSolves, refreshState, route } from './actions';
import { api } from './api';
import './app.css';
import { App } from './components/app';
import { toast } from './components/dialogs';
import { CubeModel, type CubeJson } from './cube3d';
import { listen } from './keys';
import { lightUp } from './light';
import { watchLook } from './look';
import { set } from './store';
import { watchTimeSize } from './time-size';

watchLook();
watchTimeSize();
lightUp(document.getElementById('light') as HTMLCanvasElement);
if (new URLSearchParams(location.search).has('mock')) await import('./mock/mock.js');

createRoot(document.getElementById('root')!).render(<App />);
listen();
route();
api<CubeJson>('GET', '/api/cube').then(
  (json) => set({ cube: new CubeModel(json) }),
  () => toast('Could not load the cube model', 'bad'),
);
await refreshState();
await loadSessions();
await loadSolves();
connect();
