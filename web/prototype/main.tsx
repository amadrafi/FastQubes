// The prototype's page: the shipping page's state, requests and keys (../src) under a new look, on
// the mock's data. See docs/design/ui-refresh.md.

import '../src/mock/mock.js';
import { createRoot } from 'react-dom/client';
import { connect, loadSessions, loadSolves, refreshState, route } from '../src/actions';
import { api } from '../src/api';
import { CubeModel, type CubeJson } from '../src/cube3d';
import { listen } from '../src/keys';
import { set } from '../src/store';
import { App } from './app';
import { sendFrames } from './desk';
import { install } from './fake';
import './style.css';

install();
const cube = new CubeModel(await api<CubeJson>('GET', '/api/cube'));
set({ cube });
await sendFrames(cube).then(() => { window.MLCUBE_MOCK!.camera = '/camera.mjpg'; }, () => {});
createRoot(document.getElementById('root')!).render(<App />);
listen();
route();
await refreshState();
await loadSessions();
await loadSolves();
connect();
