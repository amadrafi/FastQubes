// What the page asks of the server, and keeping the state in step with it.

import { api, type ApiError } from './api';
import { syncClocks } from './clock';
import { confirmDialog, promptDialog, toast } from './components/dialogs';
import { fmtResult, sentence } from './format';
import { get, neighbours, session, sessionId, set, phaseOf } from './store';
import type { Detail, Mark, Penalty, Session, Settings, Snapshot, Stats, Summary } from './types';

// ---- live updates -------------------------------------------------------------------------------

const seenErrors = new Set<string>();

export function onSnapshot(snap: Snapshot) {
  const before = get().snap;
  syncClocks(snap);
  set({ snap });
  if (!before || before.session !== snap.session) void loadSessions().then(loadSolves);
  for (const err of snap.errors || []) {
    if (seenErrors.has(err)) continue;
    seenErrors.add(err);
    toast(String(err), 'bad');
  }
}

let source: EventSource | null = null;
let lostSince: number | null = null;

export function connect() {
  source?.close();
  const events = (source = new EventSource('/api/events'));
  events.addEventListener('open', () => {
    const wasLost = lostSince !== null;
    lostSince = null;
    set({ lost: false });
    if (wasLost) {
      void refreshState();
      void loadSessions().then(loadSolves);
    }
  });
  events.addEventListener('state', (e) => {
    try {
      onSnapshot(JSON.parse(e.data));
    } catch {
      /* ignore a bad event */
    }
  });
  events.addEventListener('solves', (e) => {
    let sid: string | null = null;
    try {
      sid = JSON.parse(e.data).session;
    } catch {
      /* refetch anyway */
    }
    if (!sid || sid === sessionId(get())) void loadSolves();
    void loadSessions();
  });
  events.addEventListener('error', () => {
    if (lostSince === null) {
      lostSince = performance.now();
      setTimeout(noteLost, 3000); // short drops pass quietly
    }
    if (events.readyState === EventSource.CLOSED) setTimeout(connect, 2000);
  });
}

function noteLost() {
  if (lostSince !== null && performance.now() - lostSince >= 2900) set({ lost: true });
}

export async function refreshState() {
  try {
    onSnapshot(await api<Snapshot>('GET', '/api/state'));
  } catch {
    /* events will bring it */
  }
}

export async function loadSessions() {
  try {
    const got = await api<{ current: string; sessions: Session[] }>('GET', '/api/sessions');
    set({ sessions: got.sessions, currentSession: got.current });
  } catch {
    /* the next event asks again */
  }
}

export async function loadSolves() {
  const sid = sessionId(get());
  if (!sid) return;
  try {
    const got = await api<{ solves?: Summary[]; stats?: Stats }>('GET', `/api/solves?session=${encodeURIComponent(sid)}`);
    if (sid === sessionId(get())) set({ solves: got.solves || [], stats: got.stats || null });
  } catch {
    /* the server may be restarting; the next event refetches */
  }
}

// ---- routes -------------------------------------------------------------------------------------

export function go(hash: string) {
  if (location.hash !== hash) location.hash = hash;
  else route();
}

export const openAnalytics = () => go('#/analytics');
export const openSolve = (id: string) => go(`#/solve/${id}`);

export function route() {
  const m = /^#\/solve\/(.+)$/.exec(location.hash);
  const next = m ? { view: 'solve' as const, id: decodeURIComponent(m[1]) }
    : { view: location.hash === '#/analytics' ? 'analytics' as const : 'timer' as const, id: null };
  const now = get().route;
  if (next.view === now.view && next.id === now.id) return;
  set({ route: next });
  window.scrollTo(0, 0); // narrow windows scroll the page itself
}

// ---- the timer ----------------------------------------------------------------------------------

let pressOut = false; // a press was sent and its release not yet

export const isPressed = () => pressOut;

export function send(action: 'press' | 'release' | 'escape') {
  pressOut = action === 'press';
  api('POST', '/api/input', { action }).catch(() => toast('The timer server did not answer', 'bad'));
}

/** A key held while the window lost focus never sends its keyup: cancel, never start. */
export function onBlur() {
  if (pressOut && ['holding', 'ready'].includes(phaseOf(get()))) send('escape');
}

/** Does it, or says that it could not. */
async function attempt(what: string, f: () => Promise<unknown>): Promise<boolean> {
  try {
    await f();
    return true;
  } catch {
    toast(what, 'bad');
    return false;
  }
}

export const scramble = (action: 'next' | 'prev') =>
  attempt('Could not change the scramble', async () => {
    await api('POST', '/api/scramble', { action });
    void refreshState();
  });

export async function saveSettings(part: Partial<Settings>): Promise<boolean> {
  try {
    const got = await api<Partial<Settings> | null>('POST', '/api/settings', part);
    const { snap } = get();
    if (snap && got) set({ snap: { ...snap, settings: { ...snap.settings, ...got } } });
    return true;
  } catch (err) {
    toast(sentence((err as ApiError).said) || 'Could not save the setting', 'bad');
    return false;
  }
}

// ---- solves -------------------------------------------------------------------------------------

export const setPenalty = (id: string, penalty: Penalty) =>
  attempt('Could not change the penalty', async () => {
    await api('POST', `/api/solves/${id}`, { penalty });
    await loadSolves();
  });

/** Reconstruct, Retry (`start`) or Stop, Cancel (`stop`), as `healAction` in format.ts offers. */
export const healSolve = (id: string, action: 'start' | 'stop') =>
  attempt(action === 'stop' ? 'Could not stop the reconstruction' : 'Could not start the reconstruction', async () => {
    await api('POST', `/api/solves/${id}/heal`, { action });
    onSnapshot(await api<Snapshot>('GET', '/api/state')); // the queue at once, not at the next event
    await loadSolves();
  });

/** What the person said of a moment in doubt; the solve as it is then, or null when it failed. */
export async function markMoment(id: string, start: number, mark: Mark | ''): Promise<Detail | null> {
  let got: Detail | null = null;
  await attempt('Could not save the answer', async () => {
    got = await api<Detail>('POST', `/api/solves/${id}/marks`, { start, mark });
  });
  return got;
}

/** Asks for the healing of several solves, first to last. */
export const healSolves = (ids: string[]) =>
  attempt('Could not start the reconstruction', async () => {
    try {
      for (const id of ids) await api('POST', `/api/solves/${id}/heal`, { action: 'start' });
    } finally { // those asked for before one failed are in the queue
      void refreshState();
      await loadSolves();
    }
  });

export async function deleteSolve(id: string) {
  const s = get().solves.find((x) => x.id === id);
  const what = s ? fmtResult(s.time, s.penalty).main : '–';
  const ok = await confirmDialog({
    title: `Delete ${what === '–' ? 'this solve' : what}?`,
    body: 'Its record, tracked moves and video are removed. This cannot be undone.',
  });
  if (!ok) return;
  await attempt('Could not delete the solve', async () => {
    const nb = neighbours(get(), id);
    await api('DELETE', `/api/solves/${id}`);
    const next = nb.older || nb.newer;
    if (get().route.id === id) go(next ? `#/solve/${next}` : '#/');
    await loadSolves();
  });
}

// ---- sessions -----------------------------------------------------------------------------------

function nowIn(id: string) {
  const { snap } = get();
  set({ currentSession: id, snap: snap && { ...snap, session: id } });
}

export const switchSession = (id: string) =>
  attempt('Could not switch session', async () => {
    await api('POST', `/api/sessions/${id}`, { current: true });
    nowIn(id);
    if (get().route.view !== 'analytics') go('#/'); // which shows the other session's
    await loadSolves();
    void loadSessions();
  });

export async function newSession() {
  const name = await promptDialog({ title: 'New session', placeholder: 'Session name', confirm: 'Create' });
  if (!name) return;
  await attempt('Could not create the session', async () => {
    const got = await api<{ id?: string } | null>('POST', '/api/sessions', { name });
    if (got?.id) nowIn(got.id);
    await loadSessions();
    go('#/');
    await loadSolves();
  });
}

export async function renameSession() {
  const s = session(get());
  if (!s) return;
  const name = await promptDialog({ title: 'Rename session', value: s.name });
  if (!name || name === s.name) return;
  await attempt('Could not rename the session', async () => {
    await api('POST', `/api/sessions/${s.id}`, { name });
    await loadSessions();
  });
}

export async function deleteSession() {
  const s = session(get());
  if (!s) return;
  const n = s.count ?? get().solves.length;
  const ok = await confirmDialog({
    title: `Delete “${s.name}”?`,
    body: n
      ? `Its ${n} solve${n === 1 ? '' : 's'} and their videos are removed with it. This cannot be undone.`
      : 'The session has no solves.',
    confirm: 'Delete session',
  });
  if (!ok) return;
  await attempt('Could not delete the session', async () => {
    await api('DELETE', `/api/sessions/${s.id}`);
    await loadSessions();
    go('#/');
    await loadSolves();
  });
}

/** Shows the solves' folder in Finder: the engine opens it, so this works in a browser too. */
export const openSolvesFolder = () =>
  attempt('Could not open the solves folder', () => api('POST', '/api/storage/open'));

/** Copies in the solves of a folder (the Mac app asks which). */
export async function importSolves(folder: string) {
  toast('Copying the solves…');
  try {
    const got = await api<{ added: number; already: number; unreadable: number; videos: number; kept_all: boolean }>('POST', '/api/import', { folder });
    const said = [
      got.added ? `${got.added} solve${got.added === 1 ? '' : 's'} added` : 'No new solves in that folder',
      got.already && got.added ? `${got.already} were here already` : '',
      got.unreadable ? `${got.unreadable} could not be read` : '',
      got.kept_all ? 'all videos are kept from now on (Settings)' : '',
    ];
    toast(`${said.filter(Boolean).join(', ')}.`);
    await refreshState();
    await loadSessions();
    await loadSolves();
  } catch (err) {
    toast(sentence((err as ApiError).said) || 'Could not import the solves', 'bad');
  }
}
