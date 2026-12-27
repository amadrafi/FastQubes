// More fake data over the page's own mock (src/mock/mock.js): what the prototype asks of the engine
// (docs/design/ui-refresh.md): one progress for the whole job, the moments of a reconstruction worth
// checking, and a video that starts with the inspection. Solves show the moves as read until then.

import type { HealStatus, Snapshot, Summary } from '../src/types';
import type { FilmedDetail } from './playback/solve-model';

export type Ending = 'sure' | 'doubts' | 'failed';
export const demo = { ends: 'doubts' as Ending }; // most real ones have doubtful moments

const ended = new Map<string, Ending>();
const STATUS: Record<Ending, HealStatus> = { sure: 'verified', doubts: 'unsure', failed: 'failed' };
const DONE: (HealStatus | null)[] = ['verified', 'unsure', 'failed'];
const films = new Map<string, FilmedDetail>(); // the moves as they really were: what the "video" shows
export const filmed = (id: string) => films.get(id);
let current: string | null = null;

/** The mock's two stages (14 s and 18 s), told as the engine should tell them: steps that never go
 * back, and a share of the whole job that only grows, whatever number of attempts are made. */
function progress(snap: Snapshot): Snapshot {
  const q = snap.queue;
  if (q && q.current !== current) {
    if (current) ended.set(current, demo.ends);
    current = q.current;
  }
  const p = q?.progress;
  if (!q || !p || !p.stages?.includes('reading')) return snap;
  const step = p.elapsed < 14 ? 'reading' : p.elapsed < 23 ? 'healing' : 'verifying';
  const overall = Math.min(0.99, p.elapsed / 32);
  return { ...snap, queue: { ...q, progress: { ...p, step, overall, left: Math.max(0, 32 - p.elapsed), text: '' } } };
}

function summary<T extends Summary | FilmedDetail>(s: T): T {
  const end = ended.get(s.id);
  if (!end || !DONE.includes(s.status) || (s.solved === false && end !== 'failed')) return s;
  return { ...s, status: STATUS[end], healed: end !== 'failed', solved: end !== 'failed' };
}

/** Three moments, spread over the solve. */
function doubts(moves: FilmedDetail['moves']): [number, number][] {
  if (moves.length < 12) return [];
  return [0.16, 0.5, 0.83].map((share, i) => {
    const k = Math.floor(share * moves.length);
    return [moves[k].start, moves[Math.min(moves.length - 1, k + (i % 2))].end];
  });
}

function detail(raw: FilmedDetail): FilmedDetail {
  films.set(raw.id, raw);
  let d = summary(raw);
  const inspection = d.record?.inspection;
  if (d.time !== null) d = { ...d, video: `drawn:${d.id}`, video_offset: typeof inspection === 'number' ? inspection : 0.5 };
  const done = DONE.includes(d.status);
  if (done && d.status !== 'failed') {
    const unsure = d.status === 'unsure' ? doubts(d.moves) : [];
    return { ...d, record: { ...d.record, healing: { ...d.record?.healing, status: d.status!, verification: { ...d.record?.healing?.verification, unsure } } } };
  }
  if (d.status === 'failed') d = { ...d, record: { ...d.record, healing: { ...d.record?.healing, status: 'failed', verification: null } } };
  if (!d.read) return d;
  return { ...d, moves: d.read, changes: null, stages: null, solved: false, healed: false, outcome: { solved: false, out_of_place: 23 } };
}

export function install() {
  const mockFetch = window.fetch;
  window.fetch = async (input, init = {}) => {
    const path = new URL(typeof input === 'string' ? input : (input as Request).url, location.href).pathname;
    const res = await mockFetch(input, init);
    if (!path.startsWith('/api/')) return res;
    const said = (body: unknown) => new Response(JSON.stringify(body), { status: res.status, headers: { 'Content-Type': 'application/json' } });
    if (path.endsWith('/heal') && String(init.body).includes('stop')) current = null; // stopped, not ended
    if (path === '/api/solves') {
      const got = await res.json();
      return said({ ...got, solves: got.solves.map(summary) });
    }
    if (path === '/api/state') return said(progress(await res.json()));
    if (/^\/api\/solves\/[^/]+$/.test(path) && res.ok && (init.method || 'GET') === 'GET') return said(detail(await res.json()));
    return res;
  };
  const Mock = window.EventSource;
  window.EventSource = class extends Mock {
    override addEventListener(type: string, f: unknown, options?: unknown) {
      const listen = f as (e: MessageEvent) => void;
      super.addEventListener(type, type !== 'state' ? listen as never
        : (e: MessageEvent) => listen(new MessageEvent('state', { data: JSON.stringify(progress(JSON.parse(e.data))) })), options as never);
    }
  } as typeof EventSource;
}
