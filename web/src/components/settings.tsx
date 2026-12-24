import { type ReactNode, useState } from 'react';
import { openSolvesFolder, saveSettings } from '../actions';
import { api } from '../api';
import { fmtBytes } from '../format';
import { get } from '../store';
import type { Settings, SolveStorage } from '../types';
import { DialogTop, Segmented } from './bits';
import { modalOpen, openModal } from './dialogs';

type Options<T> = [T, string][];

// Where the camera is (mlcube.moves.view): it decides which layer a turn on the picture is.
const VIEWS: Options<string> = [
  ['overhead', 'Above, facing you (best)'],
  ['facing', 'In front, level with the cube'],
  ['top_down', 'Above, from your side'],
  ['behind', 'Over your shoulder'],
];
const VIDEO_GB: Options<number> = [
  [0, 'All of them'], [2, 'The newest 2 GB'], [5, 'The newest 5 GB'], [10, 'The newest 10 GB'], [20, 'The newest 20 GB'],
];
const DEFAULTS: Settings = {
  inspection: false, hold_time: 0.3, start_mode: 'scramble', solve_display: 'camera', camera: null, view: 'overhead', video_gb: 0,
  heal_mode: null,
};

/** Shows a choice at once; when saving it fails, it goes back to what is set. */
function useSaved<T>(start: T, save: (v: T) => Promise<boolean>) {
  const [value, setValue] = useState(start);
  const pick = async (v: T) => {
    const before = value;
    setValue(v);
    if (!(await save(v))) setValue(before);
  };
  return [value, pick, setValue] as const;
}

function Row({ label, about, id, children }: { label: string; about: string; id: string; children: ReactNode }) {
  return (
    <div className="set-row">
      <div className="set-text">
        <label className="set-label" htmlFor={id}>{label}</label>
        <div className="set-desc">{about}</div>
      </div>
      {children}
    </div>
  );
}

function Dropdown<T>({ id, options, start, save }: { id: string; options: Options<T>; start: T; save: (v: T) => Promise<boolean> }) {
  const [value, pick] = useSaved(start, save);
  return (
    <select className="select" id={id} value={Math.max(0, options.findIndex(([v]) => v === value))}
      onChange={(e) => pick(options[Number(e.target.value)][0])}>
      {options.map(([, text], i) => <option key={text} value={i}>{text}</option>)}
    </select>
  );
}

function Choice<K extends 'start_mode' | 'solve_display'>({ label, about, name, options, start }: {
  label: string; about: string; name: K; options: Options<Settings[K]>; start: Settings[K];
}) {
  const [value, pick] = useSaved(start, (v) => saveSettings({ [name]: v }));
  return (
    <div className="set-block">
      <div className="set-label">{label}</div>
      <div className="set-desc">{about}</div>
      <Segmented label={label} className="wide" options={options} value={value} onPick={pick} />
    </div>
  );
}

const HEAL_MODES: Options<'manual' | 'auto'> = [['manual', 'Manual'], ['auto', 'Automatic']];
const HEALS = {
  manual: 'You press Reconstruct on the solves you want.',
  auto: 'Each new solve joins the reconstruction queue when you finish it.',
};

function HealMode({ start }: { start: 'manual' | 'auto' }) {
  const [mode, pick] = useSaved(start, (heal_mode) => saveSettings({ heal_mode }));
  return (
    <div className="set-block">
      <div className="set-label">Reconstruction</div>
      <div className="set-desc">Reads a solve’s video again and tries to find the exact moves from scramble to solved.</div>
      <Segmented label="Reconstruction" className="wide" options={HEAL_MODES} value={mode} onPick={pick} />
      <div className="set-now" aria-live="polite">{HEALS[mode]}</div>
      <div className="set-desc">
        It all runs on this Mac: nothing is sent to a server. A solve takes about 2 minutes on average, and
        reconstruction pauses while you’re solving.
      </div>
    </div>
  );
}

/** "1.7 GB, of which 1.6 GB is videos." */
function spaceText(storage: SolveStorage | null): string {
  if (!storage) return 'The space used could not be measured.';
  const videos = storage.video_bytes ? `, of which ${fmtBytes(storage.video_bytes)} is videos` : '';
  return `${fmtBytes(storage.bytes)}${videos}.`;
}

function SettingsDialog({ st, cameras, storage, close }: {
  st: Settings; cameras: { options: Options<string>; now: string }; storage: SolveStorage | null; close: () => void;
}) {
  const [inspection, pickInspection] = useSaved(st.inspection, (v) => saveSettings({ inspection: v }));
  const [hold, pickHold, showHold] = useSaved(st.hold_time, (v) => saveSettings({ hold_time: v }));
  const kept: Options<number> = VIDEO_GB.some(([v]) => v === st.video_gb) ? VIDEO_GB : [...VIDEO_GB, [st.video_gb, `The newest ${st.video_gb} GB`]];
  return (
    <div className="dialog settings">
      <DialogTop title="Settings" close={close} />
      {cameras.options.length > 0 && (
        <Row id="set-camera" label="Camera" about="60 frames a second is best: at 30, quick turns are missed.">
          <Dropdown id="set-camera" options={cameras.options} start={cameras.now} save={(camera) => saveSettings({ camera })} />
        </Row>
      )}
      <Row id="set-view" label="Camera position" about="Turns are named from where the camera sees the cube.">
        <Dropdown id="set-view" options={VIEWS} start={st.view} save={(view) => saveSettings({ view })} />
      </Row>
      <Row id="set-insp" label="Inspection" about={'15 s countdown. +2 after 15 s, DNF after 17 s; spoken alerts at 8 and 12\u00a0s.'}>
        <input type="checkbox" className="switch" id="set-insp" checked={inspection} onChange={(e) => pickInspection(e.target.checked)} />
      </Row>
      <Row id="set-hold" label="Hold time" about="How long space must be held before the timer turns green.">
        <div className="range">
          <HoldRange value={hold} onShow={showHold} onSave={pickHold} />
          <span className="range-value">{hold.toFixed(2)} s</span>
        </div>
      </Row>
      {get().snap?.queue && <HealMode start={st.heal_mode ?? 'manual'} />}
      <Choice name="start_mode" label="Start state" about="Where each solve’s starting cube comes from." start={st.start_mode}
        options={[['scramble', 'Scramble, checked by camera'], ['scan', 'Scan each solve']]} />
      <Choice name="solve_display" label="During a solve" about="What the screen shows while the timer runs." start={st.solve_display}
        options={[['camera', 'Camera and moves'], ['timer', 'Timer only'], ['small_camera', 'Small camera']]} />
      <Row id="set-video" label="Solve videos to keep" about="When there are more, the oldest videos are deleted for good. Times and moves stay.">
        <Dropdown id="set-video" options={kept} start={st.video_gb} save={(video_gb) => saveSettings({ video_gb })} />
      </Row>
      <div className="set-row">
        <div className="set-text">
          <div className="set-label">Solve data</div>
          <div className="set-desc">{spaceText(storage)}</div>
        </div>
        <button type="button" className="btn" title={storage?.folder} onClick={() => void openSolvesFolder()}>Show in Finder</button>
      </div>
      {window.FASTQUBES_APP && (
        <div className="set-row">
          <div className="set-text">
            <div className="set-label">Import solves</div>
            <div className="set-desc">Copies in solves from another folder, with their sessions and videos.</div>
          </div>
          <a className="btn" href="fastqubes:import" onClick={close}>Choose folder…</a>
        </div>
      )}
    </div>
  );
}

/** Follows the drag, saves when it is let go (React's onChange is the browser's `input`). */
function HoldRange({ value, onShow, onSave }: { value: number; onShow: (v: number) => void; onSave: (v: number) => void }) {
  return (
    <input type="range" id="set-hold" min="0" max="1" step="0.05" value={value} onChange={(e) => onShow(Number(e.target.value))}
      ref={(el) => {
        const saved = () => el && onSave(Number(el.value));
        el?.addEventListener('change', saved);
        return () => el?.removeEventListener('change', saved);
      }} />
  );
}

/** The cameras connected now; the one set stays listed when it is not among them. */
async function cameraChoices(set: string | null) {
  const got = await api<{ cameras: string[]; name: string | null }>('GET', '/api/cameras')
    .catch(() => ({ cameras: [], name: null })); // a server that cannot change it
  const names = [...new Set(got.cameras)];
  const options: Options<string> = names.map((n) => [n, n]);
  if (set && !names.includes(set)) options.unshift([set, `${set} (not connected)`]);
  return { options, now: set || got.name || names[0] };
}

export async function openSettings() {
  if (modalOpen()) return;
  const got = await api<Partial<Settings>>('GET', '/api/settings').catch(() => get().snap?.settings);
  const st = { ...DEFAULTS, ...got };
  const [cameras, storage] = await Promise.all([
    cameraChoices(st.camera),
    api<SolveStorage>('GET', '/api/storage').catch(() => null),
  ]);
  if (modalOpen()) return; // opened twice while these were asked for
  void openModal((close) => <SettingsDialog st={st} cameras={cameras} storage={storage} close={() => close()} />, { label: 'Settings', width: 520 });
}
