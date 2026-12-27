// Settings, by subject. A choice is shown and saved at once.

import { Tabs } from '@base-ui/react/tabs';
import { type ReactNode, useState } from 'react';
import { openSolvesFolder, saveSettings } from '../actions';
import { api } from '../api';
import { Icon } from './bits';
import { fmtBytes } from '../format';
import { get } from '../store';
import type { Settings, SolveStorage } from '../types';
import { modalOpen, openModal } from './dialogs';
import { Dropdown, Range, Segmented, Toggle } from './ui';

type Options<T> = [T, string][];

const VIEWS: Options<string> = [
  ['overhead', 'Above, facing you (best)'], ['facing', 'In front, level with the cube'],
  ['top_down', 'Above, from your side'], ['behind', 'Over your shoulder'],
];
const VIDEO_GB: Options<number> = [
  [0, 'All of them'], [2, 'The newest 2 GB'], [5, 'The newest 5 GB'], [10, 'The newest 10 GB'], [20, 'The newest 20 GB'],
];
const DEFAULTS: Settings = {
  inspection: false, hold_time: 0.3, start_mode: 'scramble', solve_display: 'camera', camera: null, view: 'overhead', video_gb: 0, heal_mode: null,
  theme: 'system', glass: true, reduce_motion: false,
};
const HEALS = {
  manual: 'You press Reconstruct on the solves you want.',
  auto: 'Each new solve joins the reconstruction queue when you finish it.',
};

function Row({ label, about, children, tall }: { label: string; about?: ReactNode; children?: ReactNode; tall?: boolean }) {
  return (
    <div className={`set-row ${tall ? 'tall' : ''}`}>
      <div className="set-text">
        <div className="set-label">{label}</div>
        {about && <div className="set-desc">{about}</div>}
      </div>
      {children}
    </div>
  );
}

let lastTab = 'timer';

function SettingsDialog({ start, cameras, storage, close }: {
  start: Settings; cameras: { options: Options<string>; now: string }; storage: SolveStorage | null; close: () => void;
}) {
  const [st, setSt] = useState(start);
  const show = (part: Partial<Settings>) => setSt((now) => ({ ...now, ...part }));
  /** Shown at once; goes back when saving it fails. */
  const save = async (part: Partial<Settings>) => {
    const before = st;
    show(part);
    if (!(await saveSettings(part))) setSt(before);
  };
  const kept: Options<number> = VIDEO_GB.some(([v]) => v === st.video_gb) ? VIDEO_GB : [...VIDEO_GB, [st.video_gb, `The newest ${st.video_gb} GB`]];
  const heal = st.heal_mode ?? 'manual';
  const tabs: [string, string, string, ReactNode][] = [
    ['timer', 'Timer', 'clock', (
      <>
        <Row label="Inspection" about={'15 s countdown. +2 after 15 s, DNF after 17 s; spoken alerts at 8 and 12\u00a0s.'}>
          <Toggle id="set-insp" checked={st.inspection} onChange={(inspection) => save({ inspection })} />
        </Row>
        <Row label="Hold time" about="How long space must be held before the timer turns green.">
          <div className="range">
            <Range label="Hold time" value={st.hold_time} min={0} max={1} step={0.05} onShow={(hold_time) => show({ hold_time })} onSave={(hold_time) => save({ hold_time })} />
            <span className="range-value">{st.hold_time.toFixed(2)} s</span>
          </div>
        </Row>
        <Row tall label="Start state" about="Where each solve’s starting cube comes from.">
          <Segmented label="Start state" value={st.start_mode} onPick={(start_mode) => save({ start_mode })}
            options={[['scramble', 'Scramble, checked by camera'], ['scan', 'Scan each solve']]} />
        </Row>
        <Row tall label="During a solve" about="What the screen shows while the timer runs.">
          <Segmented label="During a solve" value={st.solve_display} onPick={(solve_display) => save({ solve_display })}
            options={[['camera', 'Camera and moves'], ['timer', 'Timer only'], ['small_camera', 'Small camera']]} />
        </Row>
      </>
    )],
    ['camera', 'Camera', 'camera', (
      <>
        <Row label="Camera" about="60 frames a second is best: at 30, quick turns are missed.">
          <Dropdown label="Camera" options={cameras.options} value={st.camera ?? cameras.now} onPick={(camera) => save({ camera })} />
        </Row>
        <Row label="Camera position" about="Turns are named from where the camera sees the cube.">
          <Dropdown label="Camera position" options={VIEWS} value={st.view} onPick={(view) => save({ view })} />
        </Row>
      </>
    )],
    ['reconstruction', 'Reconstruction', 'cube', (
      <>
        <Row tall label="Which solves" about="Reads a solve’s video again and tries to find the exact moves from scramble to solved.">
          <Segmented label="Which solves" value={heal} onPick={(heal_mode) => save({ heal_mode })} options={[['manual', 'The ones I pick'], ['auto', 'Every new solve']]} />
          <div className="set-now" aria-live="polite">{HEALS[heal]}</div>
        </Row>
        <Row label="On this Mac only" about="Nothing is sent to a server. A solve takes about 2 minutes on average, and reconstruction pauses while you’re solving." />
      </>
    )],
    ['solves', 'Solves', 'chart', (
      <>
        <Row label="Solve videos to keep" about="When there are more, the oldest videos are deleted for good. Times and moves stay.">
          <Dropdown label="Solve videos to keep" options={kept} value={st.video_gb} onPick={(video_gb) => save({ video_gb })} />
        </Row>
        <Row label="Solve data" about={storage ? `${fmtBytes(storage.bytes)}${storage.video_bytes ? `, of which ${fmtBytes(storage.video_bytes)} is videos` : ''}.` : 'The space used could not be measured.'}>
          <button type="button" className="btn" title={storage?.folder} onClick={() => void openSolvesFolder()}>Show in Finder</button>
        </Row>
        {window.FASTQUBES_APP && (
          <Row label="Import solves" about="Copies in solves from another folder, with their sessions and videos.">
            <a className="btn" href="fastqubes:import" onClick={close}>Choose folder…</a>
          </Row>
        )}
      </>
    )],
    ['look', 'Appearance', 'sliders', (
      <>
        <Row tall label="Light or dark">
          <Segmented label="Light or dark" value={st.theme} onPick={(theme) => save({ theme })} options={[['system', 'As the Mac'], ['light', 'Light'], ['dark', 'Dark']]} />
        </Row>
        <Row tall label="Glass" about="Solid panels are easier to read and use a little less power.">
          <Segmented label="Glass" value={st.glass ? 'glass' : 'solid'} onPick={(v) => save({ glass: v === 'glass' })} options={[['glass', 'Glass'], ['solid', 'Solid']]} />
        </Row>
        <Row tall label="Motion" about="Reduced keeps the fades and drops everything that moves.">
          <Segmented label="Motion" value={st.reduce_motion ? 'reduced' : 'system'} onPick={(v) => save({ reduce_motion: v === 'reduced' })} options={[['system', 'As the Mac'], ['reduced', 'Reduced']]} />
        </Row>
      </>
    )],
  ];
  const shown = get().snap?.queue ? tabs : tabs.filter(([key]) => key !== 'reconstruction'); // a server that cannot
  return (
    <Tabs.Root className="settings" defaultValue={lastTab} onValueChange={(v) => { lastTab = String(v); }} orientation="vertical">
      <Tabs.List className="set-tabs" activateOnFocus>
        <h2 className="dialog-title">Settings</h2>
        {shown.map(([key, name, icon]) => <Tabs.Tab key={key} value={key} className="set-tab" title={name} aria-label={name}><Icon name={icon} />{name}</Tabs.Tab>)}
        <Tabs.Indicator className="set-tab-thumb" />
      </Tabs.List>
      <div className="set-panels">
        <button className="btn icon-only ghost set-close" aria-label="Close" onClick={close}><Icon name="x" /></button>
        {shown.map(([key, name, , body]) => (
          <Tabs.Panel key={key} value={key} className="set-panel"><h3>{name}</h3>{body}</Tabs.Panel>
        ))}
      </div>
    </Tabs.Root>
  );
}

export async function openSettings() {
  if (modalOpen()) return;
  const [got, cams, storage] = await Promise.all([
    api<Partial<Settings>>('GET', '/api/settings').catch(() => get().snap?.settings),
    api<{ cameras: string[]; name: string | null }>('GET', '/api/cameras').catch(() => ({ cameras: [] as string[], name: null })),
    api<SolveStorage>('GET', '/api/storage').catch(() => null),
  ]);
  if (modalOpen()) return; // opened twice while these were asked for
  const start = { ...DEFAULTS, ...got };
  const names = [...new Set(cams.cameras)];
  const options: Options<string> = names.map((n) => [n, n]);
  if (start.camera && !names.includes(start.camera)) options.unshift([start.camera, `${start.camera} (not connected)`]);
  void openModal((close) => (
    <SettingsDialog start={start} cameras={{ options, now: cams.name || names[0] || '' }} storage={storage} close={() => close()} />
  ), { label: 'Settings', width: 760 });
}
