// Spoken alerts at 8 and 12 s of inspection: clips the server made with the Mac's best voice
// (mlcube/web/voice.py), decoded once and played with Web Audio. Without them the browser speaks,
// with the voice it picks: on macOS that is an old one (Firefox's Samantha crackles).

import { api } from './api';
import { clock } from './clock';

let audio: AudioContext | null = null;
let clips: Record<string, AudioBuffer> | null = null;
let loading = false;
let tried = -Infinity;

/** Pages may make sound only once a key or the mouse was pressed on them. */
export function wakeAudio() {
  try {
    audio ||= new AudioContext();
    if (audio.state === 'suspended') void audio.resume();
  } catch {
    return; // no Web Audio: the browser speaks
  }
  void loadClips();
}

async function loadClips() {
  const now = performance.now();
  if (!audio || clips || loading || now - tried < 5000) return;
  loading = true;
  tried = now;
  try {
    const info = await api<{ ready: boolean; clips?: Record<string, string> }>('GET', '/api/voice');
    if (!info.ready) return; // being made, or cannot be: asked again on a later press
    const got: Record<string, AudioBuffer> = {};
    for (const [key, url] of Object.entries(info.clips || {})) {
      const res = await fetch(url);
      if (!res.ok) throw new Error(`${url}: ${res.status}`);
      got[key] = await audio.decodeAudioData(await res.arrayBuffer());
    }
    clips = got;
  } catch {
    /* the browser speaks instead */
  } finally {
    loading = false;
  }
}

function say(key: string, text: string) {
  const clip = clips?.[key];
  if (clip && audio?.state === 'running') {
    const src = audio.createBufferSource();
    src.buffer = clip;
    src.connect(audio.destination);
    src.start();
    return;
  }
  try {
    const u = new SpeechSynthesisUtterance(text);
    u.rate = 1.05;
    if (speechSynthesis.speaking) speechSynthesis.cancel();
    speechSynthesis.speak(u);
  } catch {
    /* no speech on this browser */
  }
  void loadClips();
}

const ALERTS: [number, string][] = [[8, 'Eight seconds'], [12, 'Twelve seconds']];
let said = 0; // seconds of this inspection up to which alerts were spoken

/** Called on every frame drawn: speaks each alert once per inspection. */
export function alerts(now: number) {
  const insp = clock.insp === null ? null : (now - clock.insp) / 1000;
  if (insp === null || insp < 1) said = 0;
  if (insp === null) return;
  for (const [at, text] of ALERTS) {
    if (insp >= at && said < at) {
      said = at;
      say(String(at), text);
    }
  }
}
