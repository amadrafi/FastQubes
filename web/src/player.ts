// Plays a solve: the clock that the video, the 3D cube and the timeline's cursor follow. They are
// drawn here on every frame, outside React; React hears only of what changes now and then
// (playing, speed, the current move), through `view`.

import type { Cube3D } from './cube3d';
import type { SolveModel } from './solve-model';

export const SPEEDS = [0.25, 0.5, 1, 2];
const STEP_MS = 200; // how long a stepped move takes to turn on screen

export interface View {
  playing: boolean;
  rate: number;
  current: number; // the move under way or last done, -1: none
}

export class Player {
  view: View = { playing: false, rate: 1, current: -1 };
  cube: Cube3D | null = null;
  onToggleList: () => void = () => {};
  private model: SolveModel | null = null;
  private video: HTMLVideoElement | null = null;
  private videoOk = false;
  private t = 0;
  private pinned: number | null = null; // a state shown exactly after stepping, until time moves on
  private anim: { index: number; from: number; to: number; began: number; target: number } | null = null;
  private dragging = false;
  private resume = false;
  private raf = 0;
  private lastFrame = 0;
  private listeners = new Set<() => void>();
  private drawers = new Set<(t: number, current: number) => void>();

  start() {
    this.lastFrame = 0;
    this.raf = requestAnimationFrame(this.frame);
    return () => cancelAnimationFrame(this.raf);
  }

  subscribe = (f: () => void) => {
    this.listeners.add(f);
    return () => void this.listeners.delete(f);
  };

  /** `f(time, current move)` on every frame that shows another time. */
  onDraw(f: (t: number, current: number) => void) {
    this.drawers.add(f);
    this.draw();
    return () => void this.drawers.delete(f);
  }

  private show(part: Partial<View>) {
    const next = { ...this.view, ...part };
    if (next.playing === this.view.playing && next.rate === this.view.rate && next.current === this.view.current) return;
    this.view = next;
    for (const f of this.listeners) f();
  }

  /** Another move list, or the solve as it is now: the time stays, a new solve starts at 0. */
  setModel(model: SolveModel) {
    const first = !this.model;
    this.model = model;
    this.pinned = null; // the moves may have changed under it
    this.seek(first ? model.tMin : this.t);
  }

  // ---- the video ----------------------------------------------------------------------------------

  setVideo(video: HTMLVideoElement | null) {
    if (this.video && this.video !== video) { // lets go of the file at once
      this.video.pause();
      this.video.removeAttribute('src');
      this.video.load();
    }
    this.video = video;
    this.videoOk = false;
  }

  videoReady() {
    if (!this.video) return;
    this.videoOk = true;
    this.video.playbackRate = this.view.rate;
    this.seek(this.t, false);
    if (this.view.playing) this.video.play().catch(() => this.setPlaying(false));
  }

  videoFailed() {
    this.videoOk = false;
  }

  videoPaused() {
    if (this.view.playing && !this.dragging && this.videoOk) this.setPlaying(false);
  }

  // ---- playing ------------------------------------------------------------------------------------

  setRate(rate: number) {
    if (this.video) this.video.playbackRate = rate;
    this.show({ rate });
  }

  setPlaying(playing: boolean) {
    const m = this.model;
    if (!m) return;
    if (playing && this.t >= m.tMax - 1e-3) this.seek(m.tMin, false);
    this.pinned = null;
    this.anim = null;
    this.show({ playing });
    if (!this.video || !this.videoOk) return;
    if (playing) this.video.play().catch(() => this.show({ playing: false }));
    else this.video.pause();
  }

  toggle = () => this.setPlaying(!this.view.playing);

  toStart = () => this.seek(this.model?.tMin ?? 0);

  seek(t: number, clearPin = true) {
    const m = this.model;
    if (!m) return;
    this.t = Math.max(m.tMin, Math.min(m.tMax, t));
    if (clearPin) this.pinned = null;
    this.anim = null;
    if (this.video && this.videoOk) {
      const end = Number.isFinite(this.video.duration) ? this.video.duration : Infinity;
      this.video.currentTime = Math.max(0, Math.min(end, this.t + (m.detail.video_offset || 0)));
    }
    this.draw();
  }

  /** The state after `count` moves, exactly. */
  seekIndex(count: number) {
    const m = this.model;
    if (!m) return;
    const k = Math.max(0, Math.min(m.moves.length, count));
    if (this.view.playing) this.setPlaying(false);
    this.seek(k > 0 ? m.moves[k - 1].end : m.tMin);
    this.pinned = k;
    this.draw();
  }

  step(dir: 1 | -1) {
    const m = this.model;
    if (!m) return;
    if (this.view.playing) this.setPlaying(false);
    if (this.anim) this.finishStep();
    const now = m.at(this.t);
    const done = this.pinned ?? (now.partial ? now.current : now.current + 1);
    const index = dir > 0 ? done : done - 1;
    if (index < 0 || index >= m.moves.length) return;
    const target = dir > 0 ? index + 1 : index;
    if (!m.moves[index].parsed) return this.seekIndex(target);
    this.anim = { index, from: dir > 0 ? 0 : 1, to: dir > 0 ? 1 : 0, began: performance.now(), target };
  }

  private finishStep() {
    const target = this.anim!.target;
    this.anim = null;
    this.seekIndex(target);
  }

  // ---- dragging along the timeline ----------------------------------------------------------------

  drag(t: number) {
    if (!this.dragging) {
      this.dragging = true;
      this.resume = this.view.playing;
      if (this.resume) this.setPlaying(false);
    }
    this.seek(t);
  }

  drop() {
    if (!this.dragging) return;
    this.dragging = false;
    if (this.resume) this.setPlaying(true);
  }

  // ---- drawing ------------------------------------------------------------------------------------

  private frame = (now: number) => {
    this.raf = requestAnimationFrame(this.frame);
    const dt = this.lastFrame ? (now - this.lastFrame) / 1000 : 0;
    this.lastFrame = now;
    const m = this.model;
    if (!m) return;
    if (this.anim) {
      const { index, from, to, began } = this.anim;
      const p = Math.max(0, Math.min(1, (now - began) / STEP_MS));
      const eased = p < 0.5 ? 2 * p * p : 1 - (-2 * p + 2) ** 2 / 2;
      this.cube?.setState(m.states[index], { ...m.moves[index].parsed!, fraction: from + (to - from) * eased });
      this.show({ current: index });
      if (p >= 1) this.finishStep();
      return;
    }
    if (!this.view.playing || this.dragging) return;
    if (this.video && this.videoOk) this.t = this.video.currentTime - (m.detail.video_offset || 0);
    else this.t += dt * this.view.rate;
    if (this.t >= m.tMax) {
      this.t = m.tMax;
      this.setPlaying(false);
    }
    this.draw();
  };

  draw() {
    const m = this.model;
    if (!m) return;
    const pin = this.pinned;
    const now = pin === null ? m.at(this.t) : { current: pin - 1, state: m.states[pin], turn: null };
    this.cube?.setState(now.state, now.turn);
    this.show({ current: now.current });
    const t = pin === null ? this.t : pin > 0 ? m.moves[pin - 1].end : m.tMin;
    for (const f of this.drawers) f(t, now.current);
  }

  // ---- keys ---------------------------------------------------------------------------------------

  onKey(e: KeyboardEvent) {
    if (e.metaKey || e.altKey || !this.model) return;
    const jump = e.shiftKey;
    const done: Record<string, () => void> = {
      ' ': this.toggle,
      ArrowRight: () => (jump ? this.seek(this.t + 1) : this.step(1)),
      ArrowLeft: () => (jump ? this.seek(this.t - 1) : this.step(-1)),
      Home: this.toStart,
      End: () => this.seekIndex(this.model!.moves.length),
    };
    if (e.key in done) {
      e.preventDefault();
      done[e.key]();
    } else if ('1234'.includes(e.key) && !e.ctrlKey) this.setRate(SPEEDS[Number(e.key) - 1]);
    else if (e.key.toLowerCase() === 'h') this.onToggleList();
  }
}
