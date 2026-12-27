// The prototype's pictures: a cube on a desk mat, drawn instead of filmed, so that no footage is kept
// in the repository. As the live camera it is sent to the dev server, which streams it as the engine
// streams the real one (MJPEG, 960 px, 30 fps); as a solve's video it is drawn as it plays.

import { Cube3D, SOLVED, type CubeModel, type Turn } from '../src/cube3d';

const W = 960, H = 540;

class Desk {
  private small = document.createElement('canvas');
  private cube: Cube3D;
  private view: { view: { yaw: number; pitch: number } };

  constructor(model: CubeModel) {
    this.small.className = 'offscreen';
    document.body.append(this.small);
    this.cube = new Cube3D(this.small, model);
    this.view = this.cube as unknown as { view: { yaw: number; pitch: number } };
  }

  /** `sway`: where the hands have the cube, in radians round a loop. */
  draw(g: CanvasRenderingContext2D, state: string, turn: (Turn & { fraction: number }) | null, sway: number) {
    this.view.view = { yaw: -0.5 + 0.18 * Math.sin(sway * 3), pitch: 0.95 + 0.1 * Math.sin(sway * 2) };
    this.cube.setState(state, turn);
    const wood = g.createLinearGradient(0, 0, 0, H);
    wood.addColorStop(0, '#8a5a3c');
    wood.addColorStop(1, '#5f3b27');
    g.fillStyle = wood;
    g.fillRect(0, 0, W, H);
    g.fillStyle = '#d9d4c8'; // paper, bright on purpose: the hardest thing to read over
    g.save();
    g.translate(770, 40);
    g.rotate(0.2);
    g.fillRect(0, 0, 230, 170);
    g.restore();
    g.fillStyle = '#23282b';
    g.beginPath();
    g.roundRect(70, 90, 700, 500, 26);
    g.fill();
    const x = 440 + 46 * Math.sin(sway), y = 320 + 20 * Math.sin(sway * 2);
    g.fillStyle = 'rgba(0,0,0,.4)';
    g.beginPath();
    g.ellipse(x + 14, y + 96, 118, 40, 0, 0, Math.PI * 2);
    g.fill();
    g.drawImage(this.small, x - 160, y - 160, 320, 320);
  }

  destroy() {
    this.cube.destroy();
    this.small.remove();
  }
}

function picture(canvas: HTMLCanvasElement) {
  canvas.width = W;
  canvas.height = H;
  return canvas.getContext('2d')!;
}

const LOOP = "R U R' U'".split(' '); // six times over is where it began
const PER_MOVE = 4; // frames: 7.5 turns a second

export async function sendFrames(model: CubeModel) {
  const total = 6 * LOOP.length * PER_MOVE;
  if (Number(await (await fetch('/camera/frames')).text()) >= total) return;
  const desk = new Desk(model);
  const out = document.createElement('canvas'), g = picture(out);
  let state = model.states(SOLVED, "F R U' B2 L D' F2 R2 U B'".split(' ')).pop()!;
  for (let n = 0; n < total; n++) {
    const move = model.parse(LOOP[Math.floor(n / PER_MOVE) % LOOP.length])!;
    desk.draw(g, state, { ...move, fraction: (n % PER_MOVE) / PER_MOVE }, (n / total) * Math.PI * 2);
    if (n % PER_MOVE === PER_MOVE - 1) state = model.apply(state, move);
    const jpeg = await new Promise<Blob | null>((done) => out.toBlob(done, 'image/jpeg', 0.75));
    if (jpeg) await fetch(`/camera/frames?n=${n}`, { method: 'POST', body: jpeg });
  }
  desk.destroy();
}

interface Shown { state: string; turn: (Turn & { fraction: number }) | null }

/** A solve's "video": has of HTMLVideoElement what the player uses. `at` gives the cube at a time of
 * the video. */
export class DeskVideo {
  currentTime = 0;
  playbackRate = 1;
  readonly readyState = 4;
  readonly seeking = false;
  private g: CanvasRenderingContext2D;
  private desk: Desk;
  private raf = 0;
  private last = 0;
  private drawn = -1;
  private playing = false;

  constructor(canvas: HTMLCanvasElement, model: CubeModel, public duration: number, private at: (v: number) => Shown) {
    this.g = picture(canvas);
    this.desk = new Desk(model);
    this.raf = requestAnimationFrame(this.frame);
  }

  get ended() { return this.currentTime >= this.duration; }

  private frame = (now: number) => {
    this.raf = requestAnimationFrame(this.frame);
    if (this.playing) this.currentTime = Math.min(this.duration, this.currentTime + ((now - this.last) / 1000) * this.playbackRate);
    this.last = now;
    const n = Math.round(this.currentTime * 30); // filmed at 30 frames a second
    if (n === this.drawn) return;
    this.drawn = n;
    const { state, turn } = this.at(n / 30);
    this.desk.draw(this.g, state, turn, n / 60);
  };

  play() {
    this.playing = true;
    this.last = performance.now();
    return Promise.resolve();
  }

  pause() { this.playing = false; }
  removeAttribute() {}
  load() {}

  destroy() {
    cancelAnimationFrame(this.raf);
    this.desk.destroy();
  }
}
