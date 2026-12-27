// The room's light: the cube's top face, as large as the window and out of focus. It gives the glass
// something to bend, and says the timer's state to the corner of the eye. Painted into a tiny canvas
// that the browser scales up (which blurs it for nothing), and only while its colours change.

import { PALETTE } from './cube3d';
import { reduced } from './look';

const W = 96, H = 60;
const ROUND = 0.2;
type Rgb = [number, number, number];

let ctx: CanvasRenderingContext2D | null = null;
let image: ImageData;
const glow = new Float32Array(W * H * 9); // what each sticker gives to each pixel's colour
const bright = new Float32Array(W * H); // and how bright the pixel is

const rgb = (hex: string): Rgb => {
  const v = parseInt(hex.slice(1), 16);
  return [(v >> 16) & 255, (v >> 8) & 255, v & 255];
};
let shown: Rgb[] = Array.from({ length: 9 }, () => [0, 0, 0]);
let raf = 0;
let wanted = '';

const smooth = (x: number) => {
  const t = Math.max(0, Math.min(1, x));
  return t * t * (3 - 2 * t);
};

/** Three stickers fill the window's long side, a little over; the short side crops them. Each glows
 * into its neighbours; the seams between them stay a little darker, so that it is still a cube. */
function measure() {
  const w = innerWidth, h = innerHeight, size = (Math.max(w, h) * 1.08) / 3;
  for (let y = 0; y < H; y++)
    for (let x = 0; x < W; x++) {
      const k = y * W + x;
      const u = (((x + 0.5) / W) * w - w / 2) / size + 1.5, v = (((y + 0.5) / H) * h - h / 2) / size + 1.5;
      let sum = 0;
      for (let i = 0; i < 9; i++) {
        const a = u - (i % 3) - 0.5, b = v - Math.floor(i / 3) - 0.5;
        sum += glow[k * 9 + i] = Math.exp(-(a * a + b * b) / 0.16);
      }
      for (let i = 0; i < 9; i++) glow[k * 9 + i] /= sum;
      const i = Math.max(0, Math.min(2, Math.floor(u))), j = Math.max(0, Math.min(2, Math.floor(v)));
      const a = Math.max(0, Math.abs(u - i - 0.5) - ROUND), b = Math.max(0, Math.abs(v - j - 0.5) - ROUND);
      const inside = smooth((0.5 - Math.hypot(a, b) - ROUND) / (0.5 - ROUND));
      const calm = 1 - 0.45 * Math.exp(-((u - 1.5) ** 2 / 0.25 + (v - 1.28) ** 2 / 0.1)); // behind the time
      bright[k] = (0.3 + 0.7 * inside) * calm;
    }
}

function paint() {
  if (!ctx) return;
  const light = document.documentElement.dataset.theme === 'light';
  const base = light ? [232, 234, 238] : [12, 13, 16];
  const most = light ? 0.52 : 0.52;
  const d = image.data;
  for (let k = 0; k < W * H; k++) {
    let r = 0, g = 0, b = 0;
    for (let i = 0; i < 9; i++) {
      const w = glow[k * 9 + i], c = shown[i];
      r += c[0] * w;
      g += c[1] * w;
      b += c[2] * w;
    }
    const a = bright[k] * most;
    d[k * 4] = base[0] + (r - base[0]) * a;
    d[k * 4 + 1] = base[1] + (g - base[1]) * a;
    d[k * 4 + 2] = base[2] + (b - base[2]) * a;
    d[k * 4 + 3] = 255;
  }
  ctx.putImageData(image, 0, 0);
}

/** Turns the light to nine facelets (letters). `ms`: how long a sticker takes; `wave`: how much later
 * each step along the diagonal starts. */
export function shine(facelets: string, { ms = 360, wave = 0 } = {}) {
  if (facelets === wanted) return;
  wanted = facelets;
  const from = shown, to = [...facelets].map((f) => rgb(PALETTE[f] || '#555555'));
  if (reduced()) [ms, wave] = [0, 0];
  const began = performance.now();
  cancelAnimationFrame(raf);
  const step = (now: number) => {
    let busy = false;
    shown = to.map((c, i) => {
      const t = ms ? (now - began - wave * ((i % 3) + Math.floor(i / 3))) / ms : 1;
      if (t < 1) busy = true;
      const p = smooth(t);
      return c.map((v, k) => from[i][k] + (v - from[i][k]) * p) as Rgb;
    });
    paint();
    if (busy) raf = requestAnimationFrame(step);
  };
  step(began);
}

/** From here on it is seen: `canvas` lies behind the page (index.html). */
export function lightUp(canvas: HTMLCanvasElement) {
  canvas.width = W;
  canvas.height = H;
  ctx = canvas.getContext('2d')!;
  image = ctx.createImageData(W, H);
  measure();
  paint();
  addEventListener('resize', () => {
    measure();
    paint();
  });
  addEventListener('look', paint); // light or dark
}
