// The cube: its rules come from the server (GET /api/cube), drawing is a canvas 2D painter.
//
// Model (contract "Cube model"): 54 facelets in Kociemba URFDLB order, each with the centre
// of its piece (x right, y up, z front, values -1/0/1) and its outward normal. A move turns
// the pieces whose position·axis is in `layers`; one clockwise quarter turn is -90 degrees
// about `axis` and moves facelet i to perm[i].

// Western scheme, named as the scan names faces (U white, R red, F green, D yellow, L orange,
// B blue); tuned for a dark page rather than the pure colours the model carries.
export const PALETTE: Record<string, string> = {
  U: '#ecebe6',
  R: '#d8433d',
  F: '#2b9e5f',
  D: '#e8c53a',
  L: '#ea7826',
  B: '#2d66c9',
};

type Vec = number[];
type Mat = number[];

export interface CubeJson {
  faces?: string;
  colours?: Record<string, string>;
  positions: Vec[];
  normals: Vec[];
  moves: Record<string, { axis: Vec; layers: number[]; perm: number[] }>;
}

export interface Turn {
  base: string;
  turns: number; // clockwise quarter turns
}

const MOVE_RE = /^([RLUDFB]w|[RLUDFBrludfbMESxyz])(2'?|')?$/;

export class CubeModel {
  colours: Record<string, string>;
  positions: Vec[];
  normals: Vec[];
  moves: CubeJson['moves'];

  constructor(json: CubeJson) {
    this.colours = json.colours || {};
    this.positions = json.positions;
    this.normals = json.normals;
    this.moves = json.moves;
  }

  // "R'" -> {base: "R", turns: 3}; null for anything the model does not know.
  parse(text: string | null | undefined): Turn | null {
    const m = MOVE_RE.exec(String(text).trim());
    if (!m) return null;
    let base = m[1];
    if (base.length === 1 && 'rludfb'.includes(base)) base = base.toUpperCase() + 'w';
    if (!this.moves[base]) return null;
    const turns = m[2] === "'" ? 3 : m[2] ? 2 : 1;
    return { base, turns };
  }

  apply(state: string, text: string | Turn | null): string {
    const mv = typeof text === 'string' ? this.parse(text) : text;
    if (!mv) return state;
    const perm = this.moves[mv.base].perm;
    let chars = Array.from(state);
    for (let t = 0; t < mv.turns; t++) {
      const next = chars.slice();
      for (let i = 0; i < 54; i++) next[perm[i]] = chars[i];
      chars = next;
    }
    return chars.join('');
  }

  // states[k]: the cube after the first k moves.
  states(start: string, moves: (string | Turn | null)[]): string[] {
    const out = [start];
    for (const m of moves) out.push(this.apply(out[out.length - 1], m));
    return out;
  }

  colour(letter: string): string {
    return PALETTE[letter] || this.colours[letter] || '#555';
  }
}

// ---- small vector helpers -------------------------------------------------------------------

const dot = (a: Vec, b: Vec) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

function mul(m: Mat, v: Vec): Vec {
  return [
    m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
    m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
    m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  ];
}

function matmul(a: Mat, b: Mat): Mat {
  const o: Mat = new Array(9);
  for (let r = 0; r < 3; r++)
    for (let c = 0; c < 3; c++)
      o[r * 3 + c] = a[r * 3] * b[c] + a[r * 3 + 1] * b[3 + c] + a[r * 3 + 2] * b[6 + c];
  return o;
}

// Right-handed rotation by `angle` radians about the unit vector k (Rodrigues).
function rotation(k: Vec, angle: number): Mat {
  const c = Math.cos(angle), s = Math.sin(angle), t = 1 - c;
  const [x, y, z] = k;
  return [
    t * x * x + c, t * x * y - s * z, t * x * z + s * y,
    t * x * y + s * z, t * y * y + c, t * y * z - s * x,
    t * x * z - s * y, t * y * z + s * x, t * z * z + c,
  ];
}

const IDENTITY = [1, 0, 0, 0, 1, 0, 0, 0, 1];
const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];

function tangents(n: Vec): [Vec, Vec] {
  if (n[0]) return [[0, 1, 0], [0, 0, 1]];
  if (n[1]) return [[1, 0, 0], [0, 0, 1]];
  return [[1, 0, 0], [0, 1, 0]];
}

function shadeHex(hex: string, k: number): string {
  const v = parseInt(hex.slice(1), 16);
  const r = Math.min(255, Math.round(((v >> 16) & 255) * k));
  const g = Math.min(255, Math.round(((v >> 8) & 255) * k));
  const b = Math.min(255, Math.round((v & 255) * k));
  return `rgb(${r},${g},${b})`;
}

// ---- the view -------------------------------------------------------------------------------

const HALF = 0.485; // half the size of a piece: the gap between pieces is 0.03
const INSET = 0.075; // sticker inset from the piece's edge
const ROUND = 0.2; // sticker corner rounding, as a share of its side
const EYE = 11; // camera distance from the cube's centre, piece units
const LIGHT = (() => {
  const l = [-0.35, 0.65, 0.68];
  const n = Math.hypot(...l);
  return l.map((v) => v / n);
})();

// Seen from the solver's side: U on top, F front-left, R front-right.
export const DEFAULT_VIEW = { yaw: -0.62, pitch: 0.5 };

export const SOLVED = 'UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB';

interface Cubie {
  c: Vec;
  stickers: { i: number; n: Vec }[];
}

export class Cube3D {
  private ctx: CanvasRenderingContext2D;
  private state = SOLVED;
  private turn: (Turn & { fraction: number }) | null = null; // the move under way
  private view = { ...DEFAULT_VIEW };
  private cubies: Cubie[] = [];
  private resize: ResizeObserver;
  private gone = new AbortController();

  constructor(private canvas: HTMLCanvasElement, private model: CubeModel) {
    this.ctx = canvas.getContext('2d')!;
    for (let x = -1; x <= 1; x++)
      for (let y = -1; y <= 1; y++)
        for (let z = -1; z <= 1; z++) if (x || y || z) this.cubies.push({ c: [x, y, z], stickers: [] });
    const index = new Map(this.cubies.map((q) => [q.c.join(','), q]));
    model.positions.forEach((p, i) => index.get(p.join(','))?.stickers.push({ i, n: model.normals[i] }));
    this.bindDrag();
    this.resize = new ResizeObserver(() => this.draw());
    this.resize.observe(canvas);
  }

  setState(state: string, turn: (Turn & { fraction: number }) | null = null) {
    this.state = state;
    this.turn = turn;
    this.draw();
  }

  resetView() {
    this.view = { ...DEFAULT_VIEW };
    this.draw();
  }

  destroy() {
    this.resize.disconnect();
    this.gone.abort();
  }

  private bindDrag() {
    const cv = this.canvas;
    const { signal } = this.gone;
    let last: [number, number] | null = null;
    cv.addEventListener('pointerdown', (e) => {
      if (e.button !== 0) return;
      last = [e.clientX, e.clientY];
      cv.setPointerCapture(e.pointerId);
      cv.classList.add('dragging');
    }, { signal });
    cv.addEventListener('pointermove', (e) => {
      if (!last) return;
      const dx = e.clientX - last[0], dy = e.clientY - last[1];
      last = [e.clientX, e.clientY];
      this.view.yaw += dx * 0.01;
      this.view.pitch = Math.max(-1.45, Math.min(1.45, this.view.pitch + dy * 0.01));
      this.draw();
    }, { signal });
    const end = () => {
      last = null;
      cv.classList.remove('dragging');
    };
    cv.addEventListener('pointerup', end, { signal });
    cv.addEventListener('pointercancel', end, { signal });
    cv.addEventListener('dblclick', () => this.resetView(), { signal });
  }

  draw() {
    const cv = this.canvas, ctx = this.ctx;
    const w = cv.clientWidth, h = cv.clientHeight;
    if (!w || !h) return;
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.round(w * dpr) || cv.height !== Math.round(h * dpr)) {
      cv.width = Math.round(w * dpr);
      cv.height = Math.round(h * dpr);
    }
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const view = matmul(rotation([1, 0, 0], this.view.pitch), rotation([0, 1, 0], this.view.yaw));
    const r = 2.62; // radius of the sphere around the cube, also mid-turn
    const f = (Math.min(w, h) / 2) * 0.9 * Math.sqrt(EYE * EYE - r * r) / r;
    const cx = w / 2, cy = h / 2;
    const project = (p: Vec): Vec => {
      const d = EYE - p[2];
      return [cx + (f * p[0]) / d, cy - (f * p[1]) / d];
    };

    // The turning layers and their rotation, if a move is under way.
    let axis: Vec | null = null, layers: number[] = [], spin = IDENTITY;
    if (this.turn) {
      const mv = this.model.moves[this.turn.base];
      if (mv) {
        axis = mv.axis;
        layers = mv.layers;
        const quarter = this.turn.turns === 3 ? 1 : -this.turn.turns; // clockwise is negative
        spin = rotation(axis, quarter * (Math.PI / 2) * this.turn.fraction);
      }
    }
    const turning = (c: Vec) => axis && layers.includes(dot(c, axis));
    const turned = matmul(view, spin);

    // Painter's order: slabs across the turning axis far to near (each stays inside its slab
    // while it turns), then pieces in a slab far to near; faces of a piece are culled.
    const eyeBody = mul([view[0], view[3], view[6], view[1], view[4], view[7], view[2], view[5], view[8]], [0, 0, EYE]);
    const groups = new Map<number, Cubie[]>();
    for (const q of this.cubies) {
      const key = axis ? dot(q.c, axis) : 0;
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key)!.push(q);
    }
    const eAxis = axis ? dot(eyeBody, axis) : 0;
    const order = [...groups.keys()].sort((a, b) => Math.abs(b - eAxis) - Math.abs(a - eAxis));

    for (const key of order) {
      const items = groups.get(key)!.map((q) => {
        const m = turning(q.c) ? turned : view;
        const centre = mul(m, q.c);
        const dx = centre[0], dy = centre[1], dz = centre[2] - EYE;
        return { q, m, centre, dist: dx * dx + dy * dy + dz * dz };
      });
      items.sort((a, b) => b.dist - a.dist);
      for (const it of items) this.drawCubie(it, project);
    }
  }

  private drawCubie({ q, m, centre }: { q: Cubie; m: Mat; centre: Vec }, project: (p: Vec) => Vec) {
    const ctx = this.ctx;
    for (const n of DIRS) {
      const nv = mul(m, n);
      const fc = [centre[0] + nv[0] * HALF, centre[1] + nv[1] * HALF, centre[2] + nv[2] * HALF];
      // visible when the eye is in front of the face
      if (nv[0] * -fc[0] + nv[1] * -fc[1] + nv[2] * (EYE - fc[2]) <= 0) continue;
      const light = 0.55 + 0.45 * Math.max(0, dot(nv, LIGHT));
      const [u, v] = tangents(n);
      const uv = mul(m, u), vv = mul(m, v);
      const corner = (a: number, b: number, s: number) => project([
        fc[0] + (uv[0] * a + vv[0] * b) * s,
        fc[1] + (uv[1] * a + vv[1] * b) * s,
        fc[2] + (uv[2] * a + vv[2] * b) * s,
      ]);
      const quad = [corner(-1, -1, HALF), corner(1, -1, HALF), corner(1, 1, HALF), corner(-1, 1, HALF)];
      ctx.beginPath();
      ctx.moveTo(quad[0][0], quad[0][1]);
      for (let k = 1; k < 4; k++) ctx.lineTo(quad[k][0], quad[k][1]);
      ctx.closePath();
      ctx.fillStyle = shadeHex('#161616', light);
      ctx.fill();
      ctx.strokeStyle = shadeHex('#0a0a0a', 1);
      ctx.lineWidth = 0.6;
      ctx.stroke();

      const st = q.stickers.find((s) => s.n[0] === n[0] && s.n[1] === n[1] && s.n[2] === n[2]);
      if (!st) continue;
      const s = HALF - INSET;
      const pts = [corner(-1, -1, s), corner(1, -1, s), corner(1, 1, s), corner(-1, 1, s)];
      roundedQuad(ctx, pts, ROUND);
      ctx.fillStyle = shadeHex(this.model.colour(this.state[st.i]), 0.62 + 0.42 * Math.max(0, dot(nv, LIGHT)));
      ctx.fill();
    }
  }
}

function lerp(a: Vec, b: Vec, t: number): [number, number] {
  return [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
}

// A projected quad with each corner rounded by a quadratic curve.
function roundedQuad(ctx: CanvasRenderingContext2D, p: Vec[], r: number) {
  ctx.beginPath();
  ctx.moveTo(...lerp(p[0], p[1], r));
  for (let k = 1; k <= 4; k++) {
    const c = p[k % 4], prev = p[k - 1], next = p[(k + 1) % 4];
    ctx.lineTo(...lerp(c, prev, r));
    ctx.quadraticCurveTo(c[0], c[1], ...lerp(c, next, r));
  }
  ctx.closePath();
}
