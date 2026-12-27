// What the server sends (docs/design/timer-app.md, "HTTP API").

export type Phase = 'idle' | 'scanning' | 'inspecting' | 'holding' | 'ready' | 'running' | 'stopped';
export type Penalty = '' | '+2' | 'DNF';
export type Seconds = number | 'DNF' | null | undefined;
export type HealStatus = 'queued' | 'reading' | 'healing' | 'verified' | 'unsure' | 'failed';
export type Step = 'reading' | 'healing' | 'verifying';

export interface Progress {
  stage: Step;
  step: Step;
  stages?: Step[];
  fraction: number;
  overall: number;
  text: string;
  elapsed: number;
  left: number;
}

export interface Queue {
  length: number;
  current: string | null;
  stage: Step | null;
  paused: boolean;
  progress?: Progress | null;
  queued?: { id: string; position: number; wait: number }[];
}

export interface Settings {
  inspection: boolean;
  hold_time: number;
  start_mode: 'scramble' | 'scan';
  solve_display: 'camera' | 'timer' | 'small_camera';
  camera: string | null;
  view: string;
  video_gb: number;
  heal_mode: 'manual' | 'auto' | null; // null: not asked yet, as manual
  theme: 'system' | 'light' | 'dark';
  glass: boolean; // false: solid panels
  reduce_motion: boolean; // true: always; false: as the Mac says
}

/** The solves' folder and the space its files take (`GET /api/storage`). */
export interface SolveStorage {
  folder: string;
  bytes: number;
  video_bytes: number;
}

export interface StartCheck {
  mode?: 'scramble' | 'scan';
  status?: 'waiting' | 'ok' | 'mismatch' | 'scanning' | 'unchecked';
  note?: string;
  scan?: { facelets?: (string | null)[]; faces?: Record<string, number>; message?: string } | null;
}

export interface Snapshot {
  phase: Phase;
  timer: {
    elapsed?: number;
    inspection?: number | null;
    inspection_penalty?: Penalty;
    result?: { time: number; penalty: Penalty } | null;
  };
  scramble: { text?: string; state?: string; can_prev?: boolean };
  check: StartCheck;
  live: {
    moves?: string[];
    tps?: number;
    up?: string | null;
    front?: string | null;
    fps?: number;
    camera?: string;
    camera_error?: string | null;
  };
  last_solve?: string | null;
  healing?: string[];
  queue?: Queue | null;
  settings?: Partial<Settings>;
  session?: string;
  errors?: string[];
}

export interface Summary {
  id: string;
  when: string;
  time: number | null;
  penalty: Penalty;
  moves: number;
  tps: number | null;
  solved: boolean | null;
  healed: boolean;
  healing: boolean;
  status: HealStatus | null;
  can_heal?: boolean;
  heal_stale?: boolean; // healed with other models than the current ones
  video: boolean;
}

export type Stats = { count?: number } & Partial<
  Record<
    | 'best' | 'worst' | 'mean' | 'ao5' | 'ao12' | 'ao50' | 'ao100'
    | 'best_ao5' | 'best_ao12' | 'best_ao50' | 'best_ao100',
    Seconds
  >
>;

export interface Session {
  id: string;
  name: string;
  count?: number;
}

export interface TimedMove {
  move: string;
  start: number;
  end: number;
}

export interface Change {
  kind: 'kept' | 'changed' | 'added' | 'removed';
  move: string | null;
  heard: string | null;
}

export interface Stage {
  name: string;
  start: number;
  end: number;
  moves: number;
  tps: number | null;
  recognition: number;
  range?: [number, number];
}

export interface Healing {
  status?: HealStatus;
  note?: string;
  source?: string;
  models?: string;
  retried?: boolean;
  read_error?: string;
  verification?: Record<string, unknown> | null;
}

/** A moment of a healed solve whose moves could be others, for the person to check against the
 * video (analytics/doubts.py). Seconds from the timer start; `first` to `last`: its moves. */
export type Mark = 'right' | 'wrong';
export interface Moment {
  start: number;
  end: number;
  first: number;
  last: number;
  mark: Mark | null;
}

export interface Detail extends Omit<Summary, 'video' | 'moves'> {
  record?: {
    start?: number | null;
    end?: number | null;
    scramble?: string;
    inspection?: number | null;
    start_check?: StartCheck | null;
    healing?: Healing | null;
  };
  held_state?: string | null;
  moves: TimedMove[];
  read?: TimedMove[] | null;
  changes?: Change[] | null;
  outcome?: { solved?: boolean | null; out_of_place?: number };
  stages?: Stage[] | null;
  doubts?: { moments: Moment[]; wide: number } | null; // `wide`: share of the moves in long stretches
  stats?: {
    stm?: number; etm?: number; htm?: number; qtm?: number;
    tps?: number; solve_tps?: number; execution_tps?: number;
    move_time?: number; pauses?: unknown[]; pause_time?: number; longest_pause?: number;
  };
  video?: string | null;
  video_offset?: number | null; // seconds of video before the timer started
  video_frames?: { count: number; marks: [number, number][] } | null; // when its frames were taken
  scramble?: string;
  start_check?: StartCheck | null;
  heal_why_not?: string | null;
}

/** What a solve was made of (analytics/breakdown.py); seconds from the timer start. */
export interface Parts {
  stages: { start: number; end: number; look: number | null; moves: number }[]; // Cross to PLL
  pauses: [number, number][];
  oll: string | null; // "skip", or null for a case not known
  pll: string | null;
  cross_best: number;
  rotations: number;
}

/** A solve as the analytics page takes it (`GET /api/analytics`). */
export interface Analysed {
  id: string;
  when: string;
  time: number;
  penalty: Penalty;
  status: HealStatus | null;
  inspection: number | null;
  can_heal: boolean;
  ao5: Seconds;
  ao12: Seconds;
  parts: Parts | null;
}

export type CaseKind = 'oll' | 'pll';

export interface Analytics {
  session: string;
  solves: Analysed[]; // oldest first
  cases: Record<CaseKind, Record<string, Record<'U' | 'F' | 'R' | 'B' | 'L', string>>>;
}

declare global {
  interface Window {
    MLCUBE_MOCK?: { camera: string }; // set by ?mock (mock/mock.js)
    FASTQUBES_APP?: boolean; // the page is in the Mac app (native/app)
  }
}
