// What the reader chose of the look: light or dark, how much glass, how much motion. Kept in the
// browser, not with the timer's settings: this is a prototype.

export interface Look {
  theme: 'system' | 'light' | 'dark';
  glass: 'auto' | 'css' | 'solid';
  motion: 'system' | 'reduced';
}

const KEY = 'fastqubes-prototype-look';
const asked = new URLSearchParams(location.search); // ?theme=light&glass=css&motion=reduced
let look: Look = { theme: 'system', glass: 'auto', motion: 'system' };
try {
  look = { ...look, ...JSON.parse(localStorage.getItem(KEY) || '{}') };
} catch {
  /* the defaults do */
}
for (const key of ['theme', 'glass', 'motion'] as const) if (asked.has(key)) look = { ...look, [key]: asked.get(key) };

const dark = matchMedia('(prefers-color-scheme: dark)');
const still = matchMedia('(prefers-reduced-motion: reduce)');
const clear = matchMedia('(prefers-reduced-transparency: reduce)');
// Apple's own glass, where the window allows it (window/main.swift; docs/design/ui-refresh.md).
export const NATIVE = CSS.supports('-apple-visual-effect', '-apple-system-glass-material');

const listeners = new Set<() => void>();
export const subscribe = (f: () => void) => {
  listeners.add(f);
  return () => void listeners.delete(f);
};
export const getLook = () => look;
export const reduced = () => look.motion === 'reduced' || still.matches;

function apply() {
  const d = document.documentElement.dataset;
  d.theme = look.theme === 'system' ? (dark.matches ? 'dark' : 'light') : look.theme;
  d.glass = look.glass === 'solid' || clear.matches ? 'solid' : look.glass === 'auto' && NATIVE ? 'native' : 'css';
  d.motion = reduced() ? 'reduced' : 'full';
  dispatchEvent(new Event('look'));
}

export function setLook(part: Partial<Look>) {
  look = { ...look, ...part };
  localStorage.setItem(KEY, JSON.stringify(look));
  apply();
  for (const f of listeners) f();
}

for (const query of [dark, still, clear]) query.addEventListener('change', apply);
apply();
