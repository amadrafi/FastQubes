// How the page looks: light or dark, glass or solid, how much moves. Chosen in Settings (kept by the
// engine: the page's address, and with it what a browser would keep, changes with every start), or
// as the Mac says. The styles read it from the page's root (app.css, `[data-theme]` ...).

import type { Settings } from './types';

type Look = Pick<Settings, 'theme' | 'glass' | 'reduce_motion'>;
let look: Look = { theme: 'system', glass: true, reduce_motion: false };

const asks = (query: string) => (typeof matchMedia === 'function' ? matchMedia(`(${query})`) : null);
const dark = asks('prefers-color-scheme: dark'), still = asks('prefers-reduced-motion: reduce'), solid = asks('prefers-reduced-transparency: reduce');
/** Apple's own glass, where the window allows it (native/app; docs/design/ui-refresh.md). */
const native = typeof CSS !== 'undefined' && !!CSS.supports?.('-apple-visual-effect', '-apple-system-glass-material');

export const reduced = () => look.reduce_motion || !!still?.matches;

let told = '';

export function applyLook(next: Partial<Look> = {}) {
  look = { ...look, ...next };
  const d = document.documentElement.dataset;
  d.theme = look.theme !== 'system' ? look.theme : dark && !dark.matches ? 'light' : 'dark';
  d.glass = !look.glass || solid?.matches ? 'solid' : native ? 'native' : 'css';
  d.motion = reduced() ? 'reduced' : 'full';
  dispatchEvent(new Event('look'));
  const tell = `fastqubes:look-${look.theme}-${d.theme}`;
  if (window.FASTQUBES_APP && tell !== told) location.href = told = tell; // for the window's own top (main.rs); nothing opens
}

export function watchLook() {
  for (const query of [dark, still, solid]) query?.addEventListener('change', () => applyLook());
  applyLook();
}
