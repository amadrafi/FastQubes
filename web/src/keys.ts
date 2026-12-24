// Keyboard and mouse: the timer's presses, and the shortcuts of both views (components/shortcuts.tsx
// lists them).

import { deleteSolve, go, importSolves, isPressed, onBlur, openAnalytics, openSolve, route, scramble, send, setPenalty } from './actions';
import { closeTopModal, modalOpen } from './components/dialogs';
import { openSettings } from './components/settings';
import { openShortcuts } from './components/shortcuts';
import type { Player } from './player';
import { get, inFocus, isIdle, neighbours, phaseOf, set, toAsk } from './store';
import type { Penalty } from './types';
import { wakeAudio } from './voice';

/** The open solve page's player: it takes the keys the page itself does not. */
export const page: { player: Player | null } = { player: null };

const PENALTIES: Penalty[] = ['', '+2', 'DNF'];
const MODIFIERS = ['Shift', 'Control', 'Alt', 'Meta', 'CapsLock'];
let stopKey: string | null = null; // the key that stopped the timer, released later

function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable || target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  return target instanceof HTMLInputElement && !['checkbox', 'radio', 'range', 'button', 'submit'].includes(target.type);
}

/** Ctrl 1 2 3 and Ctrl Z, on the solve `id`. */
function solveKeys(e: KeyboardEvent, id: string | null | undefined): boolean {
  if (!id || !e.ctrlKey) return false;
  const penalty = PENALTIES['123'.indexOf(e.key)];
  if (e.key.length === 1 && penalty !== undefined) void setPenalty(id, penalty);
  else if (e.key.toLowerCase() === 'z') void deleteSolve(id);
  else return false;
  e.preventDefault();
  return true;
}

function onKeyDown(e: KeyboardEvent) {
  wakeAudio();
  if (isTyping(e.target) || toAsk(get())) return; // the welcome screen's choices take their own keys
  if (modalOpen()) {
    // Dialogs handle their own keys; this catches Escape when focus has left the dialog.
    if (e.key === 'Escape') closeTopModal();
    else if (e.key === '?') {
      e.preventDefault();
      closeTopModal();
    }
    return;
  }
  if (e.key === '?' || (e.key === '/' && e.shiftKey)) {
    e.preventDefault();
    return openShortcuts();
  }
  if (e.key === ',' && !e.metaKey && !e.ctrlKey) {
    e.preventDefault();
    return void openSettings();
  }
  const s = get();
  if (s.menu) { // the menu has its own keys
    if (e.key === 'Escape') set({ menu: false });
    return;
  }

  // A shortcut is meant for the page, not for the button a mouse click left the focus on.
  const focused = document.activeElement;
  if (focused instanceof HTMLButtonElement && !['Tab', 'Enter', ...MODIFIERS].includes(e.key)) focused.blur();
  if (s.route.view === 'timer') return onTimer(e);
  if (isAnalytics(e)) return openAnalytics();
  if (s.route.view === 'solve') return onSolvePage(e, s.route.id);
  if (e.key === 'Escape') go('#/');
}

const isAnalytics = (e: KeyboardEvent) => e.key.toLowerCase() === 'a' && !e.metaKey && !e.ctrlKey && !e.altKey;

function onSolvePage(e: KeyboardEvent, id: string | null) {
  if (solveKeys(e, id)) return;
  if (e.key === 'Escape') return go('#/');
  if (e.key === 'ArrowUp' || e.key === 'ArrowDown') {
    e.preventDefault();
    const nb = neighbours(get(), id);
    const next = e.key === 'ArrowUp' ? nb.newer : nb.older;
    if (next) openSolve(next);
    return;
  }
  page.player?.onKey(e);
}

function onTimer(e: KeyboardEvent) {
  const s = get();
  if (phaseOf(s) === 'running') {
    if (MODIFIERS.includes(e.key) || e.repeat) return;
    e.preventDefault();
    stopKey = e.code;
    return send('press');
  }
  if (e.code === 'Space') {
    e.preventDefault();
    if (document.activeElement instanceof HTMLElement) document.activeElement.blur();
    if (!e.repeat) send('press');
    return;
  }
  // Cancels inspection or a hold; while waiting, the server starts the start check again.
  if (e.key === 'Escape') return send('escape');
  if (!isIdle(s)) return;
  if (isAnalytics(e)) return openAnalytics();
  if ((e.key === 'ArrowLeft' || e.key === 'ArrowRight') && !e.metaKey) {
    e.preventDefault();
    return void scramble(e.key === 'ArrowLeft' ? 'prev' : 'next');
  }
  solveKeys(e, s.snap?.last_solve || s.solves[0]?.id);
}

function onKeyUp(e: KeyboardEvent) {
  if (stopKey && e.code === stopKey) {
    stopKey = null;
    send('release');
    e.preventDefault();
    return;
  }
  if (e.code !== 'Space' || toAsk(get()) || get().route.view !== 'timer' || modalOpen() || isTyping(e.target)) return;
  e.preventDefault();
  if (isPressed()) send('release');
}

let pointer: number | null = null;

function onPointerDown(e: PointerEvent) {
  wakeAudio();
  if (toAsk(get())) return;
  const at = e.target instanceof Element ? e.target : null;
  if (get().menu && !at?.closest('.menu, .session-btn')) set({ menu: false });
  if (get().route.view !== 'timer' || modalOpen() || e.button !== 0) return;
  if (!at?.closest('.timer-area') && !inFocus(get())) return;
  if (at?.closest('button, a, input, select, .last-actions, .menu')) return;
  e.preventDefault();
  pointer = e.pointerId;
  send('press');
}

function onPointerUp(e: PointerEvent) {
  if (pointer === null || e.pointerId !== pointer) return;
  pointer = null;
  send('release');
}

export function listen() {
  document.addEventListener('keydown', onKeyDown);
  document.addEventListener('keyup', onKeyUp);
  document.addEventListener('pointerdown', onPointerDown);
  document.addEventListener('pointerup', onPointerUp);
  document.addEventListener('pointercancel', onPointerUp);
  window.addEventListener('blur', onBlur);
  window.addEventListener('hashchange', route);
  // From the Mac app's menu (native/app/src/main.rs).
  window.addEventListener('fastqubes:settings', () => !toAsk(get()) && void openSettings());
  window.addEventListener('fastqubes:shortcuts', () => !toAsk(get()) && !modalOpen() && openShortcuts());
  window.addEventListener('fastqubes:import', (e) => void importSolves((e as CustomEvent<string>).detail));
}
