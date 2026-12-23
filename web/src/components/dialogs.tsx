// Dialogs and toasts: opened from anywhere, drawn by <Dialogs/> and <Toasts/>.

import { type ReactNode, useEffect, useRef, useState } from 'react';
import { get, set, useStore, type Dialog } from '../store';

let serial = 0;

export const modalOpen = () => get().dialogs.length > 0;

export function closeTopModal() {
  get().dialogs.at(-1)?.close();
}

/** Opens a dialog; resolves with what it was closed with (undefined: dismissed). */
export function openModal<T>(
  render: (close: (value?: T) => void) => ReactNode,
  { label, width = 420 }: { label: string; width?: number },
): Promise<T | undefined> {
  return new Promise((resolve) => {
    const key = ++serial;
    const close = (value?: unknown) => {
      if (!get().dialogs.some((d) => d.key === key)) return;
      set({ dialogs: get().dialogs.filter((d) => d.key !== key) });
      resolve(value as T | undefined);
    };
    set({ dialogs: [...get().dialogs, { key, label, width, close, render: () => render(close) }] });
  });
}

export function toast(text: string, kind = '') {
  const key = ++serial;
  set({ toasts: [...get().toasts, { key, text, kind }] });
  setTimeout(() => set({ toasts: get().toasts.filter((t) => t.key !== key) }), 3500);
}

export function confirmDialog(q: { title: string; body?: string; confirm?: string }): Promise<boolean> {
  return openModal<boolean>(
    (close) => (
      <div className="dialog">
        <h2 className="dialog-title">{q.title}</h2>
        {q.body && <p className="dialog-body">{q.body}</p>}
        <div className="dialog-actions">
          <button className="btn" onClick={() => close(false)}>Cancel</button>
          <button className="btn danger" data-autofocus onClick={() => close(true)}>{q.confirm || 'Delete'}</button>
        </div>
      </div>
    ),
    { label: q.title, width: 400 },
  ).then((v) => v === true);
}

export function promptDialog(q: { title: string; value?: string; placeholder?: string; confirm?: string }): Promise<string | undefined> {
  return openModal<string>((close) => <Prompt {...q} close={close} />, { label: q.title, width: 380 });
}

function Prompt({ title, value = '', placeholder = '', confirm = 'Save', close }: {
  title: string; value?: string; placeholder?: string; confirm?: string; close: (v?: string) => void;
}) {
  const [text, setText] = useState(value);
  const submit = () => {
    if (text.trim()) close(text.trim());
  };
  return (
    <div className="dialog">
      <h2 className="dialog-title">{title}</h2>
      <input className="input" type="text" maxLength={60} spellCheck={false} data-autofocus placeholder={placeholder}
        value={text} onChange={(e) => setText(e.target.value)} onFocus={(e) => e.target.select()}
        onKeyDown={(e) => {
          if (e.key !== 'Enter') return;
          e.preventDefault();
          submit();
        }} />
      <div className="dialog-actions">
        <button className="btn" onClick={() => close()}>Cancel</button>
        <button className="btn primary" onClick={submit}>{confirm}</button>
      </div>
    </div>
  );
}

const FOCUSABLE = 'button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), [tabindex="0"]';

function Modal({ dialog }: { dialog: Dialog }) {
  const box = useRef<HTMLDivElement>(null);
  useEffect(() => {
    const before = document.activeElement;
    (box.current?.querySelector<HTMLElement>('[data-autofocus]') || box.current)?.focus({ preventScroll: true });
    return () => {
      if (before instanceof HTMLElement && before.isConnected) before.focus({ preventScroll: true });
    };
  }, []);
  const onKeyDown = (e: React.KeyboardEvent) => {
    if (e.key === 'Escape') {
      e.preventDefault();
      e.stopPropagation();
      dialog.close();
    } else if (e.key === 'Tab') { // Tab stays inside
      const items = [...(box.current?.querySelectorAll<HTMLElement>(FOCUSABLE) || [])];
      const [from, to] = e.shiftKey ? [items[0], items.at(-1)] : [items.at(-1), items[0]];
      if (from && document.activeElement === from) {
        e.preventDefault();
        to?.focus();
      }
    }
  };
  return (
    <div className="backdrop" onPointerDown={(e) => e.target === e.currentTarget && dialog.close()}>
      <div ref={box} className="modal" role="dialog" aria-modal="true" aria-label={dialog.label} tabIndex={-1}
        style={{ width: dialog.width }} onKeyDown={onKeyDown}>
        {dialog.render()}
      </div>
    </div>
  );
}

export function Dialogs() {
  return useStore((s) => s.dialogs).map((d) => <Modal key={d.key} dialog={d} />);
}

export function Toasts() {
  const toasts = useStore((s) => s.toasts);
  return (
    <div className="toasts" role="status">
      {toasts.map((t) => <div key={t.key} className={`toast ${t.kind}`}>{t.text}</div>)}
    </div>
  );
}
