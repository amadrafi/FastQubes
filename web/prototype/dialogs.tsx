// Dialogs and toasts for the shipping page's own calls (src/components/dialogs.tsx has the same
// functions), drawn with Base UI: focus, Escape and the way out are its business.

import { Dialog as Base } from '@base-ui/react/dialog';
import { Toast } from '@base-ui/react/toast';
import { type ReactNode, useState } from 'react';
import { Icon } from '../src/components/bits';
import { get, set, useStore, type Dialog } from '../src/store';

let serial = 0;

export const modalOpen = () => get().dialogs.length > 0;

export function closeTopModal() {
  get().dialogs.at(-1)?.close();
}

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

export function confirmDialog(q: { title: string; body?: string; confirm?: string }): Promise<boolean> {
  return openModal<boolean>((close) => (
    <div className="dialog">
      <h2 className="dialog-title">{q.title}</h2>
      {q.body && <p className="dialog-body">{q.body}</p>}
      <div className="dialog-actions">
        <button className="btn" onClick={() => close(false)}>Cancel</button>
        <button className="btn danger" data-autofocus onClick={() => close(true)}>{q.confirm || 'Delete'}</button>
      </div>
    </div>
  ), { label: q.title, width: 400 }).then((v) => v === true);
}

export function promptDialog(q: { title: string; value?: string; placeholder?: string; confirm?: string }): Promise<string | undefined> {
  return openModal<string>((close) => <Prompt {...q} close={close} />, { label: q.title, width: 380 });
}

function Prompt({ title, value = '', placeholder = '', confirm = 'Save', close }: {
  title: string; value?: string; placeholder?: string; confirm?: string; close: (v?: string) => void;
}) {
  const [text, setText] = useState(value);
  return (
    <form className="dialog" onSubmit={(e) => {
      e.preventDefault();
      if (text.trim()) close(text.trim());
    }}>
      <h2 className="dialog-title">{title}</h2>
      <input className="input" type="text" maxLength={60} spellCheck={false} data-autofocus placeholder={placeholder} aria-label={title}
        value={text} onChange={(e) => setText(e.target.value)} onFocus={(e) => e.target.select()} />
      <div className="dialog-actions">
        <button type="button" className="btn" onClick={() => close()}>Cancel</button>
        <button type="submit" className="btn primary">{confirm}</button>
      </div>
    </form>
  );
}

function Modal({ dialog, open, gone }: { dialog: Dialog; open: boolean; gone: () => void }) {
  const [box, setBox] = useState<HTMLElement | null>(null);
  return (
    <Base.Root open={open} onOpenChange={(now) => !now && dialog.close()} onOpenChangeComplete={(now) => !now && gone()}>
      <Base.Portal>
        <Base.Backdrop className="backdrop" />
        <Base.Popup ref={setBox} className="modal glass" aria-label={dialog.label} style={{ width: dialog.width }}
          initialFocus={() => box?.querySelector<HTMLElement>('[data-autofocus]') || box}>
          {dialog.render()}
        </Base.Popup>
      </Base.Portal>
    </Base.Root>
  );
}

/** Those open, and those on their way out. */
export function Dialogs() {
  const open = useStore((s) => s.dialogs);
  const [shown, setShown] = useState<Dialog[]>([]);
  const all = [...shown.filter((d) => !open.some((o) => o.key === d.key)), ...open];
  if (all.length !== shown.length || all.some((d, i) => d !== shown[i])) setShown(all);
  return all.map((d) => (
    <Modal key={d.key} dialog={d} open={open.includes(d)} gone={() => setShown((now) => now.filter((x) => x.key !== d.key))} />
  ));
}

// ---- toasts ----------------------------------------------------------------------------------------

interface Extra {
  mark?: string;
  does?: { label: string; run: () => void };
}
const toasts = Toast.createToastManager<Extra>();

export function toast(text: string, kind = '', extra: Extra & { more?: string } = {}) {
  const { more, ...data } = extra;
  toasts.add({ title: text, description: more, type: kind, data, timeout: data.does ? 8000 : 4000, priority: kind === 'bad' ? 'high' : 'low' });
}

export function Toasts() {
  return (
    <Toast.Provider toastManager={toasts} limit={3}>
      <Toast.Portal>
        <Toast.Viewport className="toasts"><ToastList /></Toast.Viewport>
      </Toast.Portal>
    </Toast.Provider>
  );
}

function ToastList() {
  const manager = Toast.useToastManager<Extra>();
  return manager.toasts.map((t) => (
    <Toast.Root key={t.id} toast={t} className={`toast glass ${t.type || ''}`} swipeDirection={['right', 'down']}>
      {t.data?.mark && <span className="toast-mark"><Icon name={t.data.mark} size={18} /></span>}
      <div className="toast-text">
        <Toast.Title className="toast-title" render={<div />} />
        <Toast.Description className="toast-more" render={<div />} />
      </div>
      {t.data?.does && (
        <button className="btn small" onClick={() => {
          manager.close(t.id);
          t.data!.does!.run();
        }}>{t.data.does.label}</button>
      )}
      <Toast.Close className="btn icon-only ghost small" aria-label="Dismiss"><Icon name="x" size={14} /></Toast.Close>
    </Toast.Root>
  ));
}
