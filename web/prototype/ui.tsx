// The prototype's controls: Base UI's behaviour (keys, focus, screen readers), our look.

import { Menu } from '@base-ui/react/menu';
import { Radio } from '@base-ui/react/radio';
import { RadioGroup } from '@base-ui/react/radio-group';
import { Select } from '@base-ui/react/select';
import { Slider } from '@base-ui/react/slider';
import { Switch } from '@base-ui/react/switch';
import { Tooltip } from '@base-ui/react/tooltip';
import { type ReactElement, type ReactNode, useState } from 'react';
import { Icon } from '../src/components/bits';

export { Menu };

type Style = React.CSSProperties & Record<`--${string}`, string | number>;
export const css = (style: Style) => style as React.CSSProperties;

/** A few choices side by side; the thumb slides to the one picked. */
export function Segmented<T extends string | number>({ label, options, value, onPick, className = '' }: {
  label: string; options: readonly (readonly [T, ReactNode, string?])[]; value: T; onPick: (v: T) => void; className?: string;
}) {
  const at = options.findIndex(([v]) => v === value);
  return (
    <RadioGroup className={`seg ${className}`} aria-label={label} value={value} onValueChange={(v) => onPick(v as T)}
      style={css({ '--n': options.length, '--at': Math.max(0, at) })}>
      <span className="seg-thumb" hidden={at < 0} />
      {options.map(([v, text, title]) => (
        <Radio.Root key={v} value={v} nativeButton render={<button type="button" />} className="seg-item" title={title}>{text}</Radio.Root>
      ))}
    </RadioGroup>
  );
}

export function Toggle({ id, checked, onChange }: { id: string; checked: boolean; onChange: (v: boolean) => void }) {
  return (
    <Switch.Root id={id} className="switch" checked={checked} onCheckedChange={onChange}>
      <Switch.Thumb className="switch-thumb" />
    </Switch.Root>
  );
}

export function Range({ label, value, min, max, step, onShow, onSave }: {
  label: string; value: number; min: number; max: number; step: number; onShow: (v: number) => void; onSave: (v: number) => void;
}) {
  return (
    <Slider.Root className="slider" value={value} min={min} max={max} step={step}
      onValueChange={(v) => onShow(v as number)} onValueCommitted={(v) => onSave(v as number)}>
      <Slider.Control className="slider-control">
        <Slider.Track className="slider-track">
          <Slider.Indicator className="slider-fill" />
          <Slider.Thumb className="slider-thumb" aria-label={label} />
        </Slider.Track>
      </Slider.Control>
    </Slider.Root>
  );
}

export function Dropdown<T>({ label, options, value, onPick }: { label: string; options: [T, string][]; value: T; onPick: (v: T) => void }) {
  const [open, setOpen] = useState(false);
  return (
    <Select.Root open={open} onOpenChange={setOpen} value={value} onValueChange={(v) => onPick(v as T)} modal={false}
      items={options.map(([v, text]) => ({ value: v, label: text }))}>
      <Select.Trigger className="btn select" aria-label={label}>
        <Select.Value /><Select.Icon className="select-icon"><Icon name="chevron-down" size={14} /></Select.Icon>
      </Select.Trigger>
      <Select.Portal>
        <Select.Positioner className="floating" sideOffset={6} alignItemWithTrigger={false}>
          <Select.Popup className="pop glass" onKeyDown={(e) => {
            if (e.key !== 'Escape') return;
            e.stopPropagation(); // closes the list, not the dialog under it
            setOpen(false);
          }}>
            {options.map(([v, text]) => (
              <Select.Item key={text} value={v} className="pop-item">
                <span className="pop-check"><Select.ItemIndicator><Icon name="check" size={14} /></Select.ItemIndicator></span>
                <Select.ItemText>{text}</Select.ItemText>
              </Select.Item>
            ))}
          </Select.Popup>
        </Select.Positioner>
      </Select.Portal>
    </Select.Root>
  );
}

/** An icon button that says what it does, and its key, when pointed at. */
export function IconButton({ icon, label, keys, className = '', size, ...rest }: {
  icon: string; label: string; keys?: string; className?: string; size?: number;
} & Omit<React.ButtonHTMLAttributes<HTMLButtonElement>, 'className'>) {
  return (
    <Tip label={label} keys={keys}>
      <button type="button" className={`btn icon-only ${className}`} aria-label={label} {...rest}><Icon name={icon} size={size} /></button>
    </Tip>
  );
}

export function Tip({ label, keys, children }: { label: string; keys?: string; children: ReactElement }) {
  return (
    <Tooltip.Root>
      <Tooltip.Trigger render={children} />
      <Tooltip.Portal>
        <Tooltip.Positioner className="floating" sideOffset={8}>
          <Tooltip.Popup className="tip">{label}{keys && <kbd>{keys}</kbd>}</Tooltip.Popup>
        </Tooltip.Positioner>
      </Tooltip.Portal>
    </Tooltip.Root>
  );
}

export const Tips = Tooltip.Provider;

/** A number whose digits roll to their new values. */
export function Rolling({ text }: { text: string }) {
  return (
    <span className="rolling">
      <span className="hidden-text">{text}</span>
      {[...text].reverse().map((c, i) => ( // counted from the right: 9.99 to 10.02 keeps its places
        /\d/.test(c)
          ? <span key={i} aria-hidden="true" className="roll" style={css({ '--d': Number(c) })}><span>{'0\n1\n2\n3\n4\n5\n6\n7\n8\n9'}</span></span>
          : <span key={i} aria-hidden="true">{c}</span>
      )).reverse()}
    </span>
  );
}
