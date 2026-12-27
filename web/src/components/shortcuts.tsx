import { DialogTop } from './bits';
import { openModal } from './dialogs';

const KEYS: [string, [string, string][]][] = [
  ['Timer', [
    ['Space', 'Hold, release to start (or start inspection)'],
    ['Any_key', 'Stop the running timer'],
    ['Esc', 'Cancel inspection or hold; when waiting, check the start again'],
    ['← →', 'Previous / next scramble'],
    ['Ctrl 1 2 3', 'Last solve: OK / +2 / DNF'],
    ['Ctrl Z', 'Delete the last solve'],
  ]],
  ['Solve page', [
    ['Space', 'Play / pause'],
    ['← →', 'Previous / next move'],
    ['Shift ← →', 'Back / forward 1 s'],
    ['Home End', 'Start (with the inspection) / end'],
    ['1 2 3 4', 'Speed 0.25× / 0.5× / 1× / 2×'],
    ['H', 'Reconstructed / as read moves'],
    ['↑ ↓', 'Newer / older solve'],
    ['Ctrl 1 2 3', 'This solve: OK / +2 / DNF'],
    ['Ctrl Z', 'Delete this solve'],
    ['Esc', 'Back to the timer'],
  ]],
  ['Anywhere', [
    ['?', 'This list'],
    ['A', 'Analytics'],
    [',', 'Settings'],
    ['⌘ + − 0', 'Everything larger / smaller / as usual'],
  ]],
];

export function openShortcuts() {
  void openModal((close) => (
    <div className="dialog keys">
      <DialogTop title="Keyboard" close={() => close()} />
      <div className="keys-grid">
        {KEYS.map(([group, rows]) => (
          <section key={group} className="keys-group">
            <h3>{group}</h3>
            <dl>
              {rows.flatMap(([keys, what]) => [
                <dt key={keys}>{keys.split(' ').map((k) => <kbd key={k}>{k.replace('_', ' ')}</kbd>)}</dt>,
                <dd key={`${keys}?`}>{what}</dd>,
              ])}
            </dl>
          </section>
        ))}
      </div>
    </div>
  ), { label: 'Keyboard shortcuts', width: 680 });
}
