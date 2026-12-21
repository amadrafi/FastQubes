"""The timer's settings (``settings.json`` next to the solves), with defaults and checks.

Values are checked before anything is saved; a bad file gives the defaults.

    store = SettingsStore("runs/solves/settings.json")
    store.update({"inspection": True})     # checked, saved, returns all settings
    store.values["hold_time"]              # 0.3
"""

from __future__ import annotations

import json
import os
from pathlib import Path

DEFAULTS = {
    "inspection": False,
    "hold_time": 0.3,
    "start_mode": "scramble",
    "solve_display": "camera",
}
START_MODES = ("scramble", "scan")
SOLVE_DISPLAYS = ("camera", "timer", "small_camera")
MAX_HOLD = 3.0  # seconds


def check(changes: dict) -> dict:
    """``changes`` with values in their proper types; ValueError names the first bad one."""
    out = {}
    for key, value in changes.items():
        if key not in DEFAULTS:
            raise ValueError(f"unknown setting {key!r}")
        if key == "inspection":
            if not isinstance(value, bool):
                raise ValueError("inspection must be true or false")
        elif key == "hold_time":
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise ValueError("hold_time must be a number of seconds")
            if not 0 <= value <= MAX_HOLD:
                raise ValueError(f"hold_time must be between 0 and {MAX_HOLD} s")
            value = float(value)
        elif key == "start_mode" and value not in START_MODES:
            raise ValueError(f"start_mode must be one of {', '.join(START_MODES)}")
        elif key == "solve_display" and value not in SOLVE_DISPLAYS:
            raise ValueError(f"solve_display must be one of {', '.join(SOLVE_DISPLAYS)}")
        out[key] = value
    return out


class SettingsStore:
    """Settings kept in a JSON file. A missing or broken file, or a bad value in it, gives the
    defaults for what is missing or bad."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.values = dict(DEFAULTS)
        try:
            saved = json.loads(self.path.read_text())
        except (OSError, ValueError):
            saved = {}
        for key, value in saved.items() if isinstance(saved, dict) else ():
            try:
                self.values.update(check({key: value}))
            except ValueError:
                pass

    def update(self, changes: dict) -> dict:
        """Apply and save a subset of the settings (all checked first: a bad value changes
        nothing). Returns all settings."""
        self.values.update(check(changes))
        self.save()
        return dict(self.values)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        part = self.path.with_name(f".{self.path.name}.part")
        part.write_text(json.dumps(self.values, indent=1))
        os.replace(part, self.path)
