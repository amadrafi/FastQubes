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

from mlcube.moves.view import PRESETS

DEFAULTS = {
    "inspection": False,
    "hold_time": 0.3,
    "start_mode": "scramble",
    "solve_display": "camera",
    "camera": None,  # its name; None: the first one
    "view": "overhead",  # where the camera is (``mlcube.moves.view.PRESETS``)
    "video_gb": 0,  # the solves' videos kept, oldest deleted first; 0: all of them
    "heal_mode": None,  # "auto": every new solve is healed; None: not asked yet, as "manual"
    # how the page looks: kept here, as its address (and so what a browser keeps) changes
    "theme": "system",
    "glass": True,  # False: solid panels
    "reduce_motion": False,  # True: always; False: as the Mac says
}
START_MODES = ("scramble", "scan")
SOLVE_DISPLAYS = ("camera", "timer", "small_camera")
HEAL_MODES = (None, "manual", "auto")
THEMES = ("system", "light", "dark")
SWITCHES = ("inspection", "glass", "reduce_motion")
MAX_HOLD = 3.0  # seconds
MAX_VIDEO_GB = 1000


def check(changes: dict) -> dict:
    """``changes`` with values in their proper types; ValueError names the first bad one."""
    out = {}
    for key, value in changes.items():
        if key not in DEFAULTS:
            raise ValueError(f"unknown setting {key!r}")
        if key in SWITCHES:
            if not isinstance(value, bool):
                raise ValueError(f"{key} must be true or false")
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
        elif key == "camera":
            if value is not None and not (isinstance(value, str) and 0 < len(value) <= 200):
                raise ValueError("camera must be a camera's name, or null for the first one")
        elif key == "view" and (not isinstance(value, str) or value not in PRESETS):
            raise ValueError(f"view must be one of {', '.join(PRESETS)}")
        elif key == "video_gb":
            number = isinstance(value, int | float) and not isinstance(value, bool)
            if not number or not 0 <= value <= MAX_VIDEO_GB:
                raise ValueError(f"video_gb must be a number from 0 to {MAX_VIDEO_GB}")
        elif key == "heal_mode" and value not in HEAL_MODES:
            raise ValueError("heal_mode must be manual or auto, or null to be asked")
        elif key == "theme" and value not in THEMES:
            raise ValueError(f"theme must be one of {', '.join(THEMES)}")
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
