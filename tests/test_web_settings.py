"""The timer's settings file."""

import json

import pytest

from mlcube.web.settings import DEFAULTS, SettingsStore, check


def test_defaults_without_a_file(tmp_path):
    store = SettingsStore(tmp_path / "settings.json")
    assert store.values == DEFAULTS
    assert DEFAULTS == {
        "inspection": False,
        "hold_time": 0.3,
        "start_mode": "scramble",
        "solve_display": "camera",
        "camera": None,
        "view": "overhead",
        "video_gb": 0,  # nothing is deleted unless asked for
        "heal_mode": None,  # the page asks
        "theme": "system",
        "glass": True,
        "reduce_motion": False,
    }


def test_update_saves_and_loads(tmp_path):
    path = tmp_path / "settings.json"
    store = SettingsStore(path)
    out = store.update({"inspection": True, "hold_time": 0.5})
    assert out["inspection"] is True and out["hold_time"] == 0.5
    assert json.loads(path.read_text())["inspection"] is True
    again = SettingsStore(path)
    assert again.values == {**DEFAULTS, "inspection": True, "hold_time": 0.5}


@pytest.mark.parametrize(
    "bad",
    [
        {"inspection": "yes"},
        {"hold_time": -1},
        {"hold_time": 10},
        {"hold_time": True},
        {"hold_time": "0.3"},
        {"start_mode": "camera"},
        {"solve_display": "big"},
        {"colour": "red"},
        {"camera": ""},
        {"camera": 0},
        {"view": "below"},
        {"view": ["overhead"]},
        {"video_gb": -1},
        {"video_gb": True},
        {"video_gb": "5"},
        {"heal_mode": "always"},
        {"heal_mode": True},
        {"heal_mode": ["auto"]},
        {"theme": "blue"},
        {"theme": ["dark"]},
        {"glass": 1},
        {"reduce_motion": "yes"},
    ],
)
def test_bad_values_change_nothing(tmp_path, bad):
    store = SettingsStore(tmp_path / "settings.json")
    with pytest.raises(ValueError):
        store.update({"inspection": True, **bad})
    assert store.values == DEFAULTS


def test_a_file_from_before_healing_was_a_choice_is_asked(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps({"inspection": True, "video_gb": 5}))  # as 0.2.1 wrote it
    store = SettingsStore(path)
    assert store.values["heal_mode"] is None and store.values["inspection"] is True
    store.update({"heal_mode": "manual"})
    assert SettingsStore(path).values["heal_mode"] == "manual"


def test_int_hold_time_becomes_float():
    assert check({"hold_time": 1}) == {"hold_time": 1.0}


def test_broken_file_gives_defaults(tmp_path):
    path = tmp_path / "settings.json"
    path.write_text("{not json")
    assert SettingsStore(path).values == DEFAULTS
    path.write_text(json.dumps({"inspection": True, "hold_time": "x", "old": 1}))
    assert SettingsStore(path).values == {**DEFAULTS, "inspection": True}
