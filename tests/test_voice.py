"""The spoken alerts' clips: the voice picked, the clip finished, the cache, with speech stood in
(one test speaks for real where macOS and swift are there)."""

import json
import shutil
import sys
import wave

import numpy as np
import pytest

from mlcube.web import voice as V
from mlcube.web.voice import Swift, Voice, finish, pick


def _v(id_, name, language, quality=1):
    return {"id": id_, "name": name, "language": language, "quality": quality}


VOICES = [
    _v("com.apple.speech.synthesis.voice.Bubbles", "Bubbles", "en-US"),
    _v("com.apple.eloquence.en-US.Reed", "Reed", "en-US"),
    _v("com.apple.voice.super-compact.en-US.Samantha", "Samantha", "en-US"),
    _v("com.apple.voice.compact.en-GB.Daniel", "Daniel", "en-GB"),
    _v("com.apple.voice.compact.fr-FR.Thomas", "Thomas", "fr-FR"),
]
SIRI = _v("com.apple.siri.natural.en-GB-D", "Voice 4", "en-GB", 2)
ZOE = _v("com.apple.voice.premium.en-US.Zoe", "Zoe", "en-US", 3)


def test_the_best_english_voice_is_picked():
    assert pick(VOICES + [SIRI, ZOE], "en_GB") == ZOE  # quality first
    assert pick(VOICES + [SIRI], "en_US") == SIRI
    assert pick(VOICES, "en_GB")["name"] == "Daniel"  # own region
    assert pick(VOICES, "en_US")["name"] == "Samantha"
    assert pick(VOICES[:3] + VOICES[4:], "en_GB")["name"] == "Samantha"  # never Bubbles or Reed
    assert pick(VOICES[:2] + VOICES[4:], "en_US") is None


def test_a_voice_asked_for_by_name_or_identifier():
    assert pick(VOICES + [SIRI], "en_GB", want="Samantha")["name"] == "Samantha"
    assert pick(VOICES + [SIRI], "", want=SIRI["id"]) == SIRI
    with pytest.raises(ValueError, match="no voice 'Karen'.*Daniel, Samantha"):
        pick(VOICES[2:4], "", want="Karen")


def test_a_clip_is_trimmed_levelled_and_faded():
    rate = 48000
    t = np.arange(rate // 2) / rate
    speech = 0.3 * np.sin(2 * np.pi * 220 * t)
    raw = np.concatenate([np.full(rate // 4, 1e-4), speech, np.zeros(rate // 4)])
    clip = finish(raw, rate)
    assert clip.dtype == np.int16
    margin = round(V.MARGIN * rate)
    assert abs(len(clip) - (len(speech) + 2 * margin)) <= 2  # the quiet ends trimmed
    assert np.abs(clip).max() == pytest.approx(V.LEVEL * 32767, abs=2)
    assert clip[0] == 0 and abs(int(clip[-1])) <= 1  # faded in and out: no click
    assert np.abs(np.diff(clip[: round(V.FADE * rate)].astype(float))).max() < 400
    with pytest.raises(ValueError, match="silent"):
        finish(np.zeros(100), rate)


class FakeSwift:
    def __init__(self, voices=None, fail=None):
        self.voices_ = VOICES + [SIRI] if voices is None else voices
        self.fail, self.rendered = fail, []

    def available(self):
        return True

    def voices(self):
        return "en_GB", self.voices_

    def render(self, voice_id, alerts):
        if self.fail:
            raise RuntimeError(self.fail)
        self.rendered.append((voice_id, dict(alerts)))
        tone = np.sin(2 * np.pi * 200 * np.arange(4800) / 24000)
        return 24000.0, {k: (0.2 + 0.1 * i) * tone for i, k in enumerate(alerts)}


def _wav(path):
    with wave.open(str(path)) as w:
        return w.getframerate(), np.frombuffer(w.readframes(w.getnframes()), "<i2")


def test_clips_are_made_once_and_kept(tmp_path):
    synth = FakeSwift()
    v = Voice(tmp_path, synth=synth)
    assert v.info() == {"ready": False}
    v.start()
    info = v.wait(10)
    assert info == {"ready": True, "voice": "Voice 4",
                    "clips": {"8": "/api/voice/8.wav", "12": "/api/voice/12.wav"}}  # fmt: skip
    assert synth.rendered == [(SIRI["id"], V.ALERTS)]
    rate, clip = _wav(v.path("12"))
    assert rate == 24000 and np.abs(clip).max() == pytest.approx(V.LEVEL * 32767, abs=2)
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert manifest["voice"] == SIRI["id"] and manifest["version"] == V.VERSION
    with pytest.raises(KeyError):
        v.path("15")

    again = FakeSwift()
    assert Voice(tmp_path, synth=again).start().info()["ready"]  # from the cache, at once
    assert Voice(tmp_path, want="Voice 4", synth=again).start().info()["ready"]
    assert again.rendered == []


def test_clips_are_made_again_for_other_text_voice_or_version(tmp_path, monkeypatch):
    Voice(tmp_path, synth=FakeSwift()).start().wait(10)
    synth, short = FakeSwift(), {"8": "Eight", "12": "Twelve seconds"}
    Voice(tmp_path, alerts=short, synth=synth).start().wait(10)
    Voice(tmp_path, alerts=short, want="Daniel", synth=synth).start().wait(10)
    monkeypatch.setattr(V, "VERSION", V.VERSION + 1)
    Voice(tmp_path, alerts=short, want="Daniel", synth=synth).start().wait(10)
    assert [r[0] for r in synth.rendered] == [SIRI["id"], VOICES[3]["id"], VOICES[3]["id"]]


def test_when_clips_cannot_be_made_the_page_is_told(tmp_path):
    v = Voice(tmp_path, synth=FakeSwift(fail="no audio")).start()
    info = v.wait(10)
    assert not info["ready"] and "no audio" in info["error"]
    with pytest.raises(KeyError):
        v.path("8")
    info = Voice(tmp_path, synth=FakeSwift(voices=VOICES[4:])).start().wait(10)
    assert not info["ready"] and "no English voice" in info["error"]
    info = Voice(tmp_path, want="Karen", synth=FakeSwift()).start().wait(10)
    assert not info["ready"] and "no voice 'Karen'" in info["error"]

    class Elsewhere(FakeSwift):
        def available(self):
            return False

    assert Voice(tmp_path, synth=Elsewhere()).start().info() == {
        "ready": False,
        "error": "spoken alerts need macOS and swift",
    }


@pytest.mark.skipif(sys.platform != "darwin" or not shutil.which("swift"), reason="needs macOS")
def test_the_mac_speaks_the_alerts(tmp_path):
    info = Voice(tmp_path).start().wait(240)
    assert info["ready"], info
    for key in V.ALERTS:
        rate, clip = _wav(tmp_path / f"{key}.wav")
        assert rate >= 16000 and 0.3 < len(clip) / rate < 3
        assert clip[0] == 0 and abs(int(clip[-1])) <= 1
    locale, voices = Swift().voices()
    assert any(v["language"].startswith("en") for v in voices)
