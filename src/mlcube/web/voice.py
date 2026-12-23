"""The timer's spoken inspection alerts ("Eight seconds", "Twelve seconds") as audio clips, made
once with the best voice installed on the Mac.

The page used to speak them with the browser's speech synthesis. On macOS that offers only the
older voices, and Firefox-based browsers pick the super-compact Samantha: 22 kHz and coded so
coarsely that it crackles (jumps between neighbouring samples of 0.7 of full scale, against 0.2
for an enhanced Siri voice). Here ``say.swift`` (AVSpeechSynthesizer; the Mac app has it compiled,
a checkout runs it with the ``swift`` of Xcode's command line tools) speaks each alert with the
best English voice installed (``pick``); the clip is trimmed, faded in and out and levelled
(``finish``) and kept as 16-bit WAV in a cache, with a manifest of the text, voice and ``VERSION``
it was made from. The page fetches them (``GET /api/voice``) and plays them with Web Audio; without
them (not a Mac, no ``swift``, still being made) it falls back to the browser's speech.

    voice = Voice().start()     # makes the clips in a thread if the cache lacks them
    voice.info()                # {"ready": True, "voice": "Voice 4", "clips": {"8": url, ...}}
    voice.path("8")             # the WAV file
"""

from __future__ import annotations

import json
import logging
import shutil
import subprocess
import sys
import tempfile
import threading
import wave
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)

ALERTS = {"8": "Eight seconds", "12": "Twelve seconds"}
VERSION = 1  # of the clips: raise it when ``finish`` or ``say.swift`` changes what they sound like
SCRIPT = Path(__file__).with_name("say.swift")
BUILT = Path(__file__).with_name("say")  # compiled (packaging/macos/build_app.sh)
CACHE = Path.home() / "Library" / "Caches" / "mlcube" / "voice"
LEVEL = 0.7  # the clips' peak, of full scale (-3 dB)
QUIET = 0.01  # sound below this share of the peak is trimmed from both ends (-40 dB)
MARGIN = 0.015  # seconds kept around the sound when trimming
FADE = 0.008  # seconds of fade in and out, so a clip neither starts nor ends with a click
# Novelty voices (Bells, Bubbles, Zarvox ...) and the robotic Eloquence ones are never picked.
NOVELTY = ("com.apple.speech.synthesis.voice.", "com.apple.eloquence.")


def pick(voices: list[dict], locale: str = "", want: str | None = None) -> dict | None:
    """The voice to speak with. ``want`` (a voice's name or identifier) when it is installed;
    else the best English voice: highest quality (premium 3, enhanced 2, default 1), then the
    person's own language and region (``locale`` "en_GB" -> "en-GB"), then not super-compact,
    then American English. ``None`` when there is no English voice."""
    if want:
        for v in voices:
            if want in (v["id"], v["name"]):
                return v
        names = sorted({v["name"] for v in voices if v["language"].startswith("en")})
        raise ValueError(f"no voice {want!r}; English voices: {', '.join(names)}")
    own = locale.replace("_", "-")
    english = [
        v for v in voices if v["language"].startswith("en") and not v["id"].startswith(NOVELTY)
    ]
    if not english:
        return None
    return max(
        english,
        key=lambda v: (
            v["quality"],
            bool(own) and v["language"] == own,
            "super-compact" not in v["id"],
            v["language"] == "en-US",
        ),
    )


def finish(samples: np.ndarray, rate: float) -> np.ndarray:
    """A clip ready to play, as int16: quiet ends trimmed (``MARGIN`` kept), the peak at
    ``LEVEL``, ``FADE`` seconds faded in and out with a raised cosine."""
    x = np.asarray(samples, dtype=np.float64).ravel()
    peak = float(np.abs(x).max()) if x.size else 0.0
    if peak <= 0:
        raise ValueError("the clip is silent")
    loud = np.flatnonzero(np.abs(x) > QUIET * peak)
    keep = round(MARGIN * rate)
    x = x[max(loud[0] - keep, 0) : loud[-1] + keep + 1] * (LEVEL / peak)
    n = min(round(FADE * rate), len(x) // 2)
    if n:
        ramp = 0.5 - 0.5 * np.cos(np.linspace(0.0, np.pi, n))
        x[:n] *= ramp
        x[-n:] *= ramp[::-1]
    return np.round(x * 32767).astype(np.int16)


def write_wav(path: Path, clip: np.ndarray, rate: float) -> None:
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(round(rate))
        w.writeframes(np.asarray(clip, dtype="<i2").tobytes())


class Swift:
    """``say.swift``, compiled or run with ``swift``: the installed voices, and alerts spoken to
    samples."""

    def __init__(
        self,
        swift: str | None = None,
        script: Path = SCRIPT,
        timeout: float = 180.0,
        built: Path = BUILT,
    ):
        self.swift = swift or shutil.which("swift")
        self.script, self.timeout, self.built = script, timeout, built

    def available(self) -> bool:
        if self.built.is_file():
            return True
        if sys.platform != "darwin" or not self.swift or not self.script.is_file():
            return False
        # Without Xcode's tools /usr/bin/swift is a stub that asks to install them: do not run it.
        done = subprocess.run(["xcode-select", "-p"], capture_output=True)
        return done.returncode == 0

    def _run(self, *args: str) -> dict:
        program = [self.built] if self.built.is_file() else [self.swift, self.script]
        done = subprocess.run(
            [*map(str, program), *args],
            capture_output=True,
            text=True,
            timeout=self.timeout,
        )
        if done.returncode:
            raise RuntimeError(done.stderr.strip() or f"say.swift ended with {done.returncode}")
        return json.loads(done.stdout.strip().splitlines()[-1])

    def voices(self) -> tuple[str, list[dict]]:
        out = self._run("voices")
        return out["locale"], out["voices"]

    def render(self, voice_id: str, alerts: dict[str, str]) -> tuple[float, dict[str, np.ndarray]]:
        with tempfile.TemporaryDirectory(prefix="mlcube-voice-") as tmp:
            args = [a for key, text in alerts.items() for a in (key, text)]
            rate = float(self._run("render", voice_id, tmp, *args)["rate"])
            return rate, {k: np.fromfile(Path(tmp) / f"{k}.f32", np.float32) for k in alerts}


class Voice:
    """The alerts' clips in ``cache``. ``start`` makes them in a thread of its own when the
    cache lacks them or they were made from other text, another ``VERSION`` or another voice
    than ``want`` (a voice's name or identifier; ``None``: the best installed, as ``pick``)."""

    def __init__(
        self,
        cache: str | Path = CACHE,
        want: str | None = None,
        alerts: dict[str, str] | None = None,
        synth: Swift | None = None,
    ):
        self.cache, self.want = Path(cache), want
        self.alerts = dict(ALERTS if alerts is None else alerts)
        self.synth = synth or Swift()
        self._lock = threading.Lock()
        self._state: dict = {"ready": False}
        self._thread: threading.Thread | None = None

    # ---------------------------------------------------------------- reading
    def info(self) -> dict:
        """What the page reads: ``{"ready": True, "voice": name, "clips": {key: url}}``, or
        ``{"ready": False}`` with ``"making": True`` while the clips are made and ``"error"``
        when they cannot be."""
        with self._lock:
            state = dict(self._state)
        if state["ready"]:
            state["clips"] = {k: f"/api/voice/{k}.wav" for k in self.alerts}
        return state

    def path(self, key: str) -> Path:
        """The clip's file; ``KeyError`` when there is no such alert or it is not made yet."""
        if key not in self.alerts or not self.info()["ready"]:
            raise KeyError(f"{key}.wav")
        return self.cache / f"{key}.wav"

    # ---------------------------------------------------------------- making
    def start(self) -> Voice:
        if self._cached():
            return self
        if not self.synth.available():
            self._set({"ready": False, "error": "spoken alerts need macOS and swift"})
            return self
        self._set({"ready": False, "making": True})
        self._thread = threading.Thread(target=self._make, daemon=True, name="voice")
        self._thread.start()
        return self

    def wait(self, timeout: float | None = None) -> dict:
        if self._thread is not None:
            self._thread.join(timeout)
        return self.info()

    def _set(self, state: dict) -> None:
        with self._lock:
            self._state = state

    def _manifest(self) -> dict | None:
        try:
            return json.loads((self.cache / "manifest.json").read_text())
        except (OSError, ValueError):
            return None

    def _cached(self) -> bool:
        m = self._manifest()
        ok = (
            m is not None
            and m.get("version") == VERSION
            and m.get("alerts") == self.alerts
            and (self.want is None or self.want in (m.get("voice"), m.get("name")))
            and all((self.cache / f"{k}.wav").is_file() for k in self.alerts)
        )
        if ok:
            self._set({"ready": True, "voice": m["name"]})
        return ok

    def _make(self) -> None:
        try:
            locale, voices = self.synth.voices()
            voice = pick(voices, locale, self.want)
            if voice is None:
                raise RuntimeError("no English voice is installed")
            rate, raw = self.synth.render(voice["id"], self.alerts)
            self.cache.mkdir(parents=True, exist_ok=True)
            (self.cache / "manifest.json").unlink(missing_ok=True)
            for key, samples in raw.items():
                part = self.cache / f".{key}.wav.part"
                write_wav(part, finish(samples, rate), rate)
                part.replace(self.cache / f"{key}.wav")
            manifest = {"version": VERSION, "alerts": self.alerts, "voice": voice["id"],
                        "name": voice["name"], "rate": rate}  # fmt: skip
            (self.cache / "manifest.json").write_text(json.dumps(manifest, indent=1))
            log.info("spoken alerts made with %s (%s)", voice["name"], voice["id"])
            self._set({"ready": True, "voice": voice["name"]})
        except Exception as err:  # noqa: BLE001 (the page falls back to the browser's speech)
            log.warning("spoken alerts: %s", err)
            self._set({"ready": False, "error": f"{type(err).__name__}: {err}"})
