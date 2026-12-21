"""The timer's rules, as csTimer and the WCA have them: a state machine with explicit times.

No I/O and no clock: every event carries the time it happened (``time.monotonic()`` when the key
event arrived), so tests can play any sequence.

    timer = Timer(inspection=False, hold_time=0.3)
    timer.press(10.0)            # -> holding
    timer.tick(10.31)            # -> ready (the display turns green)
    timer.release(10.4)          # -> running; the time starts at the release
    timer.press(22.0)            # -> stopped; timer.result.time == 11.6

Phases: ``idle``, ``inspecting``, ``holding``, ``ready``, ``running``, ``stopped``.

- Without inspection: a press in idle or stopped starts holding; held for ``hold_time`` it is
  ready; a release when ready starts the timer, a release before that goes back.
- With inspection: press and release in idle or stopped start the 15 s inspection (counted from
  the release). A press during inspection starts holding while inspection keeps counting; a
  release when ready starts the timer, before that goes back to inspecting. Starting after 15 s
  costs +2, after 17 s the attempt is a DNF (it is still run and saved).
- Running: any press stops it. Escape cancels inspecting, holding and ready back to idle; it is
  ignored while running.

Each event returns what happened, so the solve flow can follow: ``attempt`` (the attempt
began: the video starts), ``hold`` (holding began: the cube is placed for the start), ``ready``,
``start``, ``stop``, ``cancel`` (the attempt was given up: its video is thrown away).
"""

from __future__ import annotations

from dataclasses import dataclass

PHASES = ("idle", "inspecting", "holding", "ready", "running", "stopped")
INSPECTION = 15.0  # seconds of inspection without penalty
INSPECTION_DNF = 17.0  # starting after this many seconds is a DNF
ALERTS = (8.0, 12.0)  # seconds of inspection the page calls out

ATTEMPT, HOLD, READY, START, STOP, CANCEL = "attempt", "hold", "ready", "start", "stop", "cancel"


def inspection_penalty(used: float | None) -> str:
    """WCA penalty for starting after ``used`` seconds of inspection: "", "+2" or "DNF"."""
    if used is None or used <= INSPECTION:
        return ""
    return "+2" if used <= INSPECTION_DNF else "DNF"


@dataclass(frozen=True)
class Result:
    """A finished attempt: the official ``time`` (start to stop, without the penalty)."""

    time: float
    penalty: str  # "", "+2" or "DNF" (from inspection)
    inspection: float | None  # seconds of inspection used; None without inspection
    start: float  # when the timer started and stopped (the events' clock)
    stop: float

    def to_dict(self) -> dict:
        return {"time": self.time, "penalty": self.penalty}


class Timer:
    """One attempt after another. ``inspection`` and ``hold_time`` may change at any time; they
    are read when an attempt begins and while holding."""

    def __init__(self, inspection: bool = False, hold_time: float = 0.3):
        self.inspection, self.hold_time = inspection, hold_time
        self.phase = "idle"
        self.result: Result | None = None  # the last finished attempt (shown while stopped)
        self.attempt_start: float | None = None  # inspection start, else hold start
        self.inspection_start: float | None = None
        self.hold_start: float | None = None
        self.started: float | None = None  # timer start of the attempt running or just run
        self._held = False  # pressed and not yet released: further presses are key repeat
        self._armed = False  # pressed in idle/stopped with inspection: the release starts it
        self._back = "idle"  # where an early release goes back to

    # ---------------------------------------------------------------- events
    def press(self, t: float) -> list[str]:
        """Space down, or a mouse press on the timer. A press counts only after the last one
        was released: holding the key after a stop does not start the next attempt."""
        if self._held:
            return []
        self._held = True
        if self.phase == "running":
            return self._stop(t)
        if self.phase in ("idle", "stopped"):
            if self.inspection:  # inspection starts at the release
                self._armed = True
                return []
            self._back = self.phase
            self.attempt_start, self.inspection_start, self.started = t, None, None
            return [ATTEMPT, *self._hold(t)]
        if self.phase == "inspecting":
            self._back = "inspecting"
            return self._hold(t)
        return []

    def release(self, t: float) -> list[str]:
        armed, self._held, self._armed = self._armed, False, False
        events = self.tick(t)
        if self.phase == "ready":
            return [*events, *self._start(t)]
        if self.phase == "holding":
            self.phase, self.hold_start = self._back, None
            if self._back in ("idle", "stopped"):
                self.attempt_start = None
                return [*events, CANCEL]
            return events
        if self.phase in ("idle", "stopped") and armed:
            self.phase, self.result = "inspecting", None
            self.attempt_start = self.inspection_start = t
            self.started = None
            return [ATTEMPT]
        return events

    def escape(self, t: float) -> list[str]:
        if self.phase not in ("inspecting", "holding", "ready"):
            return []
        self.phase, self.result = "idle", None
        self.attempt_start = self.inspection_start = self.hold_start = None
        self._armed = False
        return [CANCEL]

    def tick(self, t: float) -> list[str]:
        """Holding turns ready once ``hold_time`` has passed."""
        if self.phase == "holding" and t - self.hold_start >= self.hold_time:
            self.phase = "ready"
            return [READY]
        return []

    # ---------------------------------------------------------------- reading
    def elapsed(self, t: float) -> float:
        """Seconds on the clock: running time, the final time once stopped, else 0."""
        if self.phase == "running":
            return max(t - self.started, 0.0)
        if self.phase == "stopped" and self.result is not None:
            return self.result.time
        return 0.0

    def inspection_used(self, t: float) -> float | None:
        """Seconds of inspection so far (counting up from 0); fixed once the timer started;
        None when this attempt has no inspection."""
        if self.inspection_start is None:
            return None
        end = self.started if self.started is not None else t
        return max(end - self.inspection_start, 0.0)

    def penalty_now(self, t: float) -> str:
        """The inspection penalty if the timer started now (or the one it started with)."""
        return inspection_penalty(self.inspection_used(t))

    @property
    def in_attempt(self) -> bool:
        """An attempt is under way: inspecting, holding, ready or running."""
        return self.phase in ("inspecting", "holding", "ready", "running")

    # ---------------------------------------------------------------- moves between phases
    def _hold(self, t: float) -> list[str]:
        self.phase, self.hold_start = "holding", t
        return [HOLD, *self.tick(t)]

    def _start(self, t: float) -> list[str]:
        self.phase, self.started, self.hold_start, self.result = "running", t, None, None
        return [START]

    def _stop(self, t: float) -> list[str]:
        used = self.inspection_used(self.started)
        self.result = Result(
            time=t - self.started,
            penalty=inspection_penalty(used),
            inspection=used,
            start=self.started,
            stop=t,
        )
        self.phase = "stopped"
        return [STOP]
