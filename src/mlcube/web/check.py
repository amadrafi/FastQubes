"""Is the cube the scramble? The start check of ``scramble`` mode, from the top faces read.

``FacingTracker`` reads the face on top about 12 times a second (``Sighting.up_logp``);
``facing.top_fit`` says how many stickers each of the 24 holds of the scramble state gets wrong.
A reading counts when ``SURE`` of its 9 stickers are clear. Then:

- ``ok``: the last ``FITS`` readings fit some hold (no sticker wrong). Kept while the readings go
  on fitting or are unclear.
- ``mismatch``: for one face on top (its centre colour), readings fit no hold (2 or more stickers
  wrong in every hold) for over ``MISMATCH`` seconds, without one that fits. A face that does not
  fit stays wrong until it fits ``FITS`` times in a row: during the scan that follows, other faces
  of a cube one turn off may well fit, and must not clear it.
- A side turned (``TurnWatch``: the same face on top, read clearly twice, now differs from how it
  was read before in a way no spin of the cube explains) means the cube is still being scrambled:
  everything starts again. So do readings of one colour all over (``solid``): a solved cube,
  not scrambled yet.

Measured on the 2026-12-16 drills (``FacingTracker`` with its default colours, as without a scan;
readings 0.12 s or more from any move, clips whose truth agrees): of readings of the right state
95% fit, 1% fit none; of readings of the state one side turn off, 93% fit none, 0.5% fit.
"""

from __future__ import annotations

import math

import numpy as np

from mlcube.moves.facing import top_fit
from mlcube.state.cube import FACES

SURE = 7  # clear stickers (of 9) for a reading to count
SURE_P = 0.8  # probability of a sticker's colour for it to be clear
FITS = 3  # readings in a row that fit: ok
MISMATCH = 1.5  # seconds of readings of one face that fit no hold: mismatch
MIN_NONE = 6  # readings in that time, at least
NONE_SHARE = 2 / 3  # of which this share fit no hold (2 or more stickers wrong in each)

_GRID = np.arange(9).reshape(3, 3)
_SPINS = np.array([np.rot90(_GRID, -k).ravel() for k in range(4)])


def _clear(up_logp: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    logp = np.asarray(up_logp, float)
    return logp.argmax(1), logp.max(1) > math.log(SURE_P)


def differs(a: np.ndarray, sure_a: np.ndarray, b: np.ndarray, sure_b: np.ndarray) -> int:
    """Clear stickers that differ between two readings of a top, in the spin that fits best."""
    return min(int(((a != b[s]) & sure_a & sure_b[s]).sum()) for s in _SPINS)


class TurnWatch:
    """Notices a side turned, from readings of the top. Each face on top (by centre colour) keeps
    the last pattern read clearly twice in a row; a new such pattern that no spin of the cube
    explains (2 or more clear stickers differ) is a turn. A turn of the top itself, or of the
    bottom, looks like a spin and is not seen."""

    def __init__(self):
        self.stable: dict[int, tuple[np.ndarray, np.ndarray]] = {}
        self.pending: dict[int, tuple[np.ndarray, np.ndarray]] = {}

    def add(self, up_logp: np.ndarray) -> bool:
        """True when this reading shows a turn."""
        seen, sure = _clear(up_logp)
        if sure.sum() < SURE or not sure[4]:
            return False
        c = int(seen[4])
        last, self.pending[c] = self.pending.get(c), (seen, sure)
        if last is None or differs(seen, sure, *last) > 1:
            return False  # not read the same twice yet
        old, self.stable[c] = self.stable.get(c), (seen, sure)
        return old is not None and differs(seen, sure, *old) >= 2


class StartCheck:
    """The verdict on ``state`` (54 facelets, scan frame) from readings of the top."""

    def __init__(self, state: str):
        self.state = state
        self.status = "waiting"  # "waiting", "ok" or "mismatch"
        self.note = "show the cube to the camera"
        self.solid = False  # the last clear reading was one colour all over
        self.turned: float | None = None  # when a turn was last seen
        self.bad: set[int] = set()  # faces on top (centre colour) that fit no hold
        self.watch = TurnWatch()
        self._fits = 0  # clear readings in a row that fit
        self._runs: dict[int, list[tuple[float, bool]]] = {}  # per face: (time, fits none)
        self._good: dict[int, int] = {}  # per bad face: readings in a row that fit

    def add(self, t: float, up_logp: np.ndarray | None) -> bool:
        """One reading of the top (None: not read). True when ``status`` changed."""
        if up_logp is None:
            return False
        before = self.status
        fit = top_fit(up_logp, self.state, SURE_P)
        seen, sure = _clear(up_logp)
        if fit.sure < SURE or not sure[4]:
            return False
        if self.watch.add(up_logp):
            self.turned = t
            self.bad.clear()
            self._runs.clear()
            self._good.clear()
            self._fits = 0
            self.status, self.note = "waiting", "the cube was turned: finish the scramble"
            return before != self.status
        c, wrong = int(seen[4]), int(fit.wrong.min())
        self.solid = wrong > 0 and len(set(seen[sure].tolist())) == 1
        if wrong == 0:
            self._fits += 1
            self._runs.pop(c, None)
            if c in self.bad:
                self._good[c] = self._good.get(c, 0) + 1
                if self._good[c] >= FITS:
                    self.bad.discard(c)
        else:
            self._fits = 0
            self._good.pop(c, None)
            if not self.solid:
                self._runs.setdefault(c, []).append((t, wrong >= 2))
                if self._mismatch(self._runs[c], t):
                    self.bad.add(c)
        if self.bad:
            colours = ", ".join(_COLOUR[FACES[b]] for b in sorted(self.bad))
            self.status = "mismatch"
            self.note = f"the {colours} face does not match the scramble: scan the cube"
        elif self.solid:
            self.status, self.note = "waiting", "scramble the cube"
        elif self._fits >= FITS or (self.status == "ok" and wrong == 0):
            self.status, self.note = "ok", "top face matches the scramble"
        elif self.status != "ok":
            self.status, self.note = "waiting", "checking the top face"
        return before != self.status

    @staticmethod
    def _mismatch(run: list[tuple[float, bool]], t: float) -> bool:
        if t - run[0][0] < MISMATCH or len(run) < MIN_NONE:
            return False
        return sum(none for _, none in run) >= NONE_SHARE * len(run)


_COLOUR = {"U": "white", "R": "red", "F": "green", "D": "yellow", "L": "orange", "B": "blue"}
