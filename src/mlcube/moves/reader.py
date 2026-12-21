"""Camera frames in, moves in the solver's notation out: what the live app talks to.

Two readers with the same two methods, ``update`` and ``flush``:

- ``SequenceReader``: the turn model's inner features go to the sequence model, which writes
  down every kind of move (faces, slices, wide moves, whole-cube turns).
- ``AngleReader``: the older way, for turn models without a sequence model. It measures how far
  a single layer turned, so it knows faces and slices only, and needs slower turning.

``read_trace`` reads a whole solve again afterwards from what the network said of every frame
(``SequenceReader.trace``), with a prior over moves that the live reader cannot wait for.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np

from mlcube.analytics.trace import SolveTrace
from mlcube.detection.cube import CubeDetection
from mlcube.moves.decoder import TurnDecoder, to_moves
from mlcube.moves.sequence import (
    FPS,
    JOIN,
    SequenceDecoder,
    SequenceModel,
    decode,
    join_doubles,
    move_prior,
)
from mlcube.moves.tokens import N_TOKENS, move_of, parts, token, undoes
from mlcube.moves.turns import TimedMove
from mlcube.moves.view import DEFAULT_VIEW, SolverView


class MoveReader(Protocol):
    def update(
        self, frame: np.ndarray, cube: CubeDetection | None, timestamp: float
    ) -> list[TimedMove]: ...

    def flush(self) -> list[TimedMove]: ...


class AngleReader:
    """Turn estimates per frame, then whole quarter turns fitted to their angles."""

    def __init__(self, model, view: SolverView = DEFAULT_VIEW):
        self.model, self.view, self.decoder = model, view, TurnDecoder()

    def update(self, frame, cube, timestamp) -> list[TimedMove]:
        if cube is None:  # the decoder sees the gap in the timestamps
            return []
        return to_moves(self.decoder.update(self.model.predict(frame, cube, timestamp)), self.view)

    def flush(self) -> list[TimedMove]:
        return to_moves(self.decoder.flush(), self.view)


class SequenceReader:
    """Writes down moves as a speech recogniser writes words (``mlcube.moves.sequence``).

    ``LOST``: for this long without a cube it keeps looking where the cube last was; the
    network was trained the same way. After that the stream starts afresh.

    ``UNDO``: a move that turns back the one before (R R') is almost never made in a solve but
    often read during a regrip, so it is written only when the network is this sure of it.
    ``BLANK``: how much more "nothing" weighs than a move (``SequenceDecoder``). Both were chosen
    on left-out drills, still clips and unlabelled turning: together they cut moves invented
    while the cube is only held by about 40% and undo pairs by a third, at no cost on drills."""

    LOST = 0.5  # seconds
    JOIN = JOIN / FPS  # two flicks this close are one double
    SPREAD = 0.03  # the network marks a move's middle; a fast quarter turn lasts about 0.06 s
    UNDO = 0.8
    BLANK = 1.5

    def __init__(self, turn_model, sequence: SequenceModel, view: SolverView = DEFAULT_VIEW):
        self.turn_model, self.view = turn_model, view
        self.decoder = SequenceDecoder(sequence, self.BLANK)
        self._cube: CubeDetection | None = None
        self._seen = -np.inf
        self._end = -np.inf  # end of the last move written down
        self._held: tuple | None = None  # a quarter turn that may still become a double
        self._last: int | None = None  # token of the last move written down

    def update(self, frame, cube, timestamp) -> list[TimedMove]:
        if cube is not None:
            self._cube, self._seen = cube, timestamp
        elif self._cube is None:
            return []
        elif timestamp - self._seen > self.LOST:
            self._cube = None
            return self.flush()
        self.turn_model.remember(frame, timestamp)
        crop = self.turn_model.crop(frame, self._cube)
        heard = self.decoder.update(self.turn_model.features(crop)[0], timestamp)
        return self._named(self._joined(heard, timestamp))

    def flush(self) -> list[TimedMove]:
        self.turn_model.reset()
        return self._named(self._joined(self.decoder.flush(), np.inf))

    def trace(self) -> SolveTrace:
        """What the networks said of every frame since the reader was made: what the solve is
        saved with, to heal it and to train on it later. Complete after ``flush``, which keeps
        it; before that, the last ``decoder.context`` frames are still open. Frames without a
        cube for longer than ``LOST`` are missing, which shows as a gap in the times."""
        times, probs, features = zip(*self.decoder.log, strict=True) if self.decoder.log else (
            (), np.zeros((0, N_TOKENS)), np.zeros((0, 0)))  # fmt: skip
        names = [getattr(m, "name", "") for m in (self.turn_model, self.decoder.model)]
        return SolveTrace(
            times=np.array(times, float),
            probs=np.stack(probs) if times else probs,
            features=np.stack(features) if times else features,
            models=" + ".join(n for n in names if n),
        )

    def _joined(self, heard, now: float) -> list[tuple]:
        """Two quick flicks of one layer become one double. Until it is clear whether a second
        flick follows, the first is held back (``now`` runs ahead of the network's output by
        ``decoder.context`` frames)."""
        out = []
        for move in heard:
            held, self._held = self._held, None
            if held is not None:
                if held[0] == move[0] and move[1] - held[2] <= self.JOIN:
                    axis, layers, _ = parts(move[0])
                    out.append((token(axis, layers, 2), held[1], move[2], min(held[3], move[3])))
                    continue
                out.append(held)
            if parts(move[0])[2] == 2:
                out.append(move)
            else:
                self._held = move
        waiting = now - self.decoder.context / FPS - self.JOIN
        if self._held is not None and self._held[2] < waiting:
            out.append(self._held)
            self._held = None
        return out

    def _named(self, heard) -> list[TimedMove]:
        out = []
        for index, first, last, score in heard:
            if self._last is not None and undoes(self._last, index) and score < self.UNDO:
                continue
            self._last = index
            start = max(first - self.SPREAD, self._end)
            self._end = max(last + self.SPREAD, start)
            out.append(TimedMove(move_of(index, self.view), start, self._end))
        return out


# Chosen on left-out drills, still clips and unlabelled turning: a quarter fewer moves invented
# while the cube is held, three quarters fewer undo pairs, 2.5 points more right on drills.
PRIOR = move_prior(undo=-2.0, again=-1.0, insert=-0.25)


def read_trace(
    trace: SolveTrace, view: SolverView = DEFAULT_VIEW, prior: np.ndarray | None = PRIOR
) -> list[TimedMove]:
    """The moves of a whole solve from its trace: the most likely ones under ``prior``
    (``sequence.decode``), doubles joined, timed as the live reader times them."""
    if len(trace.times) == 0:
        return []
    heard = join_doubles(decode(np.asarray(trace.probs, np.float32), prior), JOIN)
    out, end = [], -np.inf
    for h in heard:
        start = max(float(trace.times[h.first]) - SequenceReader.SPREAD, end)
        end = max(float(trace.times[h.last]) + SequenceReader.SPREAD, start)
        out.append(TimedMove(move_of(h.token, view), start, end))
    return out
