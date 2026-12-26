"""Read a solve again from its saved video, with all the time it takes: what healing reads.

Live, every frame is read once, in real time. A timed solve's video (``SolveRecord.video``) can be
read again afterwards in a queue, with no time limit, and so read better:

- Test-time augmentation: every frame's crop stack in the 8 flips and quarter turns of the crop
  (``turn_model.d4_image``; the sequence model was trained on all 8). Each version's features go
  through the sequence model on their own, its probabilities are mapped back to the moves of the
  plain crop (``tokens.d4_tokens``) and combined (``probabilities``: the mean of their logarithms,
  softened, as that scored the true moves best on drills the model had not seen).
- Colours of every sticker in view on every frame, not 12 a second: the top face and the strip of
  the side below it (``facing.FacingTracker`` with ``facelets``, the strip cut ``parallel``), in
  ``Sighting.facelets``. Stickers that may be on the move are left out (``unsettled``): those a
  move carries, around each move the sequence model writes down; and whole frames in which the
  turn model sees a layer out of line with no move near, or the picture changes fast.
- ``motion``: how much the cube's picture changed since the frame before (mean absolute
  difference of the two grey crops, cut with the same box, 0..1), for finding still moments.

    trace = reread(record, folder)                 # SolveTrace(source="video")
    trace.save(folder / f"{stem}.video.npz")

``progress(fraction, text)``, when given, is told how far the reading has got, every
``PROGRESS_FRAMES`` frames (``SCANNED`` of it when every frame is through the models).

The detector, ``CubeTracker``, turn model and sequence model are the app's (``scripts/cube_app.py``
defaults), so the frames read and the plain crop's features are those the live reader would see,
up to the video's compression. Frames are timed by the capture times the timer app saved with
the video (``<stem>.frames.npy``, ``web.recorder``), so frames dropped while recording shift
nothing; without them from ``record.video_start`` at the video's frame rate. A stretch of more
than ``SequenceReader.LOST`` without a cube is left out, as live.
"""

from __future__ import annotations

import math
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from mlcube.analytics.solve import SolveRecord
from mlcube.analytics.trace import SolveTrace
from mlcube.capture.video import VideoFile
from mlcube.detection.cube import CubeTracker
from mlcube.moves.facing import FacingTracker, look
from mlcube.moves.hold import Sighting
from mlcube.moves.reader import SequenceReader
from mlcube.moves.sequence import mix, on_clock
from mlcube.moves.tokens import N_TOKENS, d4_tokens, move_of
from mlcube.moves.turn_model import (
    crop_square,
    d4_image,
    history,
    square_around,
    to_input,
)
from mlcube.moves.view import SolverView
from mlcube.state.cube import apply_move
from mlcube.web.paths import MODELS

DETECTOR = MODELS / "cube_det_v3.mlpackage"
TURN_MODEL = MODELS / "turn_v6.mlpackage"
SEQUENCE_MODEL = MODELS / ("seq_v4.npz" if (MODELS / "seq_v4.npz").exists() else "seq_v4.pt")
# Crop transforms in the order they are added: the plain crop, the quarter and half turns, then
# the mirrors (``tta=4`` is the turns only).
ORDER = (0, 3, 5, 6, 1, 2, 4, 7)
TURNING = 256  # column of the turn model's "a layer is out of line" logit in its features
MOTION_SIDE = 64  # px of the grey crops ``motion`` compares
_CENTRES = [9 * f + 4 for f in range(6)]
PROGRESS_FRAMES = 30  # frames between progress reports
SCANNED = 0.9  # share of the progress for the pass over the frames; the rest: moves and colours


@dataclass
class VideoPass:
    """One pass over a video, before the sequence model: one row per frame read (and per frame
    mixed in between, for a slow camera: ``clocked``).

    ``segments`` numbers the stretches with the cube in view; the sequence model reads each on its
    own. ``features``: (n, versions, n_in), version v from crop transform ``ks[v]``. ``looks``:
    what ``facing.look`` saw where the detector found the cube, else None. ``boxes``: (n, 4) the
    box the crops were cut around."""

    times: np.ndarray
    segments: np.ndarray
    features: np.ndarray
    ks: tuple[int, ...]
    motion: np.ndarray
    looks: list = field(default_factory=list)
    frames: int = 0  # frames in the video
    seconds: float = 0.0  # time the pass took
    boxes: np.ndarray | None = None

    @property
    def turning(self) -> np.ndarray:
        """(n,) probability that a layer is out of line, averaged over the versions (the same
        question for every flip of the crop)."""
        logit = np.clip(self.features[:, :, TURNING].astype(np.float32), -50, 50)
        return (1 / (1 + np.exp(-logit))).mean(1)


def clocked(scan: VideoPass) -> VideoPass:
    """The pass on a 60 Hz clock, if the camera was slower (``sequence.on_clock``): the sequence
    model and ``OfflineReader``'s numbers of frames expect that. The mixed frames show no colours,
    and the picture's change since the last frame is shared out among the steps to this one."""
    parts = []
    for s in np.unique(scan.segments):  # each stretch on its own, as it is read
        at = np.flatnonzero(scan.segments == s)
        a, b, w = on_clock(scan.times[at])
        parts.append((at[a], at[b], w))
    if not parts or sum(len(p[0]) for p in parts) == len(scan.times):
        return scan
    rows = a, b, _ = tuple(np.concatenate(p) for p in zip(*parts, strict=True))
    steps = np.bincount(b, minlength=len(scan.times))
    return replace(
        scan,
        times=mix(scan.times, rows),
        segments=scan.segments[b],
        features=mix(scan.features, rows),
        motion=(scan.motion / steps)[b].astype(np.float32),
        looks=[scan.looks[j] if i == j else None for i, j in zip(a, b, strict=True)]
        if scan.looks
        else [],
        boxes=None if scan.boxes is None else mix(scan.boxes, rows),
    )


def network_features(model, crops: list[np.ndarray]) -> np.ndarray:
    """``model.features`` of a batch; a Core ML package is asked for all of them at once, which
    is about four times faster than one by one."""
    coreml = getattr(model, "_coreml", None)
    if coreml is None:
        return np.asarray(model.features(np.stack(crops)), np.float32)
    if not model._has_inner:  # noqa: SLF001
        raise ValueError("this package has no inner features: export it with --inner")
    x = to_input(np.stack(crops))
    rows = coreml.predict([{model._input: x[i : i + 1]} for i in range(len(x))])  # noqa: SLF001
    return np.stack([np.concatenate([r["inner"].ravel(), r["heads"].ravel()]) for r in rows])


def _grey(image: np.ndarray, square) -> np.ndarray:
    small = crop_square(image, *square, MOTION_SIDE)
    return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32)


class OfflineReader:
    """The app's models, loaded once, for reading videos again. Any of them may be given as an
    object (tests): ``detector.detect(image)``, a ``TurnModel``-like ``turn_model`` and a
    ``SequenceModel``-like ``sequence`` (``context``, ``probabilities``, ``name``)."""

    LOST = SequenceReader.LOST
    BATCH = 32  # frames per call of the turn model (times the versions)
    # Which stickers may be on the move (``unsettled``). Chosen on the training drills: the top's
    # stickers on every frame read 95% right, the settled ones 98.4%. Leaving out only what a move
    # carries, not the whole frame, keeps 39 sightings a second of a real solve instead of 5.
    STILL_TURNING = 0.5
    STILL_MOVE = 0.3
    STILL_NEAR = 8  # frames to either side whose moves count
    STILL_MOTION = 0.08
    # How the versions' probabilities are combined, and softened: chosen on training drills left
    # out of sequence models trained without them (``train_sequence_model.py --folds``).
    MODE = "log"
    TEMPERATURE = 1.5

    def __init__(self, detector=None, turn_model=None, sequence=None):
        if detector is None or isinstance(detector, (str, Path)):
            from mlcube.detection.learned import LearnedCubeDetector

            detector = LearnedCubeDetector(detector or DETECTOR)
        if turn_model is None or isinstance(turn_model, (str, Path)):
            from mlcube.moves.turn_model import TurnModel

            turn_model = TurnModel(turn_model or TURN_MODEL)
        if sequence is None or isinstance(sequence, (str, Path)):
            from mlcube.moves.sequence import SequenceModel

            sequence = SequenceModel(sequence or SEQUENCE_MODEL)
        self.detector, self.turn_model, self.sequence = detector, turn_model, sequence

    @property
    def models(self) -> str:
        names = [getattr(m, "name", "") for m in (self.turn_model, self.sequence)]
        return " + ".join(n for n in names if n)

    # ------------------------------------------------------------------ the pass
    def scan(
        self,
        video: str | Path,
        t0: float = 0.0,
        tta: int = 8,
        facing: FacingTracker | None = None,
        captured: np.ndarray | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> VideoPass:
        """Every frame of ``video`` (times ``t0`` + the clip's own, or each frame's capture time
        from ``captured``): the cube found and tracked as live, its crop stack in ``tta`` versions
        through the turn model, motion, and with ``facing`` what its face reader sees.
        ``progress``: told the share of the frames done (times ``SCANNED``) now and then. A slow
        camera's pass comes on a 60 Hz clock (``clocked``)."""
        if not 1 <= tta <= len(ORDER):
            raise ValueError(f"tta must be 1 to {len(ORDER)}")
        ks, model = ORDER[:tta], self.turn_model
        offsets, size, margin = tuple(model.offsets), model.size, model.margin
        tracker, recent = CubeTracker(), deque()
        cube, seen, segment, frames = None, -math.inf, -1, 0
        times, segments, motion, looks, boxes, feats, waiting = [], [], [], [], [], [], []
        started = time.perf_counter()

        def run():
            if waiting:
                out = network_features(model, waiting)
                feats.append(out.reshape(-1, len(ks), out.shape[-1]).astype(np.float16))
                waiting.clear()

        with VideoFile(video) as clip:
            total = clip.frame_count or (len(captured) if captured is not None else 0)
            for frame in clip.frames():
                frames += 1
                if progress is not None and frames % PROGRESS_FRAMES == 1:
                    done = min(frames - 1, total) / total if total else 0.0
                    progress(SCANNED * done, f"frame {frames - 1} of {total or '?'}")
                t, image = _frame_time(frame, t0, captured, clip.fps), frame.image
                det = tracker.update(self.detector.detect(image))
                if det is not None:
                    if cube is None:
                        segment += 1
                        recent.clear()
                    cube, seen = det, t
                elif cube is None:
                    continue
                elif t - seen > self.LOST:
                    cube = None
                    continue
                recent.append((t, image))  # as ``TurnModel.remember``
                while len(recent) > 2 and recent[1][0] < t - max(offsets):
                    recent.popleft()
                stamps = [s for s, _ in recent]
                square = square_around(cube.box, margin)
                stack = np.concatenate(
                    [crop_square(recent[i][1], *square, size) for i in history(stamps, t, offsets)],
                    axis=2,
                )
                waiting += [d4_image(stack, k) for k in ks]
                change = 0.0
                if len(recent) > 1:
                    before = _grey(recent[-2][1], square)
                    change = float(np.abs(_grey(image, square) - before).mean() / 255)
                times.append(t)
                segments.append(segment)
                motion.append(change)
                boxes.append(cube.box)
                shown = look(image, det, facing.reader, parallel=True) if facing and det else None
                looks.append(shown)
                if len(waiting) >= self.BATCH * len(ks):
                    run()
        run()
        width = feats[0].shape[-1] if feats else 0
        return clocked(
            VideoPass(
                times=np.array(times, float),
                segments=np.array(segments, int),
                features=np.concatenate(feats)
                if feats
                else np.zeros((0, len(ks), width), np.float16),
                ks=ks,
                motion=np.array(motion, np.float32),
                looks=looks,
                frames=frames,
                seconds=time.perf_counter() - started,
                boxes=np.array(boxes, float).reshape(-1, 4),
            )
        )

    # ------------------------------------------------------------------ the moves
    def versions(self, scan: VideoPass) -> np.ndarray:
        """(n, versions, N_TOKENS): the sequence model's probabilities for each version of the
        crop, mapped back to the moves of the plain crop. Each stretch of the cube in view is read
        on its own and padded at both ends with its first and last frame, as the live decoder
        pads them, so the plain version gives the live reader's probabilities."""
        n, c = len(scan.times), self.sequence.context
        out = None
        for s in np.unique(scan.segments):
            rows = np.flatnonzero(scan.segments == s)
            for v, k in enumerate(scan.ks):
                x = scan.features[rows, v].astype(np.float32)
                x = np.concatenate([np.repeat(x[:1], c, 0), x, np.repeat(x[-1:], c, 0)])
                p = np.asarray(self.sequence.probabilities(x), np.float32)[c : c + len(rows)]
                if out is None:
                    out = np.zeros((n, len(scan.ks), p.shape[1]), np.float32)
                out[rows, v] = p[:, d4_tokens(k)]  # plain move i is move table[i] of version k
        return np.zeros((0, len(scan.ks), 0), np.float32) if out is None else out

    def probabilities(
        self, scan: VideoPass, mode: str | None = None, temperature: float | None = None
    ) -> np.ndarray:
        """(n, N_TOKENS) per frame, the versions combined: ``log``, the mean of their logarithms,
        or ``mean``, of the probabilities (default ``MODE``); then softened by ``temperature``
        (default ``TEMPERATURE``): p ** (1 / T), renormalised."""
        mode = mode or self.MODE
        temperature = self.TEMPERATURE if temperature is None else temperature
        each = np.log(np.maximum(self.versions(scan), 1e-12))
        if mode == "mean":
            logp = np.log(np.maximum(np.exp(each).mean(1), 1e-12))
        elif mode == "log":
            logp = each.mean(1)
        else:
            raise ValueError(f"unknown mode {mode!r}")
        logp = logp / temperature
        p = np.exp(logp - logp.max(1, keepdims=True)) if len(logp) else np.exp(logp)
        return p / p.sum(1, keepdims=True)

    # ------------------------------------------------------------------ the colours
    def unsettled(self, scan: VideoPass, probs: np.ndarray, view: SolverView) -> np.ndarray:
        """(n, 54) bool: the stickers (positions as held) that may be on the move in each frame.
        The sequence model marks the middle of each move: the stickers a move carries count from
        ``STILL_NEAR`` frames before a frame that writes it down with ``STILL_MOVE`` probability
        to as many after (within one stretch). Every sticker counts where the turn model sees a
        layer out of line and no move is near, and where the picture changes fast (``motion``)."""
        n = len(scan.times)
        hit = np.zeros((n, N_TOKENS - 1), bool)
        w = self.STILL_NEAR
        for s in np.unique(scan.segments):
            rows = np.flatnonzero(scan.segments == s)
            padded = np.pad(probs[rows, 1:], ((w, w), (0, 0)))
            near = np.max([padded[i : i + len(rows)] for i in range(2 * w + 1)], axis=0)
            hit[rows] = near >= self.STILL_MOVE
        out = (hit.astype(np.int32) @ _carried(view)[1:].astype(np.int32)) > 0
        blind = (scan.turning >= self.STILL_TURNING) & ~hit.any(1)
        out[blind | (scan.motion >= self.STILL_MOTION)] = True
        return out

    def sightings(self, scan: VideoPass, facing: FacingTracker, unsettled: np.ndarray) -> list:
        """The tracker's judgement of every frame it could read whose centres are settled, in time
        order, without the stickers that may be on the move (``facelets`` NaN, ``up_logp``
        uniform)."""
        out = []
        for t, seen, moving in zip(scan.times, scan.looks, unsettled, strict=True):
            if seen is None or moving[_CENTRES].any():
                continue
            s = facing.judge(seen, float(t))
            faces, up = s.facelets, s.up_logp
            if moving.any() and faces is not None:
                faces = np.where(moving[:, None], np.nan, faces)
                faces = faces if np.isfinite(faces[:, 0]).any() else None
            if moving[:9].any() and up is not None:
                up = np.where(moving[:9, None], math.log(1 / 6), up)
            out.append(Sighting(s.time, s.hold_logp, up, faces))
        facing.sightings = out
        return out

    # ------------------------------------------------------------------ all of it
    def read(
        self,
        video: str | Path,
        t0: float = 0.0,
        view: SolverView | None = None,
        start_state: str | None = None,
        palette: np.ndarray | None = None,
        tta: int = 8,
        mode: str | None = None,
        captured: np.ndarray | None = None,
        progress: Callable[[float, str], None] | None = None,
    ) -> SolveTrace:
        """A ``SolveTrace`` of a whole video (``source="video"``), times ``t0`` + the clip's, or
        each frame's capture time from ``captured``. ``progress``: see the module docstring."""
        facing = FacingTracker(start_state, view or SolverView("overhead"), palette,
                               facelets=True)  # fmt: skip
        scan = self.scan(video, t0, tta, facing, captured, progress)
        if progress is not None:
            progress(SCANNED, "finding the moves and colours")
        return self.trace(scan, facing, mode)

    def trace(self, scan: VideoPass, facing: FacingTracker, mode: str | None = None) -> SolveTrace:
        probs = self.probabilities(scan, mode)
        sightings = self.sightings(scan, facing, self.unsettled(scan, probs, facing.view))
        return SolveTrace(
            times=scan.times,
            probs=probs,
            features=scan.features[:, 0].astype(np.float32),
            sightings=sightings,
            models=self.models,
            source="video",
            tta=len(scan.ks),
            motion=scan.motion,
        )


@cache
def _carried(view: SolverView) -> np.ndarray:
    """(N_TOKENS, 54) bool: the positions (as held) whose sticker each move changes."""
    ident = "".join(chr(256 + i) for i in range(54))
    out = np.zeros((N_TOKENS, 54), bool)
    for t in range(1, N_TOKENS):
        moved = apply_move(ident, move_of(t, view))
        out[t] = [a != b for a, b in zip(moved, ident, strict=True)]
    return out


def _frame_time(frame, t0: float, captured: np.ndarray | None, fps: float) -> float:
    """A frame's capture time: from ``captured`` (one per frame of the file), past its end
    counted on at the clip's rate; without it ``t0`` + the clip's own time."""
    if captured is None or not len(captured):
        return t0 + frame.timestamp
    if frame.index < len(captured):
        return float(captured[frame.index])
    return float(captured[-1]) + (frame.index - len(captured) + 1) / fps


_READER: OfflineReader | None = None


def reread(
    record: SolveRecord,
    folder: str | Path,
    tta: int = 8,
    reader: OfflineReader | None = None,
    progress: Callable[[float, str], None] | None = None,
) -> SolveTrace:
    """A solve read again from its video (``record.video``, in ``folder``), on the record's clock:
    each frame's capture time from ``<stem>.frames.npy`` when the timer app saved it, else from
    ``record.video_start`` (the capture time of the video's first frame) at the video's rate. The
    models are loaded once per process unless ``reader`` is given. ``progress(fraction, text)``:
    told how far the reading has got, now and then (see the module docstring)."""
    from mlcube.web.recorder import load_times

    global _READER
    if not record.video:
        raise ValueError("the solve has no video")
    if reader is None:
        _READER = _READER or OfflineReader()
        reader = _READER
    start = record.video_start if record.video_start is not None else record.start or 0.0
    video = Path(folder) / record.video
    return reader.read(
        video,
        t0=start,
        view=SolverView(record.view) if record.view else None,
        start_state=record.start_state,
        tta=tta,
        captured=load_times(video),
        progress=progress,
    )
