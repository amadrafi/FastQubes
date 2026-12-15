"""Ground truth for turn tracking: synthetic sequence folders and recorded drill clips.

A synthetic sequence (``tools/synth/render_turns.py``) is a folder holding

- ``<name>.mp4`` + ``<name>.json``: a clip in the recorded-clip format (``capture.video``),
  so every pipeline reads it like real footage;
- ``frames.jsonl``: one label per frame (``synth_turns.Shot.label``): ``timestamp``, pose
  ``R``/``t``, ``K``, ``state``, ``turn`` (body axis one-hot, layer, angle turned so far),
  ``turn_camera`` (the same in camera-aligned axes, angle wrapped as in
  ``mlcube.moves.turns``), ``move`` (index into ``moves``, progress), ``rotation`` (a
  whole-cube rotation in progress), ``moves_done``, ``corners``, ``bbox``;
- ``sequence.json``: start and end state, ``moves`` (body-frame notation with start/end
  times, rotations included, so start + moves = end), ``camera_turns`` (one per layer turn,
  camera-aligned at the move's midpoint frame), ``rotations``, fps, TPS, view, exposure.

A drill clip (``scripts/record_drills.py``) is a recorded clip whose sidecar says which
algorithm was performed how many times; its ground truth is the expected move sequence only.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from mlcube.capture.video import ClipWriter, VideoFile, sidecar_path
from mlcube.capture.webcam import Frame
from mlcube.data.algorithms import DRILLS, VIEWS
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.turns import CameraTurn, TimedMove

SEQUENCE_FILE = "sequence.json"
LABELS_FILE = "frames.jsonl"


class SequenceWriter:
    """Writes one synthetic sequence folder. Frames are never dropped."""

    def __init__(self, folder: str | Path, name: str, fps: float, meta: dict | None = None):
        if name == Path(SEQUENCE_FILE).stem:
            raise ValueError(f"{name!r} would make the clip's sidecar clash with {SEQUENCE_FILE}")
        self.folder = Path(folder)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.video = self.folder / f"{name}.mp4"
        meta = {"tag": "synth_turns", "synthetic": True, "sequence": SEQUENCE_FILE, **(meta or {})}
        self._clip = ClipWriter(self.video, fps, meta)
        self._labels = (self.folder / LABELS_FILE).open("w")

    def add(self, image: np.ndarray, label: dict) -> None:
        self._clip.write(image, label["timestamp"], block=True)
        self._labels.write(json.dumps(label) + "\n")

    def close(self, sequence: dict) -> Path:
        """Finalise the clip and write ``sequence.json``. Returns the folder."""
        self._clip.close()
        self._labels.close()
        info = {**sequence, "video": self.video.name}
        (self.folder / SEQUENCE_FILE).write_text(json.dumps(info, indent=1))
        return self.folder


@dataclass
class TurnSequence:
    """One synthetic sequence read back: clip, ground truth and per-frame labels."""

    folder: Path
    info: dict  # sequence.json
    labels: list[dict]  # frames.jsonl, one per frame of the clip

    @property
    def video(self) -> Path:
        return self.folder / self.info["video"]

    @property
    def fps(self) -> float:
        return float(self.info["fps"])

    @property
    def start_state(self) -> str:
        return self.info["start_state"]

    @property
    def end_state(self) -> str:
        return self.info["end_state"]

    def moves(self, rotations: bool = True) -> list[TimedMove]:
        """Body-frame moves with times; ``rotations=False`` keeps layer turns only."""
        return [
            TimedMove(Move.parse(m["move"]), m["start"], m["end"])
            for m in self.info["moves"]
            if rotations or not m["rotation"]
        ]

    def rotations(self) -> list[TimedMove]:
        rotations = self.info["rotations"]
        return [TimedMove(Move.parse(r["move"]), r["start"], r["end"]) for r in rotations]

    def camera_turns(self) -> list[CameraTurn]:
        return [
            CameraTurn(c["axis"], c["layer"], c["quarter_turns"], c["start"], c["end"])
            for c in self.info["camera_turns"]
        ]

    def open(self) -> VideoFile:
        return VideoFile(self.video)

    def frames(self) -> Iterator[tuple[Frame, dict]]:
        """Decoded frames with their labels, in order."""
        with self.open() as clip:
            for frame in clip.frames():
                yield frame, self.labels[frame.index]


def load_sequence(folder: str | Path) -> TurnSequence:
    folder = Path(folder)
    info = json.loads((folder / SEQUENCE_FILE).read_text())
    with (folder / LABELS_FILE).open() as f:
        labels = [json.loads(line) for line in f if line.strip()]
    return TurnSequence(folder, info, labels)


def find_sequences(root: str | Path) -> list[Path]:
    """Every sequence folder under ``root`` (the root itself may be one)."""
    return sorted(p.parent for p in Path(root).rglob(SEQUENCE_FILE))


# ------------------------------------------------------------------- drills
def drill_clip_path(folder: str | Path, name: str) -> Path:
    """data/raw/<session>/drill_<name>_<n>.mp4 with the next free n."""
    from mlcube.capture.recorder import next_clip_path

    return next_clip_path(Path(folder), f"drill_{name}")


def drill_meta(name: str, alg: str, reps: int, view: str, **extra) -> dict:
    parse_sequence(alg)  # refuse a drill the reader could not expand
    return {"tag": f"drill_{name}", "drill": alg, "drill_name": name, "reps": int(reps),
            "view": view, **extra}  # fmt: skip


class DrillMenu:
    """Which drill, how many reps, which view: the state the keys change."""

    def __init__(self, drill: str, reps: int, view: str):
        self.names = list(DRILLS)
        self.index = self.names.index(drill)
        self.reps, self.view = reps, view

    @property
    def name(self) -> str:
        return self.names[self.index]

    @property
    def alg(self) -> str:
        return DRILLS[self.name]

    def key(self, key: int) -> bool:
        """Apply a key press; True if it was one of the menu's keys."""
        if key == ord("n"):
            self.index = (self.index + 1) % len(self.names)
        elif key == ord("p"):
            self.index = (self.index - 1) % len(self.names)
        elif key in (ord("+"), ord("=")):
            self.reps += 1
        elif key == ord("-"):
            self.reps = max(1, self.reps - 1)
        elif key == ord("v"):
            self.view = VIEWS[(VIEWS.index(self.view) + 1) % len(VIEWS)]
        else:
            return False
        return True

    def meta(self, **extra) -> dict:
        return drill_meta(self.name, self.alg, self.reps, self.view, **extra)


@dataclass
class DrillClip:
    """A recorded drill: ``alg`` performed ``reps`` times, camera at ``view``."""

    video: Path
    name: str
    alg: str
    reps: int
    view: str

    @property
    def expected(self) -> list[Move]:
        """The move sequence the clip should decode to (solver notation, no timings)."""
        return parse_sequence(self.alg) * self.reps


def load_drill(video: str | Path) -> DrillClip:
    video = Path(video)
    meta = json.loads(sidecar_path(video).read_text())["meta"]
    if "drill" not in meta:
        raise ValueError(f"{video.name} is not a drill clip (no 'drill' in its sidecar)")
    name = meta.get("drill_name", meta["tag"].removeprefix("drill_"))
    return DrillClip(video, name, meta["drill"], int(meta["reps"]), meta.get("view", "facing"))
