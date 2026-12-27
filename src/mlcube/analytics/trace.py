"""What the models saw during a solve, frame by frame, kept next to the solve's record.

The record holds the moves as first read. Healing them later, and training on healed solves,
needs what they were read from: the sequence model's probabilities for every frame, the features
it read them from and the colours seen. No images are kept; a solve takes about a megabyte.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from mlcube.moves.hold import Sighting


@dataclass
class SolveTrace:
    times: np.ndarray  # (n,) seconds, the capture clock of the record
    probs: np.ndarray  # (n, N_TOKENS) per frame, camera-aligned tokens (``moves.tokens``)
    features: np.ndarray | None = None  # (n, n_in) what the sequence model read
    sightings: list[Sighting] = field(default_factory=list)  # in time order
    models: str = ""  # the models that made it
    source: str = "live"  # "live": read while solving; "video": read again from the saved video
    tta: int = 1  # versions of each frame (flips and quarter turns of the crop) averaged
    motion: np.ndarray | None = None  # (n,) how much the cube's picture changed, per frame
    # "pose": the sightings hold every sticker in view, and only still ones (``moves.stickers``);
    # "": the face seen best and a strip beside it (``moves.facing``)
    stickers: str = ""
    view: str = ""  # the camera's view, where the video showed it; "": the record's

    def save(self, path: str | Path) -> None:
        s = self.sightings
        arrays = {"times": self.times, "probs": np.asarray(self.probs, np.float16)}
        if self.features is not None:
            arrays["features"] = np.asarray(self.features, np.float16)
        if self.motion is not None:
            arrays["motion"] = np.asarray(self.motion, np.float32)
        if any(x.facelets is not None for x in s):
            arrays["sight_facelets"] = np.array(
                [np.full((54, 6), np.nan) if x.facelets is None else x.facelets for x in s],
                np.float16,
            ).reshape(len(s), 54, 6)
        none = np.full((9, 6), np.nan)
        np.savez_compressed(
            path,
            **arrays,
            models=self.models,
            source=self.source,
            tta=self.tta,
            stickers=self.stickers,
            view=self.view,
            sight_times=np.array([x.time for x in s], float),
            sight_hold=np.array([x.hold_logp for x in s], np.float32).reshape(len(s), 24),
            sight_up=np.array(
                [none if x.up_logp is None else x.up_logp for x in s], np.float32
            ).reshape(len(s), 9, 6),
        )

    @classmethod
    def load(cls, path: str | Path) -> SolveTrace:
        with np.load(path) as d:
            n = len(d["sight_times"])
            faces = d["sight_facelets"].astype(np.float32) if "sight_facelets" in d else [None] * n
            sightings = [
                Sighting(float(t), h, None if np.isnan(u).any() else u,
                         None if f is None or np.isnan(f).all() else f)
                for t, h, u, f in zip(d["sight_times"], d["sight_hold"], d["sight_up"], faces,
                                      strict=True)
            ]  # fmt: skip
            return cls(
                times=d["times"],
                probs=d["probs"].astype(np.float32),
                features=d["features"].astype(np.float32) if "features" in d else None,
                sightings=sightings,
                models=str(d["models"]),
                source=str(d["source"]) if "source" in d else "live",
                tta=int(d["tta"]) if "tta" in d else 1,
                motion=d["motion"] if "motion" in d else None,
                stickers=str(d["stickers"]) if "stickers" in d else "",
                view=str(d["view"]) if "view" in d else "",
            )
