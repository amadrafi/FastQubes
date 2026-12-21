"""Find when each known move happens in the training clips, with a trained sequence model.

    python scripts/align_tokens.py data/annotated/seq_v1 --model models/seq_v1.pt

Writes ``<data>/aligned.json``: per drill clip, each move's token, time and how clearly the
model heard it. ``build_turn_dataset.py --aligned`` turns that into frame labels, so that the
turn model's own vision can learn the moves it did not know (wide moves, slices, rotations).
Test clips are left out. Also reports how far the times are from the true ones on animated
solves, where those are known.
"""

import argparse
import json
from pathlib import Path

import numpy as np

from mlcube.data.turn_sequences import load_sequence
from mlcube.moves.sequence import SequenceModel, align_tokens


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    model, out, off, dur = SequenceModel(args.model), {}, [], []
    for f in sorted(args.data.glob("*.npz")):
        d = np.load(f)
        if bool(d["test"]):
            continue
        times, tokens = d["times"], [int(t) for t in d["y"][0]]
        heard = align_tokens(model.probabilities(d["x"][0].astype(np.float32)), tokens)
        middle = [float(times[(h.first + h.last) // 2]) for h in heard]
        if f.stem.startswith("drill_"):
            out[str(d["clip"])] = [
                {"token": h.token, "t": t, "score": round(h.score, 3)}
                for h, t in zip(heard, middle, strict=True)
            ]
            s = np.array([h.score for h in heard])
            print(f"{f.stem}: {len(s)} moves, {(s < 0.2).sum()} barely heard")
            continue
        folder = Path(str(d["clip"])).parent
        moves = json.loads((folder / "sequence.json").read_text())["moves"]
        assert load_sequence(folder).video.stem == f.stem and len(moves) == len(heard)
        for h, t, m in zip(heard, middle, moves, strict=True):
            if h.score > 0.5:
                off.append(t - (m["start"] + m["end"]) / 2)
                dur.append(m["end"] - m["start"])
    (args.data / "aligned.json").write_text(json.dumps(out))
    off, dur = 1000 * np.array(off), 1000 * np.array(dur)
    lo, mid, hi = np.percentile(off, [5, 50, 95])
    print(f"animated solves: written {mid:+.0f} ms from a move's middle (90% within {lo:+.0f} to "
          f"{hi:+.0f} ms); moves last {np.median(dur):.0f} ms (median)")  # fmt: skip


if __name__ == "__main__":
    main()
