"""Contact sheet of a rendered turn sequence with its labels drawn on, to check them by eye.

    python tools/synth/preview_turns.py data/synth/turns_v1/seq_000000 --out sheet.jpg

Red: outline of the turning layer from the body-frame label (``R``, ``t``, ``turn``).
Yellow dots: the same layer's piece centres from the camera-aligned label (``turn_camera``,
placed with the canonical pose), so they only sit on the red layer if the two agree.
Cyan: the 8 labelled cube corners. Text: move in progress and its ``camera_turns`` entry.
Each frame is shown plain and annotated, cropped around the cube.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from mlcube.data.synth_turns import _PIECE_CORNERS, SLOTS, axis_rotation  # noqa: E402
from mlcube.data.turn_sequences import load_sequence  # noqa: E402
from mlcube.geometry import CUBE_ROTATIONS, canonical_rotation, project  # noqa: E402

RED, YELLOW, CYAN = (60, 60, 240), (0, 230, 255), (240, 220, 40)
GREEN, WHITE, FONT = (80, 220, 80), (255, 255, 255), cv2.FONT_HERSHEY_SIMPLEX


def draw(image: np.ndarray, label: dict, camera_turns: dict) -> tuple[np.ndarray, list[str]]:
    R, t, K = np.array(label["R"]), np.array(label["t"]), label["K"]
    for x, y in label["corners"]:
        cv2.circle(image, (int(x), int(y)), 2, CYAN, -1, cv2.LINE_AA)
    turn, cam = label["turn"], label["turn_camera"]
    lines = [f"#{label['frame']} t={label['timestamp']:.3f}s done={label['moves_done']}"]
    if turn:
        axis = int(np.argmax(turn["axis"]))
        layer = SLOTS[SLOTS[:, axis] == turn["layer"]]
        rot = axis_rotation(turn["axis"], turn["angle"])
        verts = ((layer[:, None, :] + _PIECE_CORNERS[None]).reshape(-1, 3)) @ rot.T
        hull = cv2.convexHull(project(verts, R, t, K).astype(np.float32))
        cv2.polylines(image, [hull.astype(np.int32)], True, RED, 1, cv2.LINE_AA)

        Rc, k = canonical_rotation(R)
        canon = SLOTS @ CUBE_ROTATIONS[k]  # rows: g.T @ slot, the same pieces in canonical axes
        sel = canon[np.rint(canon[:, cam["axis"]]) == cam["layer"]]
        moved = sel @ axis_rotation(np.eye(3)[cam["axis"]], cam["angle"]).T
        for x, y in project(moved, Rc, t, K):
            cv2.circle(image, (int(x), int(y)), 1, YELLOW, -1, cv2.LINE_AA)
        move = label["move"]
        lines.append(f"{move['move']} {move['progress'] * 100:.0f}%  body angle "
                     f"{math.degrees(turn['angle']):+.0f}")  # fmt: skip
        lines.append(f"cam axis {cam['axis']} layer {cam['layer']:+d} "
                     f"angle {math.degrees(cam['angle']):+.0f}")  # fmt: skip
        ct = camera_turns.get(move["index"])
        if ct:
            lines.append(f"CameraTurn a{ct['axis']} l{ct['layer']:+d} q{ct['quarter_turns']:+d}")
    elif label["rotation"]:
        rot = label["rotation"]
        lines.append(f"rotation {rot['move']} {math.degrees(rot['angle']):+.0f}")
    x1, y1, x2, y2 = (int(v) for v in label["bbox"])
    cv2.rectangle(image, (x1, y1), (x2, y2), GREEN, 1)
    return image, lines


def crop(image: np.ndarray, bbox, size: int) -> np.ndarray:
    x1, y1, x2, y2 = bbox
    cx, cy, half = (x1 + x2) / 2, (y1 + y2) / 2, max(x2 - x1, y2 - y1) * 0.8
    h, w = image.shape[:2]
    a, b = int(max(0, cx - half)), int(max(0, cy - half))
    patch = image[b : int(min(h, cy + half)), a : int(min(w, cx + half))]
    return cv2.resize(patch, (size, size))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--frames", type=int, nargs="*", help="frame indices (default: spread)")
    parser.add_argument("--n", type=int, default=12)
    parser.add_argument("--tile", type=int, default=360)
    args = parser.parse_args()

    seq = load_sequence(args.sequence)
    busy = [lab["frame"] for lab in seq.labels if lab["turn"] or lab["rotation"]]
    wanted = args.frames or [busy[int(i)] for i in np.linspace(0, len(busy) - 1, args.n)]
    camera_turns = {c["move_index"]: c for c in seq.info["camera_turns"]}
    tiles = []
    for frame, label in seq.frames():
        if frame.index not in wanted:
            continue
        image, lines = draw(frame.image.copy(), label, camera_turns)
        raw = crop(frame.image, label["bbox"], args.tile)
        tile = crop(image, label["bbox"], args.tile)
        for j, text in enumerate(lines):
            y = 18 + 18 * j
            cv2.putText(tile, text, (6, y), FONT, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(tile, text, (6, y), FONT, 0.5, WHITE, 1, cv2.LINE_AA)
        tiles.append(np.hstack([raw, tile]))
    cols = 2
    while len(tiles) % cols:
        tiles.append(np.zeros_like(tiles[0]))
    rows = [np.hstack(tiles[i : i + cols]) for i in range(0, len(tiles), cols)]
    cv2.imwrite(str(args.out), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"{len(wanted)} frames -> {args.out}")


if __name__ == "__main__":
    main()
