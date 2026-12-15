"""Live cube app: show the cube around to the camera and watch its faces fill in.

The learned detector finds the cube, the face reader reads the face turned towards the camera,
and the scan accumulator builds the cube's legal state from those readings. When the state is
certain the app signals it (banner, green flash, sound) and prints the state and a solution;
the result stays on screen until r. SPACE then switches to turn tracking: the turn model reads
every frame, the move decoder writes the moves in notation, and the panel shows live TPS.
SPACE again ends the solve and prints its moves, counts and TPS (saved with --solves).

    python scripts/cube_app.py --camera 0 --turn-model models/turn_v1.mlpackage
    python scripts/cube_app.py --video data/raw/20261121/near_02.mp4 --save out.mp4 --no-window
    python scripts/cube_app.py --video clip.mp4 --track --turn-model models/turn_v1.pt

--view says where the camera is relative to the solver, which decides what R, U, F are:
facing (webcam on the monitor looking at the solver), behind (over the shoulder) or top_down.

Keys: r reset | d debug (junction spots, face candidates) | SPACE solve mode | q quit
"""

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2

from mlcube.capture.video import ClipWriter, VideoFile
from mlcube.capture.webcam import Webcam
from mlcube.detection.learned import LearnedCubeDetector
from mlcube.moves.view import PRESETS, SolverView
from mlcube.state.accumulator import ScanAccumulator
from mlcube.ui.app import CubeApp
from mlcube.ui.overlay import CompletionSignal

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO / "models" / "cube_det_v3.mlpackage"
WINDOW = "ML-Cube"


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="camera index (camera_probe.py)")
    src.add_argument("--video", type=Path, help="recorded clip instead of the camera")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Core ML detector")
    parser.add_argument("--save", type=Path, help="write the rendered overlay to this .mp4")
    parser.add_argument("--no-window", action="store_true", help="headless (with --save)")
    parser.add_argument("--no-sound", action="store_true")
    parser.add_argument("--debug", action="store_true", help="start with the debug view on")
    parser.add_argument(
        "--auto-solve",
        type=float,
        metavar="S",
        help="enter solve mode S seconds after the scan (no SPACE needed)",
    )
    parser.add_argument("--max-frames", type=int, help="stop after this many frames")
    parser.add_argument("--turn-model", type=Path, help="turn model (.mlpackage or .pt)")
    parser.add_argument(
        "--view",
        choices=sorted(PRESETS),
        default="facing",
        help="camera placement relative to the solver (default: facing)",
    )
    parser.add_argument(
        "--track", action="store_true", help="skip the scan: track turns from the first frame"
    )
    parser.add_argument("--solves", type=Path, help="save each solve's record (JSON) here")
    args = parser.parse_args()  # fmt: skip
    if not args.model.exists():
        raise SystemExit(f"No detector at {args.model}: pass --model (export_coreml.py makes one)")
    turn_model = None
    if args.turn_model:
        from mlcube.moves.turn_model import TurnModel

        turn_model = TurnModel(args.turn_model)

    app = CubeApp(
        LearnedCubeDetector(args.model),
        ScanAccumulator(),
        signal=CompletionSignal(sound=not args.no_sound),
        auto_solve=args.auto_solve,
        turn_model=turn_model,
        view=SolverView(args.view),
    )
    app.debug = args.debug
    if args.track:
        app.start_solve()
    source = VideoFile(args.video) if args.video else Webcam(args.camera, args.width, args.height)
    writer = None
    frames, t0 = 0, time.perf_counter()

    with source:
        for frame in source.frames():
            display = app.process(frame.image, frame.timestamp)
            frames += 1
            if args.save:
                if writer is None:
                    fps = source.fps if isinstance(source, VideoFile) else 30.0
                    writer = ClipWriter(args.save, fps, {"source": str(args.video or args.camera)})
                writer.write(display, frame.timestamp)
            if not args.no_window:
                cv2.imshow(WINDOW, display)
                if not app.key(cv2.waitKey(1) & 0xFF):
                    break
            if args.max_frames and frames >= args.max_frames:
                break

    app.end_solve()
    if args.solves:
        args.solves.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        for i, record in enumerate(r for r in app.solves if r.moves):
            record.video = str(args.video) if args.video else None
            path = args.solves / f"solve_{stamp}_{i:02d}.json"
            record.save(path)
            print("saved", path)
    elapsed = time.perf_counter() - t0
    print(
        f"\n{frames} frames in {elapsed:.1f} s ({frames / max(elapsed, 1e-9):.1f} FPS); "
        f"mode {app.mode.value}; stage ms: {app.times.text()}"
    )
    if writer is not None:
        path = writer.close()
        print(f"saved {path}" + (f" ({writer.dropped} frames dropped)" if writer.dropped else ""))
    if not args.no_window:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
