"""Live cube app: show the cube around to the camera and watch its faces fill in.

The learned detector finds the cube, the face reader reads the face turned towards the camera,
and the scan accumulator builds the cube's legal state from those readings. When the state is
certain the app signals it (banner, green flash, sound) and prints the state and a solution;
the result stays on screen until r. SPACE then switches to turn tracking: the turn model reads
every frame, the move decoder writes the moves in notation, and the panel shows live TPS.
SPACE again ends the solve: its moves, counts and TPS are printed and saved (runs/solves),
and the moves are checked against the solved cube in the background. h shows past solves,
animated; n after a solve says the cube was not solved.

    python scripts/cube_app.py --camera "Link 2C"
    python scripts/cube_app.py --video data/raw/20261121/near_02.mp4 --save out.mp4 --no-window
    python scripts/cube_app.py --video clip.mp4 --track

--view says where the camera is relative to the solver, which decides what R, U, F are:
overhead (default: webcam tilted down at your hands, you at the top of the image), facing
(level with the cube, sees its back), behind (over the shoulder) or top_down.

Keys: r reset | d debug (junction spots, face candidates) | SPACE solve mode | h past solves |
n not solved | q quit
"""

import argparse
import time
from functools import partial
from pathlib import Path

import cv2

from mlcube.analytics.history import SolveHistory
from mlcube.capture.video import ClipWriter, VideoFile
from mlcube.capture.webcam import Webcam, camera_arg, camera_names
from mlcube.detection.learned import LearnedCubeDetector
from mlcube.moves.facing import FacingTracker
from mlcube.moves.view import PRESETS, SolverView
from mlcube.state.accumulator import ScanAccumulator
from mlcube.ui.app import CubeApp
from mlcube.ui.healer import BackgroundHealer
from mlcube.ui.live import LiveRunner
from mlcube.ui.overlay import CompletionSignal
from mlcube.ui.replay import HistoryScreen

REPO = Path(__file__).resolve().parent.parent
DEFAULT_MODEL = REPO / "models" / "cube_det_v3.mlpackage"
# Used when they exist; ``--turn-model`` alone selects the older angle reader.
DEFAULT_TURN = REPO / "models" / "turn_v6.mlpackage"
DEFAULT_SEQUENCE = REPO / "models" / "seq_v4.pt"
DEFAULT_SOLVES = REPO / "runs" / "solves"
WINDOW = "ML-Cube"
SLOW_CAMERA = """The camera itself is slower than asked for. Usual causes: too little light
(automatic exposure lengthens each frame: fix the shutter at 1/120 s or faster), another app
using the camera, or a USB hub or cable limiting it."""


def summary(app: CubeApp, frames: int, elapsed: float, writer: ClipWriter | None) -> None:
    print(
        f"\n{frames} frames in {elapsed:.1f} s ({frames / max(elapsed, 1e-9):.1f} FPS); "
        f"mode {app.mode.value}; stage ms: {app.times.text()}"
    )
    if writer is not None:
        path = writer.close()
        print(f"saved {path}" + (f" ({writer.dropped} frames dropped)" if writer.dropped else ""))
    cv2.destroyAllWindows()


def run_clip(app: CubeApp, args) -> None:
    """Every frame of a recorded clip, analysed and shown one after the other."""
    writer, frames, t0 = None, 0, time.perf_counter()
    with VideoFile(args.video) as source:
        for frame in source.frames():
            display = app.process(frame.image, frame.timestamp)
            frames += 1
            if args.save:
                writer = writer or ClipWriter(args.save, source.fps, {"source": str(args.video)})
                writer.write(display, frame.timestamp)
            if not args.no_window:
                cv2.imshow(WINDOW, display)
                if not app.key(cv2.waitKey(1) & 0xFF):
                    break
            if args.max_frames and frames >= args.max_frames:
                break
    summary(app, frames, time.perf_counter() - t0, writer)


def run_camera(app: CubeApp, args) -> None:
    """Live: every camera frame is analysed, the window shows the newest (``LiveRunner``)."""
    writer, t0 = None, time.perf_counter()
    with Webcam(args.camera, args.width, args.height, args.fps) as cam:
        w, h = cam.actual_resolution
        name = camera_names().get(cam.camera, "")
        print(f"Camera {cam.camera} {name}: {w}x{h}, asked for {args.fps} fps")
        live = LiveRunner(app, cam, args.fps).start()
        try:
            while live.running and not (args.max_frames and live.analysed >= args.max_frames):
                display = live.view()
                if display is not None:
                    if args.save:
                        writer = writer or ClipWriter(args.save, 30.0, {"source": name})
                        writer.write(display, time.monotonic())
                    if not args.no_window:
                        cv2.imshow(WINDOW, display)
                if args.no_window:
                    time.sleep(0.005)
                elif not live.key(cv2.waitKey(1) & 0xFF):
                    break
            if live.error:
                raise live.error
        finally:
            live.stop()
        fps = live.camera_fps
        print(f"\nCamera delivered {fps:.1f} fps; {live.dropped} frames dropped by the app")
        if fps < 0.95 * args.fps:
            print(SLOW_CAMERA)
    summary(app, live.analysed, time.perf_counter() - t0, writer)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--camera", type=camera_arg, default=0, help="camera index, or part of its name"
    )
    src.add_argument("--video", type=Path, help="recorded clip instead of the camera")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60, help="camera frame rate to ask for")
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
    parser.add_argument("--turn-model", type=Path, help="turn model (default: the newest)")
    parser.add_argument(
        "--sequence-model",
        type=Path,
        help="reads all moves from the turn model's features, wide moves and rotations included",
    )
    parser.add_argument(
        "--view",
        choices=sorted(PRESETS),
        default="overhead",
        help="camera placement relative to the solver (default: overhead)",
    )
    parser.add_argument(
        "--track", action="store_true", help="skip the scan: track turns from the first frame"
    )
    parser.add_argument(
        "--solves",
        type=Path,
        help=f"folder of past solves (default {DEFAULT_SOLVES.relative_to(REPO)}); live solves "
        "are saved there, solves of a --video only when this is given",
    )
    args = parser.parse_args()  # fmt: skip
    if not args.model.exists():
        raise SystemExit(f"No detector at {args.model}: pass --model (export_coreml.py makes one)")
    if args.turn_model is None and DEFAULT_TURN.exists() and DEFAULT_SEQUENCE.exists():
        args.turn_model, args.sequence_model = DEFAULT_TURN, DEFAULT_SEQUENCE
    make_reader, reread = None, None
    if args.turn_model:
        from mlcube.moves.reader import AngleReader, SequenceReader
        from mlcube.moves.turn_model import TurnModel

        turn_model = TurnModel(args.turn_model)
        if args.sequence_model:
            from mlcube.moves.sequence import SequenceModel

            sequence = SequenceModel(args.sequence_model)
            make_reader = partial(SequenceReader, turn_model, sequence)
            from mlcube.moves.reader import read_trace as reread
        else:
            make_reader = partial(AngleReader, turn_model)

    history = SolveHistory(args.solves or DEFAULT_SOLVES)
    healer = BackgroundHealer()
    app = CubeApp(
        LearnedCubeDetector(args.model),
        ScanAccumulator(),
        signal=CompletionSignal(sound=not args.no_sound),
        auto_solve=args.auto_solve,
        make_reader=make_reader,
        view=SolverView(args.view),
        make_facing=FacingTracker,
        reread=reread,
        history=history,
        screen=HistoryScreen(history),
        healer=healer,
        save=args.solves is not None or args.video is None,
        video=str(args.video) if args.video else None,
    )
    app.debug = args.debug
    if args.track:
        app.start_solve()
    if args.video:
        run_clip(app, args)
    else:
        run_camera(app, args)

    app.end_solve()
    if healer.busy:
        print("Waiting for healing to finish ...")
    for path, record in healer.finish():
        history.update(path, record)
        print(f"Healing  : {(record.healing or {}).get('note', 'nothing to heal')}")


if __name__ == "__main__":
    main()
