"""Cube timer in the browser: scrambles, inspection, sessions; the camera tracks every solve.

Python runs the camera, the models, the timer's rules, saving and healing, and serves the page at
http://127.0.0.1:8765/ (opened in the default browser). Contract: docs/design/timer-app.md.

    fastqubes                                       # installed with Homebrew: opens the Mac app,
                                                    # which runs this inside it (--app)
    python scripts/cube_timer.py --camera "Link 2C"  # from a checkout
    python scripts/cube_timer.py --video data/raw/20261216/drill_oll_h_00.mp4 --no-browser \\
        --solves /tmp/solves          # a clip, looping in real time, instead of the camera

The camera, where it stands and how many videos are kept are settings of the page; --camera and
--view set them for this run only. Without a camera the page says why and it is tried again.

Solves go to --solves (default runs/solves in a checkout, else ~/Library/Application
Support/FastQubes/solves): solve_<stamp>.json (record), .npz (what the
models saw), .mp4 (the attempt's video, 1080p H.264), .video.npz (read again from the video),
with sessions.json, settings.json and queue.json (solves waiting to be healed).

The 8 and 12 s inspection alerts are clips made once with the best voice installed on the Mac
(``mlcube.web.voice``, cached in ~/Library/Caches/mlcube/voice); --voice names another, such as
"Voice 4". Where they cannot be made the page speaks with the browser's own voice.

A solve is healed when its page's Heal (or Retry, or Heal again) is pressed: it joins the healing
queue (``ui.healer.HealQueue``), one solve at a time in a process of its own, stopped while an
attempt is under way and ended when the solve is deleted or its healing stopped: read again from
its video, healed, verified / unsure / failed. Without --sequence-model the app reads with the
newest sequence model ``scripts/self_train.py`` approved (``healer.approved_sequence``), looked
for every minute: a new one is used from the next solve on, and solves healed with the old one
offer Heal again. Ctrl+C stops; a healing stage under way gets up to 30 s, the rest waits in the
queue for the next start.
"""

import argparse
import errno
import logging
import os
import platform
import signal
import statistics
import sys
import threading
import time
import webbrowser
from pathlib import Path

from mlcube.analytics.transfer import import_solves, too_many_videos
from mlcube.capture.webcam import CameraSwitch, camera_arg
from mlcube.detection.face_reader import FaceReader
from mlcube.detection.learned import LearnedCubeDetector
from mlcube.moves.facing import FacingTracker
from mlcube.moves.reader import read_trace
from mlcube.moves.view import PRESETS, SolverView
from mlcube.state.accumulator import ScanAccumulator
from mlcube.ui.healer import HealQueue, Models, approved_sequence
from mlcube.ui.live import LiveRunner
from mlcube.web.clip import LoopedClip
from mlcube.web.controller import TimerApp
from mlcube.web.paths import CHECKOUT, MODELS, SOLVES, WEB
from mlcube.web.recorder import Recorder
from mlcube.web.server import TimerServer
from mlcube.web.settings import SettingsStore
from mlcube.web.voice import Voice

DEFAULT_MODEL = MODELS / "cube_det_v3.mlpackage"
DEFAULT_TURN = MODELS / "turn_v6.mlpackage"
VIDEO_GB = 5  # of videos a newly installed app keeps; a checkout keeps all (they train models)
MACOS = 15  # the oldest that OpenCV's build runs on


class Readers:
    """The turn and sequence models the app reads with. Without a fixed sequence model it is
    the newest approved one (``healer.approved_sequence``): ``models``, asked every minute by the
    healing queue (not on the analysis thread), loads a new one, ``make_reader`` uses it."""

    def __init__(self, turn: Path, sequence: Path | None):
        from mlcube.moves.turn_model import TurnModel

        self.turn_path, self.fixed = turn, sequence
        self.turn = TurnModel(turn)
        self.sequence, self.sequence_path = None, None
        self.models()

    def models(self) -> Models:
        from mlcube.moves.sequence import SequenceModel

        path = self.fixed or approved_sequence(MODELS)
        if path is not None and path != self.sequence_path:
            self.sequence, self.sequence_path = SequenceModel(path), path
            print(f"Reading moves with {self.turn_path.stem} + {path.stem}")
        return Models.of(self.turn_path, self.sequence_path)

    def make_reader(self, view):
        from mlcube.moves.reader import SequenceReader

        return SequenceReader(self.turn, self.sequence, view)


def models(args) -> Readers | None:
    """The move readers, or None without a turn and a sequence model."""
    turn = args.turn_model or (DEFAULT_TURN if DEFAULT_TURN.exists() else None)
    sequence = args.sequence_model or approved_sequence(MODELS)
    if turn is None or sequence is None:
        print("No turn and sequence model: moves are not read (--turn-model, --sequence-model).")
        return None
    return Readers(turn, args.sequence_model)


def report(app: TimerApp, live: LiveRunner, elapsed: float) -> None:
    print(f"\n{live.analysed} frames analysed in {elapsed:.0f} s, camera {live.camera_fps:.1f} "
          f"fps, {live.dropped} frames dropped")  # fmt: skip
    rows = list(app.frame_ms)
    # Frames missing before each analysed one (dropped, or lost on the way), by its group.
    gaps = zip(rows, rows[1:], strict=False)
    missing = [0] + [max(round((b[4] - a[4]) * app.fps) - 1, 0) for a, b in gaps]
    groups = {"all frames": [True] * len(rows)}
    for kind in ("wait", "scan", "solve"):
        groups[kind] = [r[1] == kind for r in rows]
    groups["recording"] = [r[2] for r in rows]
    groups["healing"] = [r[3] for r in rows]
    groups["wait, healing"] = [r[1] == "wait" and r[3] for r in rows]
    groups["wait, not"] = [r[1] == "wait" and not r[3] for r in rows]
    for name, keep in groups.items():
        ms = [r[0] for r, k in zip(rows, keep, strict=True) if k]
        if len(ms) > 1:
            q = statistics.quantiles(ms, n=100)
            lost = sum(m for m, k in zip(missing, keep, strict=True) if k)
            print(f"  {name:13s} {len(ms):6d} frames: mean {statistics.fmean(ms):5.1f} ms, "
                  f"p95 {q[94]:5.1f}, p99 {q[98]:5.1f}, max {max(ms):5.1f}; "
                  f"{lost} missing before them")  # fmt: skip
    print(f"  stages (smoothed ms): {app.times.text().split('ms:')[-1].strip()}")
    if app.queue is not None:
        for line in app.queue.log:
            print(f"  healing: {line}")
        print(f"  healing queue: {len(app.queue)} waiting")


def _interrupt(*_) -> None:
    raise KeyboardInterrupt


def _end_with_app() -> None:
    """Ends the timer as Ctrl+C does when the app is gone, however it went: its end of our input
    is closed then."""
    while sys.stdin.buffer.read(4096):
        pass
    os.kill(os.getpid(), signal.SIGTERM)


def _import(source: Path, target: Path) -> None:
    try:
        got = import_solves(source, target)
    except ValueError as err:
        raise SystemExit(str(err)) from err
    print(f"{got['added']} solves copied ({got['videos']} with a video), {got['already']} were "
          f"there already, {got['unreadable']} could not be read; in {target}")  # fmt: skip
    settings = SettingsStore(target / "settings.json")
    if too_many_videos(got, target, settings.values["video_gb"]):
        settings.update({"video_gb": 0})
        print("All solve videos are kept from now on (Settings, Solve videos to keep).")


def _check_mac() -> None:
    """The models need Core ML on Apple silicon: say so instead of failing somewhere later."""
    release = platform.mac_ver()[0]
    if sys.platform != "darwin" or platform.machine() != "arm64":
        raise SystemExit("FastQubes needs a Mac with Apple silicon (M1 or newer).")
    if release and int(release.split(".")[0]) < MACOS:
        raise SystemExit(f"FastQubes needs macOS {MACOS} or newer; this is {release}.")


def main() -> None:
    parser = argparse.ArgumentParser(
        None if CHECKOUT else "fastqubes",
        description=__doc__,
        formatter_class=argparse.RawTextHelpFormatter,
    )
    src = parser.add_mutually_exclusive_group()
    src.add_argument(
        "--camera", type=camera_arg, help="camera index or part of its name (default: Settings)"
    )
    src.add_argument("--video", type=Path, help="play a recorded clip (looping) instead")
    parser.add_argument("--width", type=int, default=1920)
    parser.add_argument("--height", type=int, default=1080)
    parser.add_argument("--fps", type=int, default=60, help="camera frame rate to ask for")
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL, help="Core ML detector")
    parser.add_argument("--turn-model", type=Path, help="turn model (default: the newest)")
    parser.add_argument("--sequence-model", type=Path, help="sequence model (default: the newest)")
    parser.add_argument(
        "--view", choices=sorted(PRESETS), help="where the camera is (default: Settings)"
    )
    parser.add_argument("--solves", type=Path, default=SOLVES, help="folder of solves")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true", help="do not open the page")
    parser.add_argument("--no-record", action="store_true", help="no videos of the solves")
    parser.add_argument("--voice", help="voice for the 8 and 12 s alerts (default: best installed)")
    parser.add_argument("--seconds", type=float, help="stop after this long (tests)")
    parser.add_argument("--import-solves", type=Path, metavar="FOLDER",
                        help="copy the solves of a folder into --solves, then end")  # fmt: skip
    parser.add_argument("--app", action="store_true",
                        help="run by the Mac app (native/app): any free port, told on a line "
                        "'page <address>'; ends when its input is closed")  # fmt: skip
    args = parser.parse_args()
    if args.import_solves:
        return _import(args.import_solves, args.solves)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    logging.getLogger("coremltools").setLevel(logging.ERROR)  # "torch ... has not been tested"
    _check_mac()
    first = "" if CHECKOUT or (args.solves / "settings.json").exists() else " (30 s the first time)"
    print(f"Starting the cube timer{first} ...", flush=True)
    if not args.model.exists():
        raise SystemExit(f"No detector at {args.model}: pass --model")
    signal.signal(signal.SIGTERM, _interrupt)

    settings = SettingsStore(args.solves / "settings.json")
    if not CHECKOUT and not settings.path.exists():
        settings.update({"video_gb": VIDEO_GB})
    readers, camera = models(args), None
    if args.video:
        source = LoopedClip(args.video)
        fps, name = source.fps, args.video.name
    else:
        want = args.camera if args.camera is not None else settings.values["camera"] or 0
        source = camera = CameraSwitch(want, args.width, args.height, args.fps)
        name = source.name if source.open() else "no camera"
        fps = float(args.fps)
        if source.error:
            print(source.error)
    app = TimerApp(
        args.solves,
        LearnedCubeDetector(args.model),
        make_reader=readers.make_reader if readers else None,
        reread=read_trace if readers else None,
        make_facing=FacingTracker,
        face_reader=FaceReader(),
        make_accumulator=ScanAccumulator,
        queue=HealQueue(args.solves, readers.models if readers else Models()),
        make_recorder=None if args.no_record else Recorder,
        view=SolverView(args.view or settings.values["view"]),
        fps=fps,
    )
    live = LiveRunner(app, source, fps)
    app.source = lambda: {"dropped": live.dropped}
    app.camera = camera
    try:
        port = 0 if args.app else args.port
        server = TimerServer(app, WEB, port, voice=Voice(want=args.voice).start()).start()
    except OSError as err:
        if err.errno != errno.EADDRINUSE:
            raise
        raise SystemExit(
            f"Port {args.port} is taken: the timer may be running already "
            f"(http://127.0.0.1:{args.port}/). Stop it, or pass --port."
        ) from err
    live.start()
    print(f"Cube timer at {server.url} ({name}, {fps:.0f} fps); solves in {args.solves}")
    if args.app:
        print(f"page {server.url}", flush=True)
        threading.Thread(target=_end_with_app, daemon=True, name="app").start()
    elif not args.no_browser:
        threading.Timer(0.5, webbrowser.open, (server.url,)).start()
    t0 = time.monotonic()
    try:
        while live.running and not (args.seconds and time.monotonic() - t0 > args.seconds):
            time.sleep(0.2)
        if live.error:
            raise live.error
    except KeyboardInterrupt:
        pass
    finally:
        if camera is not None:
            camera.stop()
        live.stop()
        report(app, live, time.monotonic() - t0)
        patience = 2.0 if args.app else 30.0  # quitting an app takes no half minute
        if app.queue is not None and app.queue.snapshot()["current"]:
            print(f"Waiting for the healing stage under way (up to {patience:.0f} s) ...")
        app.close(patience)
        server.stop()


if __name__ == "__main__":
    main()
