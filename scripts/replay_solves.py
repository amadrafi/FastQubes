"""Watch past solves again: the list, the cube turning as it was turned, the moves and timing.

    python scripts/replay_solves.py                        # runs/solves, in a window
    python scripts/replay_solves.py runs/solves --image out.png --at 5.2
    python scripts/replay_solves.py --solve solve_20261217_131755_03.json --save out.mp4

--image and --save render without a window: --image one frame (--at seconds after the first
move; default: the end), --save the whole solve played at --speed. --read shows the moves as
read where there are healed ones.

Keys: SPACE play/pause | left/right or , . one move | [ ] one second | 1-4 speed 0.25x-2x |
0 start | up/down or k j another solve | h as read/healed | q or b quit
"""

import argparse
import time
from pathlib import Path

import cv2

from mlcube.analytics.history import SolveHistory
from mlcube.ui.replay import HistoryScreen

REPO = Path(__file__).resolve().parent.parent
WINDOW = "ML-Cube solves"


def size_arg(text: str) -> tuple[int, int]:
    w, h = text.lower().split("x")
    return int(w), int(h)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("folder", type=Path, nargs="?", default=REPO / "runs" / "solves")
    parser.add_argument("--solve", help="file name of the solve to open (default: the newest)")
    parser.add_argument("--size", type=size_arg, default=(1920, 1080), help="WxH")
    parser.add_argument("--image", type=Path, help="write one frame to this PNG, no window")
    parser.add_argument("--at", type=float, help="with --image: seconds after the first move")
    parser.add_argument("--save", type=Path, help="write the solve played through to this .mp4")
    parser.add_argument("--fps", type=float, default=30.0)
    parser.add_argument("--speed", type=float, default=1.0, help="with --save")
    parser.add_argument("--read", action="store_true", help="moves as read, not healed")
    args = parser.parse_args()

    screen = HistoryScreen(SolveHistory(args.folder))
    screen.open(args.folder / args.solve if args.solve else None)
    for note in screen.history.notes:
        print("skipped", note)
    if args.read and screen.solve is not None and screen.solve.healed is not None:
        screen.key(ord("h"))
    w, h = args.size
    player = screen.player

    if args.image:
        if player is not None:
            player.pause()
            player.seek(player.finish if args.at is None else args.at)
        cv2.imwrite(str(args.image), screen.render(w, h, 0.0))
        print("saved", args.image)
        return
    if args.save:
        writer = cv2.VideoWriter(str(args.save), cv2.VideoWriter_fourcc(*"mp4v"), args.fps, (w, h))
        frames, spent = 0, 0.0
        if player is not None:
            player.speed = args.speed
            player.seek(player.begin)
            player.play()
        now = 0.0
        while True:
            t0 = time.perf_counter()
            img = screen.render(w, h, now)
            spent += time.perf_counter() - t0
            writer.write(img)
            frames += 1
            now += 1 / args.fps
            if player is None or not player.playing:
                break
        writer.release()
        print(f"saved {args.save}: {frames} frames, {1000 * spent / frames:.1f} ms each to draw")
        return

    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(WINDOW, w, h)
    while True:
        cv2.imshow(WINDOW, screen.render(w, h, time.monotonic()))
        if not screen.key(cv2.waitKey(15) & 0xFF):
            break
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
