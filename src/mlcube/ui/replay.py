"""Past solves, replayed: the list, the cube turning as it was turned, the moves and their timing.

``Player`` gives the cube at any moment of a solve, with the recorded timing. ``HistoryScreen`` is
the whole screen the app shows on h: solves on the left, the cube in the middle, the moves, their
timeline and the solve's numbers. It says plainly whether the moves solve the scanned cube, and
with healed moves (``SolveRecord.healed``) h switches between them and the moves as read, with
every changed, added and removed move marked.

Drawing is numpy and cv2. Text uses Pillow with the system's SF fonts when they are there, cv2's
own font otherwise.
"""

from __future__ import annotations

import bisect
import math
from dataclasses import dataclass, replace
from functools import cache
from pathlib import Path

import cv2
import numpy as np

from mlcube.analytics.history import Entry, SolveHistory
from mlcube.analytics.solve import PAUSE, SolveRecord, SolveStats, pauses
from mlcube.moves.hold import HOLDS, Hold
from mlcube.moves.metrics import align
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import SOLVED, apply_move, apply_sequence
from mlcube.ui.cube3d import BEHIND, SOLVER, Camera, draw_cube3d

# ---------- look ----------
BG = (25, 24, 23)
PANEL = (31, 30, 29)
ROW = (44, 42, 40)  # the selected solve
LINE = (52, 50, 48)
TEXT = (232, 231, 229)
DIM = (150, 148, 146)
FAINT = (96, 94, 92)
ACCENT = (230, 200, 40)  # the current move, the playhead (the live overlay's cyan)
GOOD = (120, 200, 110)
BAD = (112, 112, 226)
COLOUR_NAME = {"U": "white", "R": "red", "F": "green", "D": "yellow", "L": "orange", "B": "blue"}

SPEEDS = (0.25, 0.5, 1.0, 2.0)
LEAD, TAIL = 0.6, 1.2  # seconds shown before the first move and after the last
MIN_TURN = 0.15  # a turn is shown for at least this long where the time around it allows

# Keys as ``cv2.waitKey(...) & 0xFF`` gives them; macOS sends the arrows as 0 to 3.
UP, DOWN, LEFT, RIGHT, NONE, ESC, ENTER = 0, 1, 2, 3, 255, 27, 13


# ---------- text ----------
_FONT_DIR = Path("/System/Library/Fonts")
_FONTS = {  # kind -> files to try, weight
    "sans": (("SFNS.ttf", "HelveticaNeue.ttc"), 400),
    "bold": (("SFNS.ttf", "HelveticaNeue.ttc"), 600),
    "mono": (("SFNSMono.ttf", "Menlo.ttc"), 400),
    "monobold": (("SFNSMono.ttf", "Menlo.ttc"), 600),
}


_ASCII = str.maketrans({"←": "<", "→": ">", "↑": "^", "↓": "v", "·": "-"})


class Typesetter:
    """Text by pixel size, anchored at the left end of its baseline. Each string is rendered
    once and kept as an alpha mask."""

    def __init__(self, pillow: bool = True):
        self._fonts: dict = {}
        self._masks: dict = {}
        self._pil = None
        if pillow:
            try:
                from PIL import Image, ImageDraw, ImageFont

                self._pil = (Image, ImageDraw, ImageFont)
            except ImportError:
                pass

    def _font(self, size: int, kind: str):
        key = (size, kind)
        if key not in self._fonts:
            font = None
            if self._pil is not None:
                files, weight = _FONTS[kind]
                for name in files:
                    try:
                        font = self._pil[2].truetype(str(_FONT_DIR / name), size)
                    except OSError:
                        continue
                    try:  # variable fonts: weight, and the optical size made for this size
                        values = []
                        for axis in font.get_variation_axes():
                            name = axis["name"]
                            name = name.decode() if isinstance(name, bytes) else name
                            v = {"Weight": weight, "Optical Size": size}.get(name, axis["default"])
                            values.append(max(axis["minimum"], min(axis["maximum"], v)))
                        font.set_variation_by_axes(values)
                    except (OSError, AttributeError):
                        pass
                    break
            self._fonts[key] = font
        return self._fonts[key]

    def _mask(self, text: str, size: int, kind: str):
        key = (text, size, kind)
        hit = self._masks.get(key)
        if hit is not None:
            return hit
        font = self._font(size, kind)
        if font is None:
            return None
        x0, y0, x1, y1 = font.getbbox(text, anchor="ls")
        image = self._pil[0].new("L", (max(1, x1 - x0), max(1, y1 - y0)), 0)
        self._pil[1].Draw(image).text((-x0, -y0), text, font=font, fill=255, anchor="ls")
        alpha = np.asarray(image, np.float32)[..., None] / 255.0
        if len(self._masks) > 5000:
            self._masks.clear()
        self._masks[key] = hit = (alpha, x0, y0, int(round(font.getlength(text))))
        return hit

    @staticmethod
    def _cv_scale(size: int, kind: str) -> tuple[float, int]:
        return size / 30, 2 if kind in ("bold", "monobold") else 1

    def width(self, text: str, size: float, kind: str = "sans") -> int:
        size = max(8, int(round(size)))
        mask = self._mask(text, size, kind) if text else None
        if mask is not None:
            return mask[3]
        scale, thick = self._cv_scale(size, kind)
        text = text.translate(_ASCII)
        return cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, thick)[0][0] if text else 0

    def draw(
        self,
        img: np.ndarray,
        text: str,
        x: float,
        y: float,
        size: float,
        colour=TEXT,
        kind: str = "sans",
        align: str = "left",
    ) -> int:
        """Draw ``text`` with its baseline at ``y``; ``align`` left, right or centre about
        ``x``. Returns the x where the text ends."""
        if not text:
            return int(x)
        size = max(8, int(round(size)))
        w = self.width(text, size, kind)
        x = int(round(x - (w if align == "right" else w / 2 if align == "centre" else 0)))
        y = int(round(y))
        mask = self._mask(text, size, kind)
        if mask is None:  # cv2's font: ASCII only
            text = text.translate(_ASCII)
            scale, thick = self._cv_scale(size, kind)
            font = cv2.FONT_HERSHEY_SIMPLEX
            cv2.putText(img, text, (x, y), font, scale, colour, thick, cv2.LINE_AA)
            return x + w
        alpha, x0, y0, _ = mask
        h, wid = alpha.shape[:2]
        ax, ay = x + x0, y + y0
        cx0, cy0 = max(ax, 0), max(ay, 0)
        cx1, cy1 = min(ax + wid, img.shape[1]), min(ay + h, img.shape[0])
        if cx1 > cx0 and cy1 > cy0:
            a = alpha[cy0 - ay : cy1 - ay, cx0 - ax : cx1 - ax]
            roi = img[cy0:cy1, cx0:cx1]
            roi[:] = (roi + a * (np.array(colour, np.float32) - roi)).astype(np.uint8)
        return x + w

    def wrap(self, text: str, width: float, size: float, kind: str = "sans") -> list[str]:
        """Words in lines no wider than ``width``."""
        lines: list[str] = []
        for paragraph in text.split("\n"):
            cur = ""
            for word in paragraph.split():
                trial = f"{cur} {word}" if cur else word
                if cur and self.width(trial, size, kind) > width:
                    lines.append(cur)
                    cur = word
                else:
                    cur = trial
            lines.append(cur)
        return lines


# ---------- whether the moves solve the cube ----------
_IDS = "".join(chr(0x100 + i) for i in range(54))  # 54 different letters follow the stickers


def _permutation(moves: list[TimedMove] | list[Move]) -> np.ndarray:
    """``end = start[perm]`` for the whole sequence: one pass, then any start state is cheap."""
    seq = [m.move if isinstance(m, TimedMove) else m for m in moves]
    return np.array([ord(c) - 0x100 for c in apply_sequence(_IDS, seq)])


@cache
def _solved_looks() -> np.ndarray:
    """(24, 54) a solved cube held each of the 24 ways."""
    return np.array([list(apply_sequence(SOLVED, h.rotations).encode()) for h in HOLDS], np.uint8)


def out_of_place(state: str) -> int:
    """Stickers that differ from the nearest solved cube, however it is held: 0 when solved."""
    codes = np.frombuffer(state.encode(), np.uint8)
    return int((_solved_looks() != codes).sum(1).min())


@dataclass(frozen=True)
class Outcome:
    """What a list of moves does to the scanned cube."""

    solved: bool | None  # None: the start was not scanned
    misplaced: int | None  # stickers out of place after the moves
    start: str | None  # facelets before the first move, as held
    hold: Hold | None  # recorded, or found (``found``); None without a start
    found: bool = False  # the hold was not recorded: it is the one under which the moves solve


def outcome(record: SolveRecord, moves: list[TimedMove]) -> Outcome:
    """Whether ``moves`` solve ``record``'s cube, held as ``record.hold_for`` says. Without a
    known hold every one of the 24 is tried: moves that solve the cube from none of them are
    wrong whatever the hold was."""
    state = record.start_state
    if not state or len(state) != 54:
        return Outcome(None, None, None, None)
    perm = _permutation(moves)
    chars = np.array(list(state))
    plain = "".join(state[9 * i + 4] for i in range(6)) == "URFDLB"
    held, known = None, record.hold_for(moves)
    for hold in [known] if known else [Hold(), *(h for h in HOLDS if h != Hold())]:
        # as held; a state whose centres are already turned is taken as held
        start = chars[_hold_permutation(hold)] if plain else chars
        n = out_of_place("".join(start[perm]))
        if held is None:
            held = (n, start, hold)  # the recorded hold, or the scan's own if none solves
        if n == 0:
            held = (n, start, hold)
            break
    n, start, hold = held
    return Outcome(n == 0, n, "".join(start), hold, found=known is None and n == 0)


@cache
def _hold_permutation(hold: Hold) -> np.ndarray:
    return _permutation(parse_sequence(hold.rotations))


# ---------- playback ----------
def _ease(p: float) -> float:
    return p * p * (3 - 2 * p)


def display_spans(moves: list[TimedMove], t0: float) -> tuple[np.ndarray, np.ndarray]:
    """When each move is shown turning, seconds after ``t0``: as recorded, but one after the
    other (a move that overlaps the next hands over halfway through the overlap, so the cube
    always ends in the right state) and at least ``MIN_TURN`` long where the gaps allow."""
    n = len(moves)
    s = np.array([m.start - t0 for m in moves], float)
    e = np.maximum(np.array([m.end - t0 for m in moves], float), s)
    for i in range(n):
        need = MIN_TURN - (e[i] - s[i])
        if need <= 0:
            continue
        before = s[i] - e[i - 1] if i else need
        after = s[i + 1] - e[i] if i + 1 < n else need
        s[i] -= min(need / 2, max(0.0, before) / 2)
        e[i] += min(need / 2, max(0.0, after) / 2)
    for i in range(1, n):
        if s[i] < e[i - 1]:
            b = max(s[i - 1], (s[i] + e[i - 1]) / 2)
            e[i - 1], s[i] = b, b
            e[i] = max(e[i], b)
    return s, e


@dataclass(frozen=True)
class Frame:
    """The cube at one moment of a replay."""

    t: float  # seconds after the first move started
    done: int  # moves finished
    state: str  # after those
    move: Move | None  # turning now
    progress: float  # how far through it, eased, 0 to 1
    current: int | None  # the move to mark: the one turning, else the last finished


class Player:
    """A solve's moves from ``state``, with their recorded timing and a transport.

    Times are seconds after ``t0`` (default: the first move's start), so read and healed moves
    of one solve share a clock when given the same ``t0``. Call ``tick(now)`` with a monotonic
    clock once per drawn frame.
    """

    def __init__(
        self,
        moves: list[TimedMove],
        state: str,
        t0: float | None = None,
        end: float | None = None,
    ):
        self.moves = list(moves)
        self.t0 = t0 if t0 is not None else (self.moves[0].start if self.moves else 0.0)
        self.starts, self.ends = display_spans(self.moves, self.t0)
        last = max((m.end for m in self.moves), default=self.t0) if end is None else end
        self.duration = last - self.t0  # first move's start to last move's end, as recorded
        self.begin = -LEAD
        self.finish = max(last - self.t0, self.ends[-1] if self.moves else 0.0) + TAIL
        self.t, self.playing, self.speed = self.begin, False, 1.0
        self._now: float | None = None
        self._states = [state]

    def state_after(self, k: int) -> str:
        """The cube after the first ``k`` moves."""
        while len(self._states) <= k:
            m = self.moves[len(self._states) - 1].move
            self._states.append(apply_move(self._states[-1], m))
        return self._states[k]

    @property
    def end_state(self) -> str:
        return self.state_after(len(self.moves))

    @property
    def last_end(self) -> float:
        """When the last move has finished turning (0 without moves)."""
        return float(self.ends[-1]) if self.moves else 0.0

    # ---- transport ----
    def tick(self, now: float) -> None:
        if self.playing and self._now is not None:
            self.t = min(self.finish, self.t + (now - self._now) * self.speed)
            if self.t >= self.finish:
                self.playing = False
        self._now = now

    def play(self) -> None:
        if self.t >= self.finish:
            self.t = self.begin
        self.playing = True

    def pause(self) -> None:
        self.playing = False

    def toggle(self) -> None:
        self.pause() if self.playing else self.play()

    def seek(self, t: float) -> None:
        self.t = min(self.finish, max(self.begin, t))

    def scrub(self, seconds: float) -> None:
        self.seek(self.t + seconds)

    def step(self, k: int) -> None:
        """Pause and go ``k`` moves on (back if negative), to where that move has finished."""
        self.playing = False
        f = self.frame()
        target = f.done + k + (1 if f.move is not None and k < 0 else 0)
        target = min(len(self.moves), max(0, target))
        self.t = self.begin if target == 0 else float(self.ends[target - 1])

    def follow(self, other: Player) -> None:
        """Take over another player's time, speed and play state (switching read/healed)."""
        self.seek(other.t)
        self.playing, self.speed, self._now = other.playing, other.speed, other._now

    def frame(self, t: float | None = None) -> Frame:
        t = self.t if t is None else t
        done = bisect.bisect_right(self.ends, t)
        move, progress = None, 0.0
        if done < len(self.moves) and self.starts[done] <= t:
            span = self.ends[done] - self.starts[done]
            move, progress = self.moves[done].move, _ease((t - self.starts[done]) / span)
        current = done if move is not None else (done - 1 if done else None)
        return Frame(t, done, self.state_after(done), move, progress, current)


# ---------- one solve, ready to show ----------
@dataclass
class _Version:
    """The moves as read, or healed, with what goes with them."""

    name: str
    moves: list[TimedMove]
    outcome: Outcome
    stats: SolveStats
    player: Player
    marks: list[str]  # per move: "", "changed", "removed" or "added" against the other version


@dataclass
class _Solve:
    entry: Entry
    read: _Version
    healed: _Version | None
    columns: list[tuple[int | None, int | None]]  # aligned (read, healed) indices, with healed


def _prepare(entry: Entry) -> _Solve:
    record = entry.record
    lists = [record.moves] + ([record.healed] if record.healed is not None else [])
    every = [m for moves in lists for m in moves]
    t0 = min((m.start for m in every), default=record.start or 0.0)
    end = max((m.end for m in every), default=t0)

    def version(name: str, moves: list[TimedMove]) -> _Version:
        out = outcome(record, moves)
        state = out.start or SOLVED  # not scanned: shown from a solved cube
        stats = replace(record, moves=moves).stats()
        return _Version(name, moves, out, stats, Player(moves, state, t0, end), [""] * len(moves))

    read = version("as read", record.moves)
    if record.healed is None:
        return _Solve(entry, read, None, [])
    healed = version("healed", record.healed)
    columns = align(record.moves, record.healed).ops
    for i, j in columns:
        if i is not None and j is not None:
            if str(record.moves[i].move) != str(record.healed[j].move):
                read.marks[i] = healed.marks[j] = "changed"
        elif i is not None:
            read.marks[i] = "removed"
        else:
            healed.marks[j] = "added"
    return _Solve(entry, read, healed, columns)


@dataclass(frozen=True)
class _Row:
    """One line of the solve list: a day's heading or a solve."""

    y: int
    h: int
    day: str | None = None
    index: int | None = None


@dataclass(frozen=True)
class Layout:
    """Where everything goes at one window size. ``s`` scales the 1920x1080 design."""

    w: int
    h: int
    s: float
    list_w: int
    main: tuple[int, int]  # x range of everything right of the list
    header_y: int
    body: tuple[int, int]  # y range of cube and right column
    cube: tuple[int, int]  # x range of the cube column
    right: tuple[int, int]  # x range of the right column
    timeline: tuple[int, int]  # y range
    keys_y: int

    def px(self, v: float) -> int:
        return max(1, int(round(v * self.s)))


def layout(w: int, h: int) -> Layout:
    s = min(w / 1920, h / 1080)
    p = lambda v: int(round(v * s))  # noqa: E731
    list_w = max(p(430), min(p(470), w // 4))
    x0, x1 = list_w + p(44), w - p(40)
    keys_y = h - p(22)
    t1 = keys_y - p(34)
    t0 = t1 - p(150)
    body = (p(132), t0 - p(26))
    cube_w = int((x1 - x0) * 0.5)
    return Layout(
        w, h, s, list_w, (x0, x1), p(62), body, (x0, x0 + cube_w), (x0 + cube_w + p(48), x1),
        (t0, t1), keys_y,
    )  # fmt: skip


def _fmt_s(seconds: float | None, digits: int = 2) -> str:
    return "--" if seconds is None else f"{seconds:.{digits}f}"


# ---------- the screen ----------
class HistoryScreen:
    """Past solves: ``open`` it, pass it keys, ``render`` it every frame.

    ``view`` is where the cube is seen from (the solver's side: U, F and R visible); ``behind``
    adds a small view from the other side so D, B and L are visible too.
    """

    KEYS = (
        ("SPACE", "play / pause"),
        ("← →  , .", "move"),
        ("[ ]", "1 s"),
        ("1-4", "speed"),
        ("0", "start"),
        ("↑ ↓  k j", "solve"),
        ("h", "as read / healed"),
        ("b", "back"),
    )

    def __init__(
        self,
        history: SolveHistory,
        view: Camera = SOLVER,
        behind: bool = True,
        text: Typesetter | None = None,
    ):
        self.history, self.view, self.behind = history, view, behind
        self.text = text or Typesetter()
        self.entries: list[Entry] = []
        self.selected = 0
        self.show_healed = True  # when a solve has healed moves
        self.speed = 1.0
        self.solve: _Solve | None = None
        self._summaries: dict = {}  # (path, mtime, size) -> list row values
        self._static: np.ndarray | None = None
        self._static_key: tuple | None = None
        self._folder_stamp: tuple | None = None
        self._checked = -math.inf

    # ---- control ----
    def open(self, path: str | Path | None = None) -> None:
        """Read the folder again and show the newest solve, or the one saved at ``path``."""
        self._reload()
        self.selected = 0
        if path is not None:
            name = Path(path).name
            self.selected = next((i for i, e in enumerate(self.entries) if e.path.name == name), 0)
        self._select(self.selected, play=True)

    def _reload(self) -> None:
        self.entries = self.history.entries()
        self._folder_stamp = self._stamp()
        self._static_key = None

    def _stamp(self) -> tuple | None:
        try:
            st = self.history.folder.stat()
            return st.st_mtime_ns, st.st_size
        except OSError:
            return None

    def _refresh(self, now: float) -> None:
        """Pick up solves saved or healed while the screen is open (checked once a second)."""
        if now - self._checked < 1.0:
            return
        self._checked = now
        if self._stamp() == self._folder_stamp:
            return
        keep = self.entries[self.selected].path if self.entries else None
        old = self.solve
        self._reload()
        names = [e.path for e in self.entries]
        self.selected = names.index(keep) if keep in names else 0
        if self.entries and (old is None or self.entries[self.selected] != old.entry):
            changed = old is not None and old.entry.path == self.entries[self.selected].path
            before = self._version() if changed else None
            self._select(self.selected, play=not changed)
            if before is not None and self._version() is not None:
                self._version().player.follow(before.player)
        elif not self.entries:
            self.solve = None

    def _select(self, index: int, play: bool = True) -> None:
        self.solve = None
        if not self.entries:
            return
        self.selected = min(len(self.entries) - 1, max(0, index))
        self.solve = _prepare(self.entries[self.selected])
        for v in (self.solve.read, self.solve.healed):
            if v is not None:
                v.player.speed = self.speed
        if play:
            self._version().player.play()

    def _version(self) -> _Version | None:
        if self.solve is None:
            return None
        if self.show_healed and self.solve.healed is not None:
            return self.solve.healed
        return self.solve.read

    @property
    def player(self) -> Player | None:
        v = self._version()
        return None if v is None else v.player

    def key(self, k: int) -> bool:
        """Handle a key code (``cv2.waitKey(...) & 0xFF``). False: leave the screen."""
        if k in (ord("q"), ord("b"), ESC):
            return False
        player = self.player
        if k in (UP, ord("k")):
            self._select(self.selected - 1)
        elif k in (DOWN, ord("j")):
            self._select(self.selected + 1)
        elif player is None:
            return True
        elif k in (ord(" "), ENTER):
            player.toggle()
        elif k in (LEFT, ord(",")):
            player.step(-1)
        elif k in (RIGHT, ord(".")):
            player.step(1)
        elif k == ord("["):
            player.scrub(-1.0)
        elif k == ord("]"):
            player.scrub(1.0)
        elif k == ord("0"):
            player.seek(player.begin)
        elif ord("1") <= k <= ord("4"):
            self.speed = SPEEDS[k - ord("1")]
            for v in (self.solve.read, self.solve.healed):
                if v is not None:
                    v.player.speed = self.speed
        elif k == ord("h") and self.solve.healed is not None:
            before = player
            self.show_healed = not self.show_healed
            self.player.follow(before)
            before.pause()
        return True

    # ---- drawing ----
    def render(self, width: int, height: int, now: float) -> np.ndarray:
        """The screen as a BGR image. ``now``: seconds on a monotonic clock."""
        self._refresh(now)
        lay = layout(width, height)
        v = self._version()
        frame = None
        if v is not None:
            v.player.tick(now)
            frame = v.player.frame()
        rows, list_top = self._list_rows(lay)
        grid = self._grid(lay, v, frame)
        key = (width, height, self.selected, self.show_healed, list_top, grid["top"])
        key += (id(self.solve),)
        if key != self._static_key or self._static is None:
            self._static = self._draw_static(lay, rows, list_top, grid, v)
            self._static_key = key
        img = self._static.copy()
        if v is not None:
            self._draw_dynamic(img, lay, v, frame, grid)
        return img

    # list
    def _list_rows(self, lay: Layout) -> tuple[list[_Row], int]:
        rows, y, day = [], 0, None
        for i, e in enumerate(self.entries):
            d = e.when.strftime("%A %-d %B %Y")
            if d != day:
                day = d
                rows.append(_Row(y, lay.px(50), day=d))
                y += lay.px(50)
            rows.append(_Row(y, lay.px(40), index=i))
            y += lay.px(40)
        view_h = lay.keys_y - lay.px(40) - self._list_y0(lay)
        top = 0
        sel = next((r for r in rows if r.index == self.selected), None)
        if sel is not None and y > view_h:
            top = int(min(max(0, sel.y + sel.h / 2 - view_h / 2), y - view_h))
        return rows, top

    def _list_y0(self, lay: Layout) -> int:
        return lay.px(132)

    def _summary(self, e: Entry) -> tuple:
        try:
            st = e.path.stat()
            key = (e.path, st.st_mtime_ns, st.st_size)
        except OSError:
            key = (e.path, None, None)
        if key not in self._summaries:
            r = e.record
            stats = r.stats()
            read = outcome(r, r.moves)
            heal = outcome(r, r.healed) if r.healed is not None else None
            if read.solved is None:
                result = ("not scanned", FAINT)
            elif read.solved:
                result = ("solved", GOOD)
            elif heal is not None and heal.solved:
                result = ("healed", GOOD)
            else:
                result = ("not solved", BAD)
            self._summaries[key] = (stats.stm, stats.tps, result)
        return self._summaries[key]

    def _columns(self, lay: Layout) -> tuple[int, int, int, int]:
        x = lay.px(36)
        right = lay.list_w - lay.px(28)
        return x, x + lay.px(182), x + lay.px(200), right  # time, moves (right), TPS, result

    def _draw_list(self, img: np.ndarray, lay: Layout, rows: list[_Row], top: int) -> None:
        t, px = self.text, lay.px
        cv2.rectangle(img, (0, 0), (lay.list_w, lay.h), PANEL, -1)
        x_time, x_moves, x_tps, x_result = self._columns(lay)
        t.draw(img, "Solves", x_time, lay.header_y, px(30), TEXT, "bold")
        if self.entries:
            count = f"{len(self.entries)}"
            t.draw(img, count, x_result, lay.header_y, px(30), FAINT, "sans", "right")
        y0 = self._list_y0(lay)
        hy = y0 - px(18)
        for label, x, side in (
            ("TIME", x_time, "left"),
            ("MOVES", x_moves, "right"),
            ("TPS", x_tps + px(56), "right"),
            ("RESULT", x_result, "right"),
        ):
            t.draw(img, label, x, hy, px(14), FAINT, "bold", side)
        cv2.line(img, (x_time, hy + px(10)), (x_result, hy + px(10)), LINE, 1)
        bottom = lay.keys_y - px(40)
        if not self.entries:
            for k, line in enumerate(
                t.wrap(
                    f"No solves saved in {self.history.folder} yet. A solve is saved here as soon "
                    "as it ends.",
                    x_result - x_time,
                    px(19),
                )
            ):
                t.draw(img, line, x_time, y0 + px(30) + k * px(28), px(19), DIM)
        clip = img[y0:bottom, :]  # rows are drawn into the visible strip only
        day = None  # the day of the first solve in view, kept at the top while it scrolls
        for r in rows:
            if r.day is not None and r.y - top <= 0:
                day = r
            y = r.y - top
            if y + r.h < 0 or y > bottom - y0:
                continue
            base = y + r.h - px(13)
            if r.day is not None:
                t.draw(clip, r.day, x_time, base, px(16), DIM, "bold")
                continue
            e = self.entries[r.index]
            if r.index == self.selected:
                cv2.rectangle(clip, (0, y), (lay.list_w, y + r.h - 1), ROW, -1)
                cv2.rectangle(clip, (0, y), (px(5), y + r.h - 1), ACCENT, -1)
            stm, tps, (result, colour) = self._summary(e)
            when = e.when.strftime("%H:%M:%S")
            colour_text = TEXT if r.index == self.selected else (205, 204, 202)
            end = t.draw(clip, when, x_time, base, px(19), colour_text, "mono")
            if e.number is not None:
                t.draw(clip, f"#{e.number + 1}", end + px(10), base, px(16), FAINT)
            t.draw(clip, str(stm), x_moves, base, px(19), colour_text, "mono", "right")
            t.draw(clip, _fmt_s(tps), x_tps + px(56), base, px(19), colour_text, "mono", "right")
            t.draw(clip, result, x_result, base, px(18), colour, "sans", "right")
        if top > 0 and day is not None and day.y - top < 0:
            cv2.rectangle(clip, (0, 0), (lay.list_w, day.h - px(6)), PANEL, -1)
            t.draw(clip, day.day, x_time, day.h - px(13) - px(6), px(16), DIM, "bold")
        if self.history.notes:  # unreadable files, by name; the reasons are in ``notes``
            names = ", ".join(n.split(":")[0] for n in self.history.notes)
            n = len(self.history.notes)
            text = f"Could not read {n} file{'s' * (n != 1)}: {names}"
            for k, line in enumerate(t.wrap(text, x_result - x_time, px(14))[:2]):
                t.draw(img, line, x_time, bottom + px(16) + k * px(19), px(14), FAINT)

    # moves grid
    def _grid(self, lay: Layout, v: _Version | None, frame: Frame | None) -> dict:
        """Cells of the moves text: one column per move, or per aligned pair with healed."""
        t, px = self.text, lay.px
        x0, x1 = lay.right
        size = px(22)
        cell = t.width("Rw2", size, "bold") + px(13)  # no move is longer
        gutter = t.width("000", px(15), "mono") + px(14)
        per_row = 10 if gutter + 10 * cell <= x1 - x0 else 5
        pair = self.solve is not None and self.solve.healed is not None
        cols = self.solve.columns if pair else [(i, None) for i in range(len(v.moves) if v else 0)]
        line_h = px(31) if pair else px(34)
        row_h = 2 * line_h + px(12) if pair else line_h
        n_rows = math.ceil(len(cols) / per_row)
        y_top = self._grid_y0(lay)
        visible = max(1, (lay.body[1] - y_top) // row_h)
        cur_col = None
        if v is not None and frame is not None and frame.current is not None:
            own = 1 if (pair and v is self.solve.healed) else 0
            cur_col = next((c for c, pr in enumerate(cols) if pr[own] == frame.current), None)
        top = 0
        if n_rows > visible and cur_col is not None:
            top = min(max(0, cur_col // per_row - visible // 2), n_rows - visible)
        return dict(
            x=x0 + gutter, y=y_top, cell=cell, per_row=per_row, cols=cols, line_h=line_h,
            row_h=row_h, top=top, visible=visible, rows=n_rows, size=size, pair=pair,
            cur=cur_col, gutter=gutter,
        )  # fmt: skip

    def _grid_y0(self, lay: Layout) -> int:
        v = self._version()
        below = self._verdict(lay, v)[1] if v is not None else lay.body[0]
        return below + lay.px(44)

    def _cell_xy(self, g: dict, c: int, line: int) -> tuple[int, int] | None:
        row, col = divmod(c, g["per_row"])
        if not g["top"] <= row < g["top"] + g["visible"]:
            return None
        y = g["y"] + (row - g["top"]) * g["row_h"] + (line + 1) * g["line_h"] - g["line_h"] // 4
        return g["x"] + col * g["cell"], y

    def _draw_token(self, img, g, c, line, text, colour, mark, current=False) -> None:
        xy = self._cell_xy(g, c, line)
        if xy is None:
            return
        x, y = xy
        size = g["size"]
        if current:
            pad = max(2, g["line_h"] // 7)
            cv2.rectangle(
                img,
                (x - pad - 3, y - g["line_h"] + 2 * pad + 2),
                (x + self.text.width(text or "·", size, "bold") + pad + 2, y + pad + 2),
                ACCENT,
                -1,
                cv2.LINE_AA,
            )
            colour = BG
        end = self.text.draw(img, text, x, y, size, colour, "bold" if current else "sans")
        if mark == "removed" and text:
            # struck through across the cell, so that a narrow letter does not become another
            mid, reach = y - int(size * 0.36), max(end, x + int(g["cell"] * 0.55))
            colour = BAD if not current else BG
            cv2.line(img, (x - 4, mid), (reach + 2, mid), colour, max(1, size // 12), cv2.LINE_AA)

    def _token_style(self, version: _Version, i: int, selected: bool) -> tuple[str, tuple, str]:
        mark = version.marks[i]
        text = str(version.moves[i].move)
        if mark == "removed" or (mark == "changed" and version.name == "as read"):
            colour = BAD
        elif mark in ("added", "changed"):
            colour = GOOD
        else:
            colour = (215, 214, 212) if selected else FAINT
        if not selected and mark:  # the other version: its changes still stand out, dimmer
            colour = tuple(int(0.75 * c + 0.25 * b) for c, b in zip(colour, BG, strict=True))
        return text, colour, mark

    def _draw_grid(self, img: np.ndarray, lay: Layout, g: dict, v: _Version) -> None:
        t, px = self.text, lay.px
        x0 = lay.right[0]
        solve = self.solve
        title = "Moves"
        t.draw(img, title, x0, g["y"] - px(18), px(15), FAINT, "bold")
        if not g["cols"]:
            t.draw(img, "No moves were read.", g["x"] - g["gutter"], g["y"] + px(30), px(19), DIM)
            return
        if g["rows"] > g["visible"]:
            first, last = g["top"] + 1, min(g["rows"], g["top"] + g["visible"])
            more = f"rows {first}-{last} of {g['rows']}"
            t.draw(img, more, lay.right[1], g["y"] - px(18), px(14), FAINT, "sans", "right")
        for row in range(g["top"], min(g["rows"], g["top"] + g["visible"])):
            first = row * g["per_row"]
            xy = self._cell_xy(g, first, 0)
            if xy is None:
                continue
            if g["pair"]:
                read_no = next(
                    (solve.columns[c][0] for c in range(first, len(g["cols"]))
                     if solve.columns[c][0] is not None), None,
                )  # fmt: skip
                label = "" if read_no is None else str(read_no + 1)
                t.draw(img, label, x0, xy[1], px(15), FAINT, "mono")
                xy2 = self._cell_xy(g, first, 1)
                heal_no = next(
                    (solve.columns[c][1] for c in range(first, len(g["cols"]))
                     if solve.columns[c][1] is not None), None,
                )  # fmt: skip
                if xy2 is not None and heal_no is not None:
                    t.draw(img, str(heal_no + 1), x0, xy2[1], px(15), FAINT, "mono")
            else:
                t.draw(img, str(first + 1), x0, xy[1], px(15), FAINT, "mono")
        for c, (i, j) in enumerate(g["cols"]):
            if g["pair"]:
                for line, (version, idx) in enumerate(((solve.read, i), (solve.healed, j))):
                    if idx is None:
                        xy = self._cell_xy(g, c, line)
                        if xy is not None:
                            t.draw(img, "·", xy[0] + px(6), xy[1], g["size"], FAINT, "mono")
                        continue
                    text, colour, mark = self._token_style(version, idx, version is v)
                    self._draw_token(img, g, c, line, text, colour, mark)
            else:
                text, colour, mark = self._token_style(v, i, True)
                self._draw_token(img, g, c, 0, text, colour, mark)

    # static parts
    def _draw_static(self, lay, rows, list_top, grid, v) -> np.ndarray:
        img = np.empty((lay.h, lay.w, 3), np.uint8)
        img[:] = BG
        self._draw_list(img, lay, rows, list_top)
        self._draw_keys(img, lay)
        if self.solve is None or v is None:
            msg = "No solves yet." if not self.entries else ""
            self.text.draw(img, msg, (lay.main[0] + lay.main[1]) / 2, lay.h / 2, lay.px(26), DIM,
                           "sans", "centre")  # fmt: skip
            return img
        self._draw_header(img, lay, v)
        self._draw_stats(img, lay, v)
        self._draw_grid(img, lay, grid, v)
        self._draw_timeline_static(img, lay, v)
        return img

    def _draw_header(self, img, lay: Layout, v: _Version) -> None:
        t, px = self.text, lay.px
        e = self.solve.entry
        x0, x1 = lay.main
        title = e.when.strftime("%A %-d %B, %H:%M:%S")
        if e.number is not None:
            title += f"  #{e.number + 1}"
        t.draw(img, title, x0, lay.header_y, px(30), TEXT, "bold")
        r = e.record
        bits = [f"{r.view} camera"]
        hold = r.hold_for(v.moves)
        if hold is not None:
            bits.append(f"held {COLOUR_NAME.get(hold.up, hold.up)} on top, "
                        f"{COLOUR_NAME.get(hold.front, hold.front)} in front")  # fmt: skip
        bits.append(e.path.name)
        t.draw(img, "   ·   ".join(bits), x0, lay.header_y + px(34), px(16), FAINT)
        # as read / healed switch
        if self.solve.healed is None:
            t.draw(img, "moves as read", x1, lay.header_y, px(18), DIM, "sans", "right")
            return
        size = px(18)
        x = x1
        for name in ("healed", "as read"):
            active = v.name == name
            w = t.width(name, size, "bold" if active else "sans")
            t.draw(img, name, x - w, lay.header_y, size, TEXT if active else FAINT,
                   "bold" if active else "sans")  # fmt: skip
            if active:
                y = lay.header_y + px(10)
                cv2.line(img, (x - w, y), (x, y), ACCENT, px(3))
            x -= w + px(26)
        t.draw(img, "h", x, lay.header_y, px(16), FAINT, "mono", "right")

    def _draw_stats(self, img, lay: Layout, v: _Version) -> None:
        t, px = self.text, lay.px
        st = v.stats
        x0, x1 = lay.right
        y = lay.body[0] + px(30)
        col = (x1 - x0) // 3
        cells = [
            ("TIME", f"{st.move_time:.2f}", "s"),
            ("MOVES", f"{st.stm}", "STM" if st.etm == st.stm else f"STM, {st.etm} ETM"),
            ("TPS", _fmt_s(st.tps), ""),
            ("WITHOUT PAUSES", _fmt_s(st.execution_tps), "TPS"),
            ("PAUSES", f"{len(st.pauses)}", f"· {st.pause_time:.1f} s"),
            ("LONGEST PAUSE", f"{st.longest_pause:.2f}", "s"),
        ]
        for k, (label, value, unit) in enumerate(cells):
            r, c = divmod(k, 3)
            x, yy = x0 + c * col, y + r * px(86)
            t.draw(img, label, x, yy, px(13), FAINT, "bold")
            end = t.draw(img, value, x, yy + px(40), px(34), TEXT, "sans")
            t.draw(img, unit, end + px(7), yy + px(40), px(16), DIM)
        for text, colour, size, kind, yy in self._verdict(lay, v)[0]:
            t.draw(img, text, x0, yy, size, colour, kind)
        rule = y + 2 * px(86) - px(16)
        cv2.line(img, (x0, rule), (x1, rule), LINE, 1)

    def _verdict(self, lay: Layout, v: _Version) -> tuple[list, int]:
        """The verdict's lines, wrapped, with their baselines; and the y below them."""
        key = (lay.w, lay.h, id(self.solve), v.name)
        if getattr(self, "_verdict_key", None) == key:
            return self._verdict_cache
        t, px = self.text, lay.px
        x0, x1 = lay.right
        y = lay.body[0] + px(30) + 2 * px(86) + px(24)
        out = []
        for text, colour, size, kind in self._verdict_lines(v):
            for line in t.wrap(text, x1 - x0, px(size), kind):
                out.append((line, colour, px(size), kind, y))
                y += int(px(size) * 1.4)
            y += px(6)
        self._verdict_key, self._verdict_cache = key, (out, y)
        return out, y

    def _verdict_lines(self, v: _Version) -> list[tuple[str, tuple, int, str]]:
        r = self.solve.entry.record
        o = v.outcome
        out: list[tuple[str, tuple, int, str]] = []
        if o.solved is None:
            out.append(("Start not scanned", DIM, 22, "bold"))
            out.append(("Whether these moves solve the cube is unknown. They are shown on a "
                        "solved cube.", DIM, 17, "sans"))  # fmt: skip
        elif o.solved:
            out.append(("Solved", GOOD, 22, "bold"))
            out.append((f"The {self._called(v)} solve the scanned cube.", DIM, 17, "sans"))
        else:
            n = o.misplaced
            out.append((f"Not solved: {n} sticker{'s' * (n != 1)} out of place", BAD, 22, "bold"))
            if r.solved:
                why = "The cube was solved at the end, so some of these moves are wrong."
                if v.name == "healed":
                    why = "The cube was solved at the end: healing did not find all the errors."
            elif r.solved is False:
                why = "The cube was not solved at the end either."
            else:
                why = "Whether the cube was solved at the end was not recorded."
            out.append((why, DIM, 17, "sans"))
        if o.solved is not None and r.hold is None:
            if o.found:
                out.append((f"The way the cube was held was not recorded: shown with "
                            f"{COLOUR_NAME.get(o.hold.up, o.hold.up)} on top and "
                            f"{COLOUR_NAME.get(o.hold.front, o.hold.front)} in front, the "
                            "only way these moves solve it.", FAINT, 16, "sans"))  # fmt: skip
            else:
                out.append(("The cube's starting orientation was not recorded, so the colours "
                            "may be turned. The moves themselves replay as read.", FAINT, 16,
                            "sans"))  # fmt: skip
        healing = r.healing or {}
        if self.solve.healed is not None:
            read, healed = self.solve.read, self.solve.healed
            changed = sum(m == "changed" for m in read.marks)
            removed = sum(m == "removed" for m in read.marks)
            added = sum(m == "added" for m in healed.marks)
            parts = [f"{n} {word}" for n, word in ((changed, "changed"), (added, "added"),
                                                    (removed, "removed")) if n]  # fmt: skip
            what = ", ".join(parts) if parts else "no move changed"
            conf = healing.get("confidence")
            sure = "" if conf is None else f", {100 * float(conf):.0f}% sure"
            out.append((f"Healing: {what}{sure}.", TEXT, 17, "bold"))
        elif healing.get("confidence") is not None:
            out.append((f"Healing confidence {100 * float(healing['confidence']):.0f}%.",
                        DIM, 17, "sans"))  # fmt: skip
        if healing.get("note"):
            out.append((str(healing["note"]), DIM, 16, "sans"))
        return out

    @staticmethod
    def _called(v: _Version) -> str:
        return "healed moves" if v.name == "healed" else "moves as read"

    def _draw_keys(self, img, lay: Layout) -> None:
        t, px = self.text, lay.px
        x, y = lay.main[0], lay.keys_y
        if self.solve is None:
            keys = (("↑ ↓  k j", "solve"), ("b", "back")) if self.entries else (("b", "back"),)
        else:
            keys = [k for k in self.KEYS if k[0] != "h" or self.solve.healed is not None]
        for key, what in keys:
            x = t.draw(img, key, x, y, px(16), TEXT, "bold") + px(8)
            x = t.draw(img, what, x, y, px(16), FAINT) + px(30)

    # timeline
    def _lanes(self, lay: Layout) -> list[tuple[str, _Version, int, int]]:
        px = lay.px
        y = lay.timeline[0] + px(52)
        solve = self.solve
        lane_h = px(26)
        if solve.healed is None:
            return [("", solve.read, y, lane_h)]
        return [("as read", solve.read, y, lane_h), ("healed", solve.healed, y + px(38), lane_h)]

    def _time_x(self, lay: Layout, player: Player) -> tuple:
        x0 = lay.main[0] + (lay.px(84) if self.solve.healed is not None else 0)
        x1 = lay.main[1]
        span = player.finish - player.begin
        return x0, x1, (x1 - x0) / max(span, 1e-6)

    def _draw_timeline_static(self, img, lay: Layout, v: _Version) -> None:
        t, px = self.text, lay.px
        player = v.player
        x0, x1, k = self._time_x(lay, player)
        lanes = self._lanes(lay)
        bottom = lanes[-1][2] + lanes[-1][3]
        tx = lambda s: int(round(x0 + (s - player.begin) * k))  # noqa: E731
        # pauses of the moves shown: a band with their length above it
        lane_top = lanes[0][2]
        for p in pauses(v.moves, PAUSE):
            a, b = tx(p.start - player.t0), tx(p.end - player.t0)
            cv2.rectangle(img, (a, lane_top - px(4)), (b, bottom + px(4)), (34, 33, 32), -1)
            label = f"{p.duration:.1f}"
            if b - a > t.width(label, px(13)) + px(4) and p.duration >= 0.5:
                t.draw(img, label, (a + b) / 2, lane_top - px(9), px(13), FAINT, "sans", "centre")
        for name, _, y, h in lanes:
            cv2.line(img, (x0, y + h // 2), (x1, y + h // 2), LINE, 1)
            if name:
                t.draw(img, name, lay.main[0], y + h - px(7), px(15), FAINT)
        # seconds
        span = player.finish - player.begin
        step = next(
            (s for s in (0.5, 1, 2, 5, 10, 15, 30, 60) if s * k >= px(70)), 120
        )  # fmt: skip
        axis_y = bottom + px(30)
        s = 0.0
        while s <= span:
            x = tx(s)
            cv2.line(img, (x, bottom + px(8)), (x, bottom + px(14)), FAINT, 1)
            t.draw(img, f"{s:g} s" if s == 0 else f"{s:g}", x, axis_y, px(13), FAINT, "sans",
                   "centre")  # fmt: skip
            s += step
        if not v.moves:
            t.draw(img, "no moves", (x0 + x1) / 2, lanes[0][2] - px(8), px(15), FAINT, "sans",
                   "centre")  # fmt: skip

    def _draw_dynamic(self, img, lay: Layout, v: _Version, f: Frame, g: dict) -> None:
        t, px = self.text, lay.px
        player = v.player
        # the cube
        cx0, cx1 = lay.cube
        by0, by1 = lay.body
        top = by0 + px(110)
        size = min(cx1 - cx0, by1 - top) * 0.94
        centre = (cx0 + (cx1 - cx0) * 0.46, top + (by1 - top) * 0.47)
        draw_cube3d(img, f.state, centre, size, f.move, f.progress, self.view)
        if self.behind:
            bs = size * 0.3
            bc = (cx1 - bs * 0.45, by1 - bs * 0.5)
            draw_cube3d(img, f.state, bc, bs, f.move, f.progress, BEHIND)
            t.draw(img, "from behind", bc[0], by1 + px(8), px(13), FAINT, "sans", "centre")
        # the current move, big, and what healing did to it
        n = len(v.moves)
        y = by0 + px(52)
        if f.current is not None:
            move = str(v.moves[f.current].move)
            end = t.draw(img, move, cx0, y, px(62), ACCENT if f.move else TEXT, "bold")
            t.draw(img, f"{f.current + 1} of {n}", end + px(18), y, px(20), DIM)
            mark = v.marks[f.current]
            if mark:
                note = self._mark_note(v, f.current)
                colour = BAD if mark == "removed" or v.name == "as read" else GOOD
                t.draw(img, note, cx0, y + px(36), px(17), colour)
        elif n:
            t.draw(img, "ready", cx0, y, px(40), FAINT, "bold")
            t.draw(img, f"{n} moves", cx0, y + px(36), px(17), DIM)
        # at the end: the verdict, plainly
        if f.done == n and f.t >= player.last_end and f.move is None:
            o = v.outcome
            if o.solved is None:
                text, colour = "Start not scanned", DIM
            elif o.solved:
                text, colour = "Solved", GOOD
            else:
                k = o.misplaced
                text, colour = f"Not solved: {k} sticker{'s' * (k != 1)} out of place", BAD
            t.draw(img, text, cx0, by1 + px(8), px(26), colour, "bold")
        # the current move in the moves text
        if g["cur"] is not None and f.current is not None:
            line = 1 if (g["pair"] and v is self.solve.healed) else 0
            text, _, mark = self._token_style(v, f.current, True)
            self._draw_token(img, g, g["cur"], line, text, TEXT, mark, current=True)
        self._draw_timeline_dynamic(img, lay, v, f)

    def _mark_note(self, v: _Version, i: int) -> str:
        solve = self.solve
        own = 0 if v is solve.read else 1
        pair = next((p for p in solve.columns if p[own] == i), (None, None))
        mark = v.marks[i]
        if mark == "removed":
            return "not in the healed moves"
        if mark == "added":
            return "added by healing"
        other = solve.healed if own == 0 else solve.read
        o = pair[1 - own]
        name = str(other.moves[o].move) if o is not None else "?"
        return f"healed to {name}" if own == 0 else f"read as {name}"

    def _draw_timeline_dynamic(self, img, lay: Layout, v: _Version, f: Frame) -> None:
        t, px = self.text, lay.px
        player = v.player
        x0, x1, k = self._time_x(lay, player)
        tx = lambda s: int(round(x0 + (s - player.begin) * k))  # noqa: E731
        lanes = self._lanes(lay)
        for _, version, y, h in lanes:
            selected = version is v
            for i, m in enumerate(version.moves):
                a = tx(m.start - player.t0)
                b = max(a + px(3), tx(m.end - player.t0))
                past = m.start - player.t0 <= f.t
                mark = version.marks[i]
                if mark in ("removed",) or (mark == "changed" and version.name == "as read"):
                    colour = BAD
                elif mark:
                    colour = GOOD
                else:
                    colour = (200, 198, 195) if past else (105, 103, 101)
                if not selected:
                    colour = tuple(
                        int(0.55 * c + 0.45 * b_) for c, b_ in zip(colour, BG, strict=True)
                    )
                if selected and i == f.current:
                    colour = ACCENT
                cv2.rectangle(img, (a, y + px(3)), (b - 1, y + h - px(3)), colour, -1)
        x = tx(f.t)
        cv2.line(img, (x, lanes[0][2] - px(14)), (x, lanes[-1][2] + lanes[-1][3] + px(6)),
                 ACCENT, px(2))  # fmt: skip
        # play state and time, above the lanes
        y = lay.timeline[0] + px(14)
        state = "playing" if player.playing else "paused"
        speed = f"{player.speed:g}x"
        x, a = lay.main[0], px(13)  # a drawn triangle or two bars: fonts lack the pause sign
        if player.playing:
            tri = np.array([[x, y - a], [x, y], [x + a * 0.87, y - a / 2]]) * 16
            cv2.fillConvexPoly(img, tri.astype(np.int32), TEXT, cv2.LINE_AA, 4)
        else:
            bar = max(2, a // 3)
            cv2.rectangle(img, (x, y - a), (x + bar - 1, y), TEXT, -1)
            cv2.rectangle(img, (x + a - bar, y - a), (x + a - 1, y), TEXT, -1)
        end = t.draw(img, state, x + a + px(10), y, px(16), TEXT)
        t.draw(img, speed, end + px(14), y, px(16), ACCENT if player.speed != 1 else DIM)
        clock = f"{min(max(0.0, f.t), player.duration):.2f} s"
        total = f"of {player.duration:.2f} s"
        end = t.draw(img, total, lay.main[1], y, px(16), FAINT, "sans", "right")
        t.draw(img, clock, lay.main[1] - t.width(total, px(16)) - px(8), y, px(16), TEXT, "mono",
               "right")  # fmt: skip
