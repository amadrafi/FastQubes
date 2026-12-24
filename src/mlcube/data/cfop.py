"""What CFOP solves look like: a fast integer cube, the stages, the algorithms, simulated solves.

``mlcube.moves.heal`` repairs a solve from what is known about how people solve: cross, four
pairs, then algorithms known by heart. This module holds that knowledge, and makes solves of
that kind to measure healing on (no recorded solve has its true moves), and reads them with the
reader's kinds of mistakes (``misread``, ``fake_trace``, ``fake_sightings``).

The integer cube: a state is 20 small numbers, the facelet (0..53, ``mlcube.state.cube``) where
each piece's first sticker is, named as in the scan (centres never move). How the cube is held is
a separate number, an index into ``hold.HOLDS``. ``turn`` moves hundreds of thousands at once.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache

import numpy as np

from mlcube import fast
from mlcube.moves.hold import HOLD_INDEX, HOLDS, Hold, Sighting
from mlcube.moves.notation import Move, parse_sequence
from mlcube.moves.turns import TimedMove
from mlcube.state.cube import _MOVE_AXES, _NRM, _POS, FACES, move_permutation

# ---- the integer cube ------------------------------------------------------------------------

MOVES: tuple[Move, ...] = tuple(Move(b, t) for b in _MOVE_AXES for t in (1, 2, 3))
MOVE_INDEX = {m: i for i, m in enumerate(MOVES)}
N_MOVES = len(MOVES)
NO_MOVE = N_MOVES  # an extra "move" that does nothing


def _places() -> list[list[int]]:
    """Facelets of each corner and edge: first its U/D one (else F/B), then clockwise."""
    at: dict[tuple, list[int]] = {}
    for i, p in enumerate(_POS):
        at.setdefault(tuple(p), []).append(i)
    out = []
    for spots in at.values():
        if len(spots) == 1:
            continue
        spots = sorted(spots, key=lambda i: "UDFBRL".index(FACES[i // 9]))
        if len(spots) == 3 and np.linalg.det(_NRM[spots]) < 0:
            spots[1:] = spots[:0:-1]
        out.append(spots)
    return sorted(out, key=lambda s: (-len(s), s))


PLACES = _places()  # 8 corners, then 12 edges
HOME = np.array([p[0] for p in PLACES], np.uint8)


def _tables():
    """Every move in every hold as one permutation of the scan's facelets, and the next hold."""
    rot = []
    for h in HOLDS:
        perm = np.arange(54)
        for m in parse_sequence(h.rotations):
            for _ in range(m.turns):
                perm = move_permutation(m.base)[perm]
        rot.append(perm)
    centres = {tuple(r[4::9]): i for i, r in enumerate(rot)}
    perms, index = {}, np.zeros((N_MOVES + 1, 24), np.int64)
    after = np.zeros((N_MOVES + 1, 24), np.int64)
    perms[tuple(range(54))] = 0
    after[NO_MOVE] = np.arange(24)
    for i, m in enumerate(MOVES):
        p = np.arange(54)
        for _ in range(m.turns):
            p = move_permutation(m.base)[p]
        for h, r in enumerate(rot):
            held = p[r]
            after[i, h] = centres[tuple(held[4::9])]
            back = np.argsort(rot[after[i, h]])
            index[i, h] = perms.setdefault(tuple(back[held]), len(perms))
    return np.array(list(perms), np.uint8), index, after, np.array([np.argsort(r) for r in rot])


PERMS, _PERM_OF, NEXT_HOLD, HELD_AT = _tables()  # HELD_AT[h][f]: scan's facelet seen at held f
_FLAT = PERMS.reshape(-1)


def turn(states: np.ndarray, holds: np.ndarray, moves) -> tuple[np.ndarray, np.ndarray]:
    """(n, 20) states and (n,) holds after one move each (indices into ``MOVES``, as held)."""
    offset = _PERM_OF[moves, holds].astype(np.int32) * 54
    return _FLAT[states + np.atleast_1d(offset)[:, None]], NEXT_HOLD[moves, holds]


@cache
def _neighbours() -> np.ndarray:
    """(54, 3): the facelets of the piece at a facelet, clockwise from it (edges: 2, repeated)."""
    out = np.zeros((54, 3), np.int64)
    for spots in PLACES:
        for j, f in enumerate(spots):
            ring = spots[j:] + spots[:j]
            out[f] = ring if len(ring) == 3 else [*ring, ring[0]]
    return out


def from_facelets(state: str) -> np.ndarray:
    """54 letters, centres in their own places -> (20,) the integer state."""
    out = np.zeros(20, np.uint8)
    pieces = {frozenset(p): (i, p) for i, p in enumerate([[f // 9 for f in s] for s in PLACES])}
    for spots in PLACES:
        seen = [FACES.index(state[f]) for f in spots]
        if frozenset(seen) not in pieces:
            raise ValueError(
                "not a cube: no piece has the colours " + "".join(FACES[c] for c in seen)
            )
        i, colours = pieces[frozenset(seen)]
        out[i] = spots[seen.index(colours[0])]
    if len(set(out.tolist())) < 20:
        raise ValueError("not a cube: a piece is there twice")
    return out


UNKNOWN = 6  # a colour that was never seen (``colours`` with ``unknown``)


def colours(states: np.ndarray, unknown: np.ndarray | None = None) -> np.ndarray:
    """(n, 20) states -> (n, 54) colour (index into FACES) at each of the scan's facelets.
    ``unknown``: (20, 3) which sticker of each piece (in ``PLACES`` order) has a colour nobody
    knows; those show ``UNKNOWN``."""
    ring, rows = _neighbours(), np.arange(len(states))
    out = np.tile(np.repeat(np.arange(6, dtype=np.uint8), 9), (len(states), 1))
    for i, home in enumerate(PLACES):
        where = ring[states[:, i]]
        for j, f in enumerate(home):
            out[rows, where[:, j]] = UNKNOWN if unknown is not None and unknown[i, j] else f // 9
    return out


def unknown_stickers(state: str, seen: str) -> np.ndarray:
    """(20, 3) for ``colours``: the stickers of each piece whose colour ``seen`` (the state with
    ``?`` where nobody saw) does not give, ``state`` being any completion of it."""
    out = np.zeros((20, 3), bool)
    where = _neighbours()[from_facelets(state)]
    for i, home in enumerate(PLACES):
        for j in range(len(home)):
            out[i, j] = seen[where[i, j]] == "?"
    return out


def to_facelets(state: np.ndarray) -> str:
    return "".join(FACES[c] for c in colours(np.asarray(state)[None])[0])


@cache
def sequence_permutation(text: str, hold: int) -> tuple[np.ndarray, int]:
    """A whole sequence from a hold, as one permutation of the scan's facelets + the new hold."""
    perm = np.arange(54, dtype=np.uint8)
    for m in parse_sequence(text):
        i = MOVE_INDEX[m]
        perm, hold = PERMS[_PERM_OF[i, hold]][perm], int(NEXT_HOLD[i, hold])
    return perm, hold


# ---- stages ----------------------------------------------------------------------------------

CROSS, PAIRS, OLL_DONE, DONE = 1, (2, 3, 4, 5), 6, 7
STAGES = ("cross", "pair 1", "pair 2", "pair 3", "pair 4", "OLL", "PLL")
# Chance that a scrambled cube happens to be this far, given that it passed the stage before
# (any of the open slots will do for a pair). Together: 1 in 4.3e19.
CHANCE = (1 / 190080, 4 / 384, 3 / 294, 2 / 216, 1 / 150, 4 / (216 * 4), 1 / 288)
BOTTOM = np.array([FACES.index(h.face("D")) for h in HOLDS])


@cache
def _stage_tables():
    faces = [{f // 9 for f in p} for p in PLACES]
    edges = [i for i in range(20) if len(PLACES[i]) == 2]
    corners = [i for i in range(20) if len(PLACES[i]) == 3]
    cross, pairs, flat = (
        np.zeros(6, np.int64),
        np.zeros((6, 4), np.int64),
        np.zeros((6, 20, 54), bool),
    )
    for c in range(6):
        cross[c] = sum(1 << i for i in edges if c in faces[i])
        slots = [(k, e) for k in corners for e in edges
                 if c in faces[k] and c not in faces[e] and faces[e] < faces[k]]  # fmt: skip
        pairs[c] = [(1 << k) | (1 << e) for k, e in slots]
        top = (c + 3) % 6  # its sticker must be on the top face; the lower pieces do not matter
        for i, home in enumerate(PLACES):
            if top not in faces[i]:
                flat[c, i] = True
                continue
            j = [f // 9 for f in home].index(top)
            flat[c, i] = _neighbours()[:, j] // 9 == top
    return cross, pairs, flat


_BITS = (1 << np.arange(20)).astype(np.int32)


def stage_of(states: np.ndarray, holds: np.ndarray) -> np.ndarray:
    """(n,) how far a CFOP solve is, with the cross held at the bottom: 0 nothing, 1 cross,
    2-5 pairs, 6 last layer oriented, 7 solved up to the last turns of the top (AUF)."""
    cross, pairs, flat = _stage_tables()
    bottom = BOTTOM[holds]
    home = (states == HOME) @ _BITS
    out = ((home & cross[bottom]) == cross[bottom]).astype(np.int8)
    at = np.flatnonzero(out)
    p = pairs[bottom[at]]
    out[at] += ((home[at, None] & p) == p).sum(1).astype(np.int8)
    at = np.flatnonzero(out == PAIRS[-1])
    if len(at):
        ok = flat[bottom[at, None], np.arange(20), states[at]].all(1)
        out[at[ok]] = OLL_DONE
        at = at[ok]
        out[at[is_done(states[at], holds[at])]] = DONE
    return out


def is_done(states: np.ndarray, holds: np.ndarray) -> np.ndarray:
    """(n,) solved, or solved but for a turn of the top."""
    out, s = np.zeros(len(states), bool), states
    for _ in range(4):
        out |= (s == HOME).all(1)
        s, _ = turn(s, holds, np.full(len(s), MOVE_INDEX[Move("U")]))
    return out


# ---- every way to finish a stage -------------------------------------------------------------
# What the solver did next is one of a few thousand ways to finish the stage they are in. These
# come from the cube, not from what the reader heard: they hold the true moves even where the
# reader missed most of them (a cross is planned in inspection and done in one fast go).

FACE_TURNS = tuple(i for i, m in enumerate(MOVES) if m.base in "URFDLB")
ROTATIONS = tuple(i for i, m in enumerate(MOVES) if m.is_rotation)


@cache
def _rotations(hold: int) -> dict[int, tuple[int, ...]]:
    """Fewest whole-cube turns (indices into ``MOVES``) from ``hold`` to every hold."""
    best, front = {hold: ()}, [hold]
    while front:
        nxt = []
        for h in front:
            for r in ROTATIONS:
                g = int(NEXT_HOLD[r, h])
                if g not in best:
                    best[g] = best[h] + (r,)
                    nxt.append(g)
        front = nxt
    return best


def cross_solutions(state: np.ndarray, hold: int, colour: int = 0, extra: int = 3,
                    cap: int = 11, limit: int = 100_000) -> list[tuple[int, ...]]:  # fmt: skip
    """Every way to solve the cross of ``colour`` (index into ``FACES``) with face turns, at
    most ``extra`` turns more than the fewest and at most ``cap``: indices into ``MOVES``, as
    held from ``hold``. When the colour is not at the bottom, the cube is turned first (the
    fewest rotations to each hold that has it there). Fewer extra turns when that would give
    more than ``limit``."""
    if fast.heal() is not None:
        rows = cross_array(state, hold, colour, extra, cap, limit)
        lengths = (rows != NO_MOVE).sum(1).tolist()
        return [tuple(q[:n]) for q, n in zip(rows.tolist(), lengths, strict=True)]
    dist, edges, table, power = _cross_distances(colour)
    dist = dist.tobytes()  # indexing bytes with ints is fast
    p = [int(x) for x in power]
    at = tuple(int(x) for x in table[np.asarray(state)[edges]])
    places = sorted({f for i in range(8, 20) for f in PLACES[i]})
    small = np.full(54, 0, np.int64)
    small[places] = np.arange(24)
    out: list[tuple[int, ...]] = []
    for target, spin in sorted(_rotations(hold).items(), key=lambda kv: len(kv[1])):
        if BOTTOM[target] != colour or (BOTTOM[hold] == colour and target != hold):
            continue
        moved = [small[PERMS[_PERM_OF[i, target]][places]] for i in FACE_TURNS]
        steps = [(i, MOVES[i].base, tuple(int(x) for x in m))
                 for i, m in zip(FACE_TURNS, moved, strict=True)]  # fmt: skip
        fewest = dist[sum(a * b for a, b in zip(at, p, strict=True))]
        found: list[tuple[int, ...]] = []
        for more in range(extra + 1):
            bound = min(fewest + more, cap)
            these = _crosses(at, steps, dist, p, bound, limit)
            if these is None:  # too many: keep the shorter ones
                break
            found = these
            if bound >= cap:
                break
        out += [spin + f for f in found]
    return out


def cross_array(state: np.ndarray, hold: int, colour: int = 0, extra: int = 3, cap: int = 11,
                limit: int = 100_000) -> np.ndarray:  # fmt: skip
    """``cross_solutions`` as one array, a row each, padded with ``NO_MOVE``."""
    rust = fast.heal()
    if rust is None:
        got = cross_solutions(state, hold, colour, extra, cap, limit)
        out = np.full((len(got), max([len(q) for q in got], default=1) or 1), NO_MOVE, np.int64)
        for i, q in enumerate(got):
            out[i, : len(q)] = q
        return out
    dist, edges, table, power = _cross_distances(colour)
    at = [int(x) for x in table[np.asarray(state)[edges]]]
    places = sorted({f for i in range(8, 20) for f in PLACES[i]})
    small = np.full(54, 0, np.int64)
    small[places] = np.arange(24)
    fewest = int(dist[np.dot(at, power)])
    parts = []
    for target, spin in sorted(_rotations(hold).items(), key=lambda kv: len(kv[1])):
        if BOTTOM[target] != colour or (BOTTOM[hold] == colour and target != hold):
            continue
        steps = [(i, i // 3, small[PERMS[_PERM_OF[i, target]][places]].tolist())
                 for i in FACE_TURNS]  # fmt: skip
        found = None
        for more in range(extra + 1):
            bound = min(fewest + more, cap)
            these = rust.crosses(at, steps, dist, bound, limit)
            if these is None:  # too many: keep the shorter ones
                break
            found = these
            if bound >= cap:
                break
        if found is not None and len(found):
            turned = np.tile(np.array(spin, np.int64), (len(found), 1))
            parts.append(np.hstack([turned, found]))
    width = max([x.shape[1] for x in parts], default=1)
    pad = [np.pad(x, ((0, 0), (0, width - x.shape[1])), constant_values=NO_MOVE) for x in parts]
    return np.concatenate(pad) if pad else np.full((0, 1), NO_MOVE, np.int64)


def _crosses(at: tuple, steps: list, dist: bytes, p: list[int], bound: int,
             most: int) -> list[tuple[int, ...]] | None:  # fmt: skip
    """Every sequence of ``steps`` (move index, layer, where each of the 24 edge stickers goes)
    of at most ``bound`` turns, no layer twice in a row, that first solves the cross from the
    four edges at ``at``; None when there are more than ``most``."""
    found: list[tuple[int, ...]] = []
    p0, p1, p2, p3 = p
    path: list[int] = []

    def dfs(a: int, b: int, c: int, d: int, last: str | None) -> bool:
        if dist[a * p0 + b * p1 + c * p2 + d * p3] == 0:
            found.append(tuple(path))
            return len(found) <= most
        room = bound - len(path) - 1
        for i, base, st in steps:
            if base == last:
                continue
            na, nb, nc, nd = st[a], st[b], st[c], st[d]
            if dist[na * p0 + nb * p1 + nc * p2 + nd * p3] <= room:
                path.append(i)
                ok = dfs(na, nb, nc, nd, base)
                path.pop()
                if not ok:
                    return False
        return True

    return found if dfs(*at, None) else None


# Whole-cube turns people make between two inserts of one pair: the cube turned so the second
# goes in at the front (or the bottom two layers turned, ``Dw``, the same with the top kept)
BETWEEN = ("", "y", "y'", "y2", "Dw", "Dw'")


def pair_solutions(state: np.ndarray, hold: int, depth: int = 2,
                   limit: int = 20000) -> list[tuple[int, ...]]:  # fmt: skip
    """Ways to solve one more pair while keeping the cross and the pairs already solved: maybe
    a turn of the whole cube about the vertical, then one to ``depth`` short inserts
    (``_triggers``, each after a turn of the top), the last maybe after another turn of the
    cube (``BETWEEN``), as people build pairs. Indices into ``MOVES``, as held from ``hold``,
    shortest first; ``depth`` + 1 inserts from a turn of the cube that finds none with
    ``depth`` (people rather do one more insert than turn the cube). Empty when the cross is not
    solved at the bottom."""
    if (rust := fast.heal()) is not None:
        states = np.asarray(state, np.uint8).reshape(1, 20)
        return rust.pair_solutions(states, [int(hold)], depth, limit)[0]
    state = np.asarray(state)
    bottom = int(BOTTOM[hold])
    _, pairs, _ = _stage_tables()
    home = int((state == HOME) @ _BITS)
    keep = list(_cross_edges(bottom))
    if any(not home >> i & 1 for i in keep):
        return []
    done = [int(p) for p in pairs[bottom] if home & p == p]
    keep += [i for p in done for i in range(20) if p >> i & 1]
    todo = [int(p) for p in pairs[bottom] if int(p) not in done]
    if not todo:  # every pair is in: nothing to insert
        return []

    def slots_at(h: int) -> dict[str, list[int]]:
        out = {}
        for p in todo:
            piece = [i for i in range(20) if p >> i & 1]
            at = [int(np.flatnonzero(HELD_AT[h] == f)[0]) for f in PLACES[piece[1]]]
            side = {FACES[f // 9] for f in at}
            out["".join(x for x in "FBRL" if x in side)] = piece
        return out

    found: set[str] = set()
    for spin in ("", "y", "y'", "y2"):
        _, h = sequence_permutation(spin, hold)
        slots = slots_at(h)
        texts = [t for t, _ in _triggers(set(slots), bool(spin))]
        perms = np.stack([sequence_permutation(t, h)[0] for t in texts])
        # the last insert, maybe after turning the cube again
        last = []
        for b in BETWEEN:
            open_then = set(slots_at(sequence_permutation(b, h)[1]))
            last += [f"{b} {t}".strip() for t, _ in _triggers(open_then, bool(b))]
        last_perms = np.stack([sequence_permutation(t, h)[0] for t in last])
        n, plain = len(texts), 0  # plain: found without turning the cube between inserts
        for d in range(1, depth + 2):  # one more insert when none would do from this turn
            if d > depth and plain:
                break
            for piece in slots.values():
                track = [*keep, *piece]
                at = state[track][None]
                for _ in range(d - 1):
                    at = perms[:, at].reshape(-1, len(track))
                goal = HOME[track]
                for lo in range(0, len(last), 64):  # the last insert, in chunks
                    end = last_perms[lo : lo + 64][:, at]  # (chunk, rows, track)
                    for c, r in zip(*np.nonzero((end == goal).all(2)), strict=True):
                        i, steps = int(r), [last[lo + int(c)]]
                        plain += lo + int(c) < n  # ``last`` starts with ``texts`` unturned
                        for k in range(d - 1, 0, -1):
                            j, i = divmod(i, n ** (k - 1))
                            steps.append(texts[j])
                        found.add(_tidy(f"{spin} {' '.join(steps[::-1])}"))
    seqs = {tuple(MOVE_INDEX[m] for m in parse_sequence(t)) for t in found}
    return sorted(seqs, key=lambda q: (len(q), q))[:limit]


def fast_tables() -> tuple:
    """What the Rust part (``mlcube.fast``) needs to know of the cube, in the order it asks."""

    def moves(text: str) -> list[int]:
        return [MOVE_INDEX[m] for m in parse_sequence(text)]

    slots = ("FR", "FL", "BR", "BL")  # their bits, in this order
    triggers = [
        [moves(t) for t, _ in _triggers({x for i, x in enumerate(slots) if k >> i & 1}, False)]
        for k in range(16)
    ]
    pairs = _stage_tables()[1]
    return (PERMS, _PERM_OF, NEXT_HOLD, np.ascontiguousarray(HELD_AT), HOME, PLACES,
            [m.turns for m in MOVES], [int(b) for b in BOTTOM], pairs.tolist(),
            [_cross_edges(c) for c in range(6)], triggers,
            [moves(t) for t in ("", "y", "y'", "y2")], [moves(t) for t in BETWEEN])  # fmt: skip


# ---- algorithms ------------------------------------------------------------------------------


def _read(text: str) -> dict[str, tuple[str, ...]]:
    """``name: alg | alg ...`` lines (a line ending in | goes on) -> every way to do each case."""
    out = {}
    for line in text.replace("|\n", "|").strip().splitlines():
        name, algs = line.split(":")
        out[name.strip()] = tuple(" ".join(a.split()) for a in algs.split("|"))
    return out


# The usual fingertrick versions, the most common first. Cases are numbered as everywhere.
# Checked in tests: each leaves the first two layers alone and all versions solve one case.
OLL = _read(
    """
    1: R U2 R2 F R F' U2 R' F R F' | R U' R2 D' Rw U' Rw' D R2 U R'
    2: F R U R' U' F' Fw R U R' U' Fw' | F R U R' U' S R U R' U' Fw' |
        Rw U Rw' U2 Rw U2 R' U2 R U' Rw'
    3: Fw R U R' U' Fw' U' F R U R' U' F' | Rw' R2 U R' U Rw U2 Rw' U M'
    4: Fw R U R' U' Fw' U F R U R' U' F' | M U' Rw U2 Rw' U' R U' R' M' |
        M U' Rw U2 Rw' U' R U' R2 Rw
    5: Rw' U2 R U R' U Rw | Lw' U2 L U L' U Lw
    6: Rw U2 R' U' R U' Rw'
    7: Rw U R' U R U2 Rw'
    8: Rw' U' R U' R' U2 Rw | Lw' U' L U' L' U2 Lw
    9: R U R' U' R' F R2 U R' U' F'
    10: R U R' U R' F R F' R U2 R' | R U R' y R' F R U' R' F' R
    11: Rw U R' U R' F R F' R U2 Rw' | M R U R' U R U2 R' U M' | Rw' R2 U R' U R U2 R' U M'
    12: M' R' U' R U' R' U2 R U' M | F R U R' U' F' U F R U R' U' F' |
        M U2 R' U' R U' R' U2 R U M'
    13: F U R U' R2 F' R U R U' R' | Rw U' Rw' U' Rw U Rw' F' U F | F U R U2 R' U' R U R' F'
    14: R' F R U R' F' R F U' F' | F' U' L' U L2 F L' U' L' U L
    15: Rw' U' Rw R' U' R U Rw' U Rw | Lw' U' Lw L' U' L U Lw' U Lw | Rw' U' M' U' R U Rw' U Rw
    16: Rw U Rw' R U R' U' Rw U' Rw' | Rw U M U R' U' Rw U' Rw'
    17: F R' F' R2 Rw' U R U' R' U' M' | R U R' U R' F R F' U2 R' F R F'
    18: Rw U R' U R U2 Rw2 U' R U' R' U2 Rw | F R U R' U y' R' U2 R' F R F' |
        R U2 R2 F R F' U2 M' U R U' Rw'
    19: Rw' R U R U R' U' M' R' F R F' | M U R U R' U' M' R' F R F' | S' R U R' S U' R' F R F'
    20: Rw U R' U' M2 U R U' R' U' M' | M U R U R' U' M2 U R U' Rw' |
        S' R U R' S U' M' U R U' Rw'
    21: R U2 R' U' R U R' U' R U' R' | R U R' U R U' R' U R U2 R' |
        F R U R' U' R U R' U' R U R' U' F'
    22: R U2 R2 U' R2 U' R2 U2 R | Fw R U R' U' Fw' F R U R' U' F' | R' U2 R2 U R2 U R2 U2 R'
    23: R2 D' R U2 R' D R U2 R | R2 D R' U2 R D' R' U2 R' |
        R U R' U' R U' R' U2 R U' R' U2 R U R'
    24: Rw U R' U' Rw' F R F' | Lw' U' L U R U' Rw' F
    25: F' Rw U R' U' Rw' F R | R' F R B' R' F' R B | F R' F' Rw U R U' Rw' |
        x R' U R D' R' U' R D x'
    26: R U2 R' U' R U' R' | L' U' L U' L' U2 L | R' U' R U' R' U2 R
    27: R U R' U R U2 R' | L' U2 L U L' U L | R' U2 R U R' U R
    28: Rw U R' U' M U R U' R' | Rw U R' U' Rw' R U R U' R'
    29: R U R' U' R U' R' F' U' F R U R' | Rw2 D' Rw U Rw' D Rw2 U' Rw' U' Rw |
        M U R U R' U' R' F R F' M'
    30: F R' F R2 U' R' U' R U R' F2 | F U R U2 R' U' R U2 R' U' F' |
        Rw2 D Rw' U' Rw D' Rw2 U Rw U Rw'
    31: R' U' F U R U' R' F' R | S' L' U' L U L F' L' Fw | S R U R' U' Fw' U' F
    32: L U F' U' L' U L F L' | S R U R' U' R' F R Fw' | R U B' U' R' U R B R'
    33: R U R' U' R' F R F'
    34: R U R2 U' R' F R U R U' F' | R U R' U' B' R' F R F' B | F R U R' U' R' F' Rw U R U' Rw'
    35: R U2 R2 F R F' R U2 R'
    36: L' U' L U' L' U L U L F' L' F | R' U' R U' R' U R U R B' R' B |
        R U R' F' R U R' U' R' F R U' R' F R F'
    37: F R' F' R U R U' R' | F R U' R' U' R U R' F'
    38: R U R' U R U' R' U' R' F R F'
    39: L F' L' U' L U F U' L' | R U R' F' U' F U R U2 R' | Fw' Rw U Rw' U' Rw' F Rw S
    40: R' F R U R' U' F' U R
    41: R U R' U R U2 R' F R U R' U' F' | R U' R' U2 R U y R U' R' U' F'
    42: R' U' R U' R' U2 R F R U R' U' F' | L' U L U2 L' U' y' L' U L U F
    43: R' U' F' U F R | Fw' L' U' L U Fw | F' U' L' U L F
    44: F U R U' R' F' | Fw R U R' U' Fw'
    45: F R U R' U' F'
    46: R' U' R' F R F' U R
    47: F' L' U' L U L' U' L U F | R' U' R' F R F' R' F R F' U R |
        R' U' Lw' U R U' R' U R U' x' U R
    48: F R U R' U' R U R' U' F' | R U2 R' U' R U R' U2 R' F R F'
    49: Rw U' Rw2 U Rw2 U Rw2 U' Rw | R B' R2 F R2 B R2 F' R
    50: Rw' U Rw2 U' Rw2 U' Rw2 U Rw' | R' F R2 B' R2 F' R2 B R'
    51: Fw R U R' U' R U R' U' Fw' | F U R U' R' U R U' R' F'
    52: R' U' R U' R' U F' U F R | R U R' U R U' y R U' R' F' | R U R' U R U' B U' B' R'
    53: Rw' U2 R U R' U' R U R' U Rw | Lw' U2 L U L' U' L U L' U Lw |
        Rw' U' R U' R' U R U' R' U2 Rw
    54: Rw U2 R' U' R U R' U' R U' Rw' | Rw U R' U R U' R' U R U2 Rw'
    55: R U2 R2 U' R U' R' U2 F R F' | R' F R U R U' R2 F' R2 U' R' U R U R' |
        R' F U R U' R2 F' R2 U R' U' R
    56: Rw' U' Rw U' R' U R U' R' U R Rw' U Rw | Rw U Rw' U R U' R' U R U' R' Rw U' Rw' |
        F R U R' U' R F' Rw U R' U' Rw'
    57: R U R' U' M' U R U' Rw' | R U R' U' Rw R' U R U' Rw'
    """
)  # fmt: skip

PLL = _read(
    """
    Aa: x R' U R' D2 R U' R' D2 R2 x' | x' R2 D2 R' U' R D2 R' U R' x |
        Lw' U R' D2 R U' R' D2 R2 x'
    Ab: x R2 D2 R U R' D2 R U' R x' | x' R U' R D2 R' U R D2 R2 x
    E: x' R U' R' D R U R' D' R U R' D R U' R' D' x |
        x' L' U L D' L' U' L D L' U' L D' L' U L D x
    F: R' U' F' R U R' U' R' F R2 U' R' U' R U R' U R |
        R' U2 R' U' y R' F' R2 U' R' U R' F R U' F
    Ga: R2 U R' U R' U' R U' R2 U' D R' U R D' | R2 Uw R' U R' U' R Uw' R2 y' R' U R
    Gb: R' U' R U D' R2 U R' U R U' R U' R2 D | R' U' R y R2 Uw R' U R U' R Uw' R2 |
        F' U' F R2 Uw R' U R U' R Uw' R2
    Gc: R2 U' R U' R U R' U R2 U D' R U' R' D | R2 Uw' R U' R U R' Uw R2 y R U' R' |
        R2 Uw' R U' R U R' Uw R2 Fw R' Fw'
    Gd: R U R' U' D R2 U' R U' R' U R' U R2 D' | R U R' y' R2 Uw' R U' R' U R' Uw R2
    H: M2 U M2 U2 M2 U M2 | M2 U' M2 U2 M2 U' M2 | M2 U2 M2 U M2 U2 M2
    Ja: x R2 F R F' R U2 Rw' U Rw U2 x' | R' U L' U2 R U' R' U2 R L |
        L' U' L F L' U' L U L F' L2 U L | R U' L' U R' U2 L U' L' U2 L
    Jb: R U R' F' R U R' U' R' F R2 U' R' | R U2 R' U' R U2 L' U R' U' L
    Na: R U R' U R U R' F' R U R' U' R' F R2 U' R' U2 R U' R' |
        L U' R U2 L' U R' L U' R U2 L' U R'
    Nb: R' U R U' R' F' U' F R U R' F R' F' R U' R | R' U L' U2 R U' L R' U L' U2 R U' L |
        Rw' D' F Rw U' Rw' F' D Rw2 U Rw' U' Rw' F Rw F'
    Ra: R U' R' U' R U R D R' U' R D' R' U2 R' | R U R' F' R U2 R' U2 R' F R U R U2 R'
    Rb: R2 F R U R U' R' F' R U2 R' U2 R | R' U2 R U2 R' F R U R' U' R' F' R2 |
        R' U2 R' D' R U' R' D R U R U' R' U' R
    T: R U R' U' R' F R2 U' R' U' R U R' F'
    Ua: M2 U M U2 M' U M2 | R U' R U R U R U' R' U' R2 | M2 U M' U2 M U M2 |
        R2 U' R' U' R U R U R U' R
    Ub: M2 U' M U2 M' U' M2 | R2 U R U R' U' R' U' R' U R' | M2 U' M' U2 M U' M2 |
        R' U R' U' R' U' R' U R U R2
    V: R' U R' U' y R' F' R2 U' R' U R' F R F | R U' R U R' D R D' R U' D R2 U R2 D' R2 |
        R' U R' U' R D' R' D R' U D' R2 U' R2 D R2
    Y: F R U' R' U' R U R' F' R U R' U' R' F R F' | F R' F R2 U' R' U' R U R' F' R U R' U' F'
    Z: M2 U M2 U M' U2 M2 U2 M' | M' U M2 U M2 U M' U2 M2 | M' U' M2 U' M2 U' M' U2 M2 |
        M2 U' M2 U' M' U2 M2 U2 M'
    """
)  # fmt: skip

# First two layers, the slot in front on the right. Used for what moves usually follow each
# other, not as fixed sequences: people do pairs in their own ways.
F2L = tuple(
    " ".join(a.split())
    for a in """
    U R U' R' | F R' F' R | F' U' F | R U R' | U' R U R' U2 R U' R' | U F' U' F U2 F' U F |
    U' R U2 R' U2 R U' R' | U F' U2 F U2 F' U F | U' R U' R' U F' U' F | U' R U R' U R U R' |
    U' R U2 R' U F' U' F | R U' R' U R U' R' U2 R U' R' | U F' U F U' F' U' F |
    U' R U' R' U R U R' | R U R' U2 R U' R' U R U' R' | R U' R' U2 F' U' F |
    R U2 R' U' R U R' | F' U2 F U F' U' F | U R U2 R' U R U' R' | U' F' U2 F U' F' U F |
    R U' R' U2 R U R' | F' U F U2 F' U' F | U R U' R' U' R U' R' U R U' R' |
    F U R U' R' F' R U' R' | U' F' U F U R U' R' | U R U' R' U' F' U F | R U' R' U R U' R' |
    R U R' U' F R' F' R | R' F R F' R' F R F' | R U R' U' R U R' | U' R' F R F' R U' R' |
    U R U' R' U R U' R' U R U' R' | U' R U' R' U2 R U' R' | U R U R' U2 R U R' |
    U' R U R' U F' U' F | U F' U' F U' R U R' | R U' R' U' R U R' U2 R U' R' |
    R U' R' U R U2 R' U R U' R' | R U' R' F R U R' U' F' R U' R' |
    R U' R' Rw U' Rw' U2 Rw U Rw' | R U R' U R U' R' | U2 R U' R' | U2 R U R' | U R U R'
    """.split("|")
)

_MIRROR = {"R": "L", "L": "R", "Rw": "Lw", "Lw": "Rw", "x": "x", "M": "M"}


def mirrored(text: str) -> str:
    """The same algorithm for the other hand: left and right swapped, all directions reversed."""
    out = []
    for m in parse_sequence(text):
        turns = m.turns if m.base in "xM" else (4 - m.turns) % 4 or 4
        out.append(str(Move(_MIRROR.get(m.base, m.base), 2 if m.turns == 2 else turns)))
    return " ".join(out)


# ---- simulated solves ------------------------------------------------------------------------


@dataclass
class SimulatedSolve:
    """One made-up CFOP solve: what really happened."""

    start_state: str  # as scanned
    hold: Hold  # before the first move
    moves: list[TimedMove]  # as the solver names them
    stages: list[tuple[str, int]] = field(default_factory=list)  # name, moves done at its end


@cache
def _cross_distances(colour: int) -> np.ndarray:
    """Face turns from every place of the four cross edges to solved (index: base 54)."""
    edges = _cross_edges(colour)
    places = sorted({f for i in range(8, 20) for f in PLACES[i]})
    small = np.full(54, 255, np.uint8)
    small[places] = np.arange(24)
    moves = [
        int(_PERM_OF[MOVE_INDEX[Move(f, t)], HOLD_INDEX[Hold()]]) for f in FACES for t in (1, 2, 3)
    ]
    steps = small[PERMS[moves][:, places]].astype(np.int32)  # (18, 24)
    dist = np.full(24**4, 255, np.uint8)
    front = small[HOME[edges]].astype(np.int32)[None]
    power = 24 ** np.arange(4)
    dist[front @ power], d = 0, 0
    while len(front):
        d += 1
        new = steps[:, front].reshape(-1, 4)
        key = new @ power
        key, first = np.unique(key, return_index=True)
        fresh = dist[key] == 255
        dist[key[fresh]] = d
        front = new[first[fresh]]
    table = np.full(54, 0, np.int64)
    table[places] = np.arange(24)
    return dist, edges, table, power


def fewest_cross_moves(state: np.ndarray, colour: int) -> int:
    """Fewest face turns that solve the cross of ``colour`` (index into ``FACES``) from a state."""
    dist, edges, table, power = _cross_distances(colour)
    return int(dist[table[np.asarray(state)[edges]] @ power])


def _cross_edges(colour: int) -> list[int]:
    return [i for i in range(8, 20) if colour in [f // 9 for f in PLACES[i]]]


def _triggers(open_slots: set[str], turned: bool) -> list[tuple[str, float]]:
    """(moves, how awkward) of the short inserts people build pairs from, for the open slots.
    After turning the cube for a pair they use the front ones."""
    back = 2.0 if turned else 0.5
    of = {
        "FR": [("R {} R'", 0), ("F' {} F", 0.7)],
        "FL": [("L' {} L", 0), ("F {} F'", 0.7)],
        "BR": [("R' {} R", back)],
        "BL": [("L {} L'", back)],
    }
    out = []
    for slot in sorted(open_slots):
        out += [(t.format(u), c) for t, c in of[slot] for u in ("U", "U'", "U2")]
        out += {"FR": [("R' F R F'", 0.5), ("F R' F' R", 0.5)],
                "FL": [("L F' L' F", 0.5), ("F' L F L'", 0.5)]}.get(slot, [])  # fmt: skip
    return [(f"{a} {t}".strip(), c + (0.5 if a == "U2" else 0)) for a in ("", "U", "U'", "U2")
            for t, c in out]  # fmt: skip


class _Solver:
    """Solves a scrambled cube the way people do, writing the moves down as it goes."""

    def __init__(self, state: np.ndarray, hold: int, rng: np.random.Generator, look: int = 1):
        self.state, self.hold, self.rng, self.look = state, hold, rng, look
        self.parts: list[tuple[str, str]] = []  # (stage, moves)

    def do(self, stage: str, text: str) -> None:
        perm, self.hold = sequence_permutation(text, self.hold)
        self.state = perm[self.state]
        self.parts.append((stage, text))

    def cross(self) -> None:
        colour, text = int(BOTTOM[self.hold]), []
        dist, edges, table, power = _cross_distances(colour)
        state, spare = self.state, int(self.rng.integers(0, 3))  # people are not optimal
        last = ""
        while (d := dist[table[state[edges]] @ power]) > 0:
            options = []
            for f in "RUFLDB":
                for t in (1, 2, 3):
                    m = Move(f, t)
                    s = PERMS[_PERM_OF[MOVE_INDEX[m], self.hold]][state]
                    worse = int(dist[table[s[edges]] @ power]) - int(d)
                    if worse < 0 or (worse == 0 and spare > 0 and f != last):
                        cost = (worse + 1) * 2 + {"B": 1.5, "U": 0.5}.get(f, 0)
                        options.append((cost + self.rng.gumbel(0, 0.7), worse, m, s))
            _, worse, m, state = min(options, key=lambda o: o[0])
            spare -= worse + 1
            last = m.base
            text.append(str(m))
        self.do("cross", _tidy(" ".join(text)))

    def pair(self, name: str) -> None:
        best = None
        bottom = int(BOTTOM[self.hold])
        _, pairs, _ = _stage_tables()
        home = int((self.state == HOME) @ _BITS)
        keep = [i for i in _cross_edges(bottom)]
        done = [p for p in pairs[bottom] if home & p == p]
        keep += [i for p in done for i in range(20) if p >> i & 1]
        for spin, effort in (("", 0.0), ("y", 2.5), ("y'", 2.5), ("y2", 4.0)):
            _, hold = sequence_permutation(spin, self.hold)
            slots = {}
            for p in pairs[bottom]:
                if p in done:
                    continue
                piece = [i for i in range(20) if p >> i & 1]
                at = [int(np.flatnonzero(HELD_AT[hold] == f)[0]) for f in PLACES[piece[1]]]
                side = {FACES[f // 9] for f in at}
                slots["".join(x for x in "FBRL" if x in side)] = piece
            triggers = _triggers(set(slots), bool(spin))
            perms = np.stack([sequence_permutation(t, hold)[0] for t, _ in triggers])
            cost = np.array([len(t.split()) + c for t, c in triggers])
            for piece in slots.values():
                track = [*keep, *piece]
                goal = HOME[track]
                for depth in (1, 2, 3):
                    if depth == 3 and best is not None:
                        break
                    at, total = self.state[track][None], np.zeros(1)
                    for _ in range(depth):
                        at = perms[:, at].reshape(-1, len(track))
                        total = (cost[:, None] + total[None]).reshape(-1)
                    hit = np.flatnonzero((at == goal).all(1))
                    if not len(hit):
                        continue
                    noisy = total[hit] + effort + self.rng.gumbel(0, 1.0, len(hit))
                    k = int(np.argmin(noisy))
                    if best is None or noisy[k] < best[0]:
                        n, steps = len(triggers), []
                        i = int(hit[k])
                        for _ in range(depth):  # the last trigger varies slowest
                            i, j = i % n ** (depth - 1), i // n ** (depth - 1)
                            steps.append(triggers[j][0])
                            depth -= 1
                        best = (noisy[k], f"{spin} {' '.join(steps[::-1])}".strip())
                    break
        if best is None:  # take a piece out of its wrong slot first
            best = (0, str(self.rng.choice(["R U R'", "L' U' L", "R' U' R", "L U L'"])))
        self.do(name, _tidy(best[1]))

    def last_layer(self, stage: str, goal: int, cases: dict[str, tuple[str, ...]]) -> None:
        """Turn the top, do an algorithm; the same solver always picks the same version."""
        options = []
        for auf in ("", "U", "U'", "U2"):
            for algs in cases.values():
                alg = algs[self.look % len(algs)]
                text = _tidy(f"{auf} {alg}")
                perm, hold = sequence_permutation(text, self.hold)
                if stage_of(perm[self.state][None], np.array([hold]))[0] >= goal:
                    options.append((len(text.split()) + self.rng.gumbel(0, 0.5), text))
        self.do(stage, min(options)[1])


def _tidy(text: str) -> str:
    """Join turns of one layer in a row, as hands do: ``U U'`` is nothing, ``U U`` is ``U2``."""
    out: list[Move] = []
    for m in parse_sequence(text):
        if out and out[-1].base == m.base:
            t = (out.pop().turns + m.turns) % 4
            if t:
                out.append(Move(m.base, t))
        else:
            out.append(m)
    return " ".join(str(m) for m in out)


# Seconds: a quick quarter turn, what a double or a whole-cube turn adds, and looking for what
# comes next before each stage. About 60 moves in 16-25 s.
TURN, EXTRA, LOOK = 0.13, 0.07, {"cross": 0.0, "OLL": 0.6, "PLL": 0.7, "AUF": 0.15}


def simulate_solve(rng: np.random.Generator, cross: str = "U") -> SimulatedSolve:
    """A random scramble solved with CFOP. ``cross``: centre colour of the cross (as scanned)."""
    state, n = np.array(HOME), 0
    while n < 30:
        m = Move(FACES[rng.integers(6)], int(rng.integers(1, 4)))
        state, _ = turn(state[None], np.array([0]), np.array([MOVE_INDEX[m]]))
        state, n = state[0], n + 1
    holds = [i for i in range(24) if BOTTOM[i] == FACES.index(cross)]
    hold = int(rng.choice(holds))
    start = to_facelets(state)
    s = _Solver(state, hold, rng, look=int(rng.integers(12)))
    s.cross()
    k = 1
    while (at := int(stage_of(s.state[None], np.array([s.hold]))[0])) < PAIRS[-1]:
        s.pair(f"pair {min(at, 4)}")
        k += 1
        if k > 12:  # stuck, very rare: another scramble
            return simulate_solve(rng, cross)
    if at < OLL_DONE:
        s.last_layer("OLL", OLL_DONE, OLL)
    if int(stage_of(s.state[None], np.array([s.hold]))[0]) < DONE:
        s.last_layer("PLL", DONE, PLL)
    for auf in ("", "U", "U'", "U2"):
        if (sequence_permutation(auf, s.hold)[0][s.state] == HOME).all() and auf:
            s.do("AUF", auf)
            break
    pace, t = float(np.exp(rng.normal(0, 0.15))), float(rng.uniform(0.2, 1.0))
    moves, stages = [], []
    for name, text in s.parts:
        look = LOOK.get(name, 0.75)
        t += pace * look * float(np.exp(rng.normal(-0.1, 0.5)))
        for m in parse_sequence(text):
            length = TURN + EXTRA * (m.turns == 2) + EXTRA * m.is_rotation
            length *= pace * float(np.exp(rng.normal(0, 0.2)))
            moves.append(TimedMove(m, t, t + length))
            t += length + float(rng.exponential(0.04)) * pace
            if rng.random() < 0.08:  # a regrip
                t += float(rng.uniform(0.05, 0.3))
        stages.append((name, len(moves)))
    return SimulatedSolve(start, HOLDS[hold], moves, stages)


# ---- reading mistakes ------------------------------------------------------------------------

# The real reader's mistakes on whole solves (14 solves of 19 December, seq_v4: about a third of
# the moves; drills not trained on: about a fifth). Of the mistakes, 45% a wrong move, 40% a
# missed one, 15% an invented one. Wrong moves are mostly the right layer by another amount (U2
# read for U, R2 for R'), the other way, or the wide turn on the other side (Rw' read as L':
# from above the same motion). Missed moves cluster inside fast triggers (U and R most), and
# whole-cube rotations are mostly missed. Real mistakes also repeat (the same move misread the
# same way every time).
WRONG, MISSED, INVENTED = 0.45, 0.40, 0.15
KINDS = {"amount": 0.45, "direction": 0.15, "twin": 0.15, "layers": 0.10, "other": 0.15}
FAST = 0.1  # seconds: a move this close to a neighbour is inside a run of moves
_TWIN = {"R": "Lw", "L": "Rw", "U": "Dw", "D": "Uw", "F": "Bw", "B": "Fw",
         "Rw": "L", "Lw": "R", "Uw": "D", "Dw": "U", "Fw": "B", "Bw": "F"}  # fmt: skip
_LAYERS = {"R": ("Rw", "x"), "L": ("Lw",), "U": ("Uw", "y"), "D": ("Dw",), "F": ("Fw", "z"),
           "B": ("Bw",), "Rw": ("R", "x"), "Lw": ("L",), "Uw": ("U", "y"), "Dw": ("D",),
           "Fw": ("F",), "Bw": ("B",), "x": ("R", "Rw"), "y": ("U", "Uw"), "z": ("F",)}  # fmt: skip


def _confused(m: Move, rng: np.random.Generator) -> Move:
    """A move the reader takes ``m`` for, of the kinds it really confuses."""
    kind = rng.choice(list(KINDS), p=list(KINDS.values()))
    if kind == "amount":
        if m.turns == 2:
            return Move(m.base, int(rng.choice([1, 3])))
        if rng.random() < 0.8:
            return Move(m.base, 2)
        kind = "direction"
    if kind == "direction" and m.turns != 2:
        return Move(m.base, 4 - m.turns)
    if kind == "twin" and m.base in _TWIN:
        return Move(_TWIN[m.base], m.turns)
    if kind == "layers" and m.base in _LAYERS:
        return Move(str(rng.choice(_LAYERS[m.base])), m.turns)
    while (other := MOVES[int(rng.integers(N_MOVES))]) == m:
        pass
    return other


# Layers the reader hardly sees from above, as on 19 real solves healed on 20 December (their
# healed moves against what was heard): D heard right 2 times in 29, B 0 in 7, whole-cube turns
# about the vertical 0 in 37. ``fake_trace(hidden=HIDDEN)`` misses them this often.
HIDDEN = {"D": 0.9, "B": 0.9, "y": 0.9}


def _fates(moves: list[TimedMove], errors: float, rng: np.random.Generator,
           hidden: dict[str, float] | None = None) -> list[str]:  # fmt: skip
    """What the reader does with each move: "right", "missed" or "wrong" (and, separately, an
    invented move after it). Rotations are mostly missed; other misses come in fast runs.
    ``hidden``: by layer (``Move.base``), the chance it is missed whatever else (``HIDDEN``)."""
    if not moves:
        return []
    fast = np.array([min(m.start - (moves[i - 1].end if i else -9),
                         (moves[i + 1].start if i + 1 < len(moves) else 9) - m.end) < FAST
                     for i, m in enumerate(moves)])  # fmt: skip
    quick = np.array([m.move.base in "UR" and m.move.turns != 2 for m in moves])
    rot = np.array([m.move.is_rotation for m in moves])
    weight = np.where(fast, 2.5, 1.0) * np.where(quick, 1.5, 1.0)
    weight = weight / weight[~rot].mean() if (~rot).any() else weight
    out = []
    for i in range(len(moves)):
        if hidden and moves[i].move.base in hidden and rng.random() < hidden[moves[i].move.base]:
            out.append("missed")
            continue
        if rot[i]:
            out.append("missed" if rng.random() < min(0.9, 2 * errors) else "right")
            continue
        miss = min(0.95, errors * MISSED * weight[i])
        wrong = errors * WRONG
        r = rng.random()
        out.append("missed" if r < miss else ("wrong" if r < miss + wrong else "right"))
    return out


def misread(moves: list[TimedMove], errors: float, rng: np.random.Generator) -> list[TimedMove]:
    """The moves as a reader with this share of mistakes (per true move) would write them."""
    out = []
    for m, fate in zip(moves, _fates(moves, errors, rng), strict=True):
        if fate != "missed":
            out.append(TimedMove(_confused(m.move, rng), m.start, m.end) if fate == "wrong" else m)
        if rng.random() < INVENTED * errors:
            extra = m.move.inverse() if rng.random() < 0.5 else MOVES[int(rng.integers(N_MOVES))]
            out.append(TimedMove(extra, m.end + 0.02, m.end + 0.08))
    return out


def fake_trace(
    moves: list[TimedMove],
    errors: float,
    rng: np.random.Generator,
    view="overhead",
    fps=60.0,
    hidden: dict[str, float] | None = None,
):
    """Per-frame token probabilities like the sequence model's (``analytics.trace``) for these
    true moves, with mistakes of the real kinds (``_fates``): a wrong move often has the true one
    second, a missed move leaves nothing or a little of itself, an invented one is a spike."""
    from mlcube.analytics.trace import SolveTrace
    from mlcube.moves.tokens import N_TOKENS, token_of
    from mlcube.moves.view import SolverView

    view = SolverView(view) if isinstance(view, str) else view
    t0 = moves[0].start - 0.5 if moves else 0.0
    t1 = (max(m.end for m in moves) if moves else 0.0) + 0.5
    times = t0 + np.arange(int((t1 - t0) * fps)) / fps
    probs = np.zeros((len(times), N_TOKENS))
    probs[:, 0] = 1.0

    def spike(t: float, dist: dict[int, float], frames: int) -> None:
        i = int(np.clip(round((t - t0) * fps), 0, len(times) - frames))
        rest = 1 - sum(dist.values())
        for f in range(i, i + frames):
            probs[f] = rng.dirichlet(np.full(N_TOKENS, 0.05)) * rest * 0.1
            probs[f, 0] += rest * 0.9
            for k, p in dist.items():
                probs[f, k] += p
            probs[f] /= probs[f].sum()

    for m, fate in zip(moves, _fates(moves, errors, rng, hidden), strict=True):
        mid, true = (m.start + m.end) / 2, token_of(m.move, view)
        frames = int(rng.integers(2, 5))
        if fate == "missed":
            peak = float(rng.uniform(0.0, 0.05) if rng.random() < 0.5 else rng.uniform(0.05, 0.4))
            spike(mid, {true: peak}, frames)
        elif fate == "wrong":
            wrong, peak = token_of(_confused(m.move, rng), view), float(rng.uniform(0.5, 0.97))
            second = (1 - peak) * rng.uniform(0.2, 0.8) if rng.random() < 0.6 else 0.005
            spike(mid, {wrong: peak, true: second}, frames)
        else:
            peak = float(min(1.0, rng.beta(8, 0.6)))
            spike(mid, {true: peak, token_of(_confused(m.move, rng), view): (1 - peak) * 0.5},
                  frames)  # fmt: skip
        if rng.random() < INVENTED * errors:
            k = token_of(m.move.inverse(), view) if rng.random() < 0.5 else int(rng.integers(1, 55))
            spike(m.end + 0.06, {k: float(rng.uniform(0.5, 0.9))}, int(rng.integers(2, 4)))
    return SolveTrace(times=times, probs=probs.astype(np.float32), models="fake")


STRIP = (45, 46, 47)  # the row of the back face next to the top, as held: what the camera sees


def fake_sightings(
    solve: SimulatedSolve,
    rng: np.random.Generator,
    rate: float = 10.0,
    wrong: float = 0.03,
    strip: bool = False,
    sticky: float = 0.0,
    side: tuple[int, ...] = STRIP,
) -> list[Sighting]:
    """What ``moves.facing`` reports, as on real solves: about 10 a second, whatever the hands
    do. Between moves the top's stickers are right 98% of the time (92% close to a move); in
    mid-turn often nothing, else the face before or after with stickers wrong. The front is
    hidden in almost half (the hold then spread over the four with that top); a few are plainly
    wrong. ``strip``: also the back face's row next to the top (``Sighting.facelets``; ``side``
    for more of it), right 90% of the time when it shows. ``sticky``: chance that a sticker is
    misread the same way, surely, all the time between two moves (as glare or a finger does)."""
    from mlcube.state.cube import apply_move

    stuck: dict[tuple[int, int], int | None] = {}

    def misread(done: int, f: int, c: int) -> int:
        if not sticky:
            return c
        if (done, f) not in stuck:
            stuck[done, f] = int((c + rng.integers(1, 6)) % 6) if rng.random() < sticky else None
        return c if stuck[done, f] is None else stuck[done, f]

    held = [solve.hold.orient(solve.start_state)]
    for m in solve.moves:
        held.append(apply_move(held[-1], m.move))
    starts = np.array([m.start for m in solve.moves])
    ends = np.array([m.end for m in solve.moves])
    t0, t1 = starts[0] - 0.5, ends[-1] + 0.5
    out = []
    for t in np.arange(t0 + rng.uniform(0, 1 / rate), t1, 1 / rate):
        done = int((ends <= t).sum())
        during = done < len(starts) and starts[done] - 0.02 < t
        near = float(min(np.abs(starts - t).min(), np.abs(ends - t).min()))
        if during:
            if rng.random() < 0.5:
                continue
            state, bad = held[done + int(rng.random() < 0.5)], 0.3
        else:
            state, bad = held[done], 0.08 if near < 0.1 else 0.02
        hold = HOLD_INDEX[Hold.of(state)]
        top = [misread(done, f, FACES.index(c)) for f, c in enumerate(state[:9])]
        if rng.random() < wrong:
            hold, top = int(rng.integers(24)), list(rng.integers(0, 6, 9))
        sure = float(rng.uniform(0.85, 0.98))
        hold_p = np.full(24, (1 - sure) / 23)
        if rng.random() < 0.45:  # the front is not seen: any of the four with this top
            same = [i for i, h in enumerate(HOLDS) if h.up == HOLDS[hold].up]
            hold_p = np.full(24, (1 - sure) / 20)
            hold_p[same] = sure / 4
        else:
            hold_p[hold] = sure
        up = np.full((9, 6), 0.02 / 5)
        for f, c in enumerate(top):
            up[f, c if rng.random() > bad else int(rng.integers(6))] = 0.98
        every = None
        if strip and rng.random() < 0.5:
            every = np.full((54, 6), np.nan)
            every[:9] = np.log(up)
            for f in side:
                c = misread(done, f, FACES.index(state[f]))
                row = np.full(6, 0.1 / 5)
                row[c if rng.random() > 0.1 else int(rng.integers(6))] = 0.9
                every[f] = np.log(row)
        out.append(Sighting(float(t), np.log(hold_p), np.log(up), every))
    return out
