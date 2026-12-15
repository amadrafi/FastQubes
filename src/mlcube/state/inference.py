"""Turn noisy / partly unseen sticker colours into the most
likely LEGAL cube state, using the fact that a cube is 8 corners + 12 edges
with fixed colour sets, fixed chirality, and three invariants:
  * corner twists sum to 0 (mod 3)
  * edge flips sum to 0 (mod 2)
  * corner permutation parity == edge permutation parity

Facelet layout and piece tables follow Kociemba (URFDLB, 54 chars), so the
output plugs straight into `kociemba.solve()`.
"""

from itertools import combinations

import numpy as np
from scipy.optimize import linear_sum_assignment

from mlcube.state.cube import FACES, facelet_name

__all__ = ["infer_state", "legal_state", "facelet_name"]

U, R, F, D, L, B = range(6)
CENTRES = [4, 13, 22, 31, 40, 49]
CORNER_FACELETS = [
    [8, 9, 20],
    [6, 18, 38],
    [0, 36, 47],
    [2, 45, 11],
    [29, 26, 15],
    [27, 44, 24],
    [33, 53, 42],
    [35, 17, 51],
]
CORNER_COLORS = [
    [U, R, F],
    [U, F, L],
    [U, L, B],
    [U, B, R],
    [D, F, R],
    [D, L, F],
    [D, B, L],
    [D, R, B],
]
EDGE_FACELETS = [
    [5, 10],
    [7, 19],
    [3, 37],
    [1, 46],
    [32, 16],
    [28, 25],
    [30, 43],
    [34, 52],
    [23, 12],
    [21, 41],
    [50, 39],
    [48, 14],
]
EDGE_COLORS = [
    [U, R],
    [U, F],
    [U, L],
    [U, B],
    [D, R],
    [D, F],
    [D, L],
    [D, B],
    [F, R],
    [F, L],
    [B, L],
    [B, R],
]


# ---------------- colour model ----------------
def estimate_refs(lab, seen, iters=10):
    """Reference colour per face. Seeds from seen centres; a face whose centre
    was not seen is seeded from the point farthest from the known colours.
    Refined with k-means over all seen stickers (more robust than 1 centre)."""
    pts = lab[seen]
    refs = np.full((6, 3), np.nan)
    for f in range(6):
        if seen[CENTRES[f]]:
            refs[f] = lab[CENTRES[f]]
    for f in range(6):
        if np.isnan(refs[f, 0]):
            known = refs[~np.isnan(refs[:, 0])]
            d = np.linalg.norm(pts[:, None] - known[None], axis=2).min(1)
            refs[f] = pts[np.argmax(d)]
    for _ in range(iters):
        lbl = np.linalg.norm(pts[:, None] - refs[None], axis=2).argmin(1)
        for f in range(6):
            if (lbl == f).any():
                refs[f] = pts[lbl == f].mean(0)
    lbl = np.linalg.norm(pts[:, None] - refs[None], axis=2).argmin(1)
    sigma = max(4.0, np.sqrt(((pts - refs[lbl]) ** 2).sum(1).mean()))
    return refs, sigma


def colour_logp(lab, seen, refs, sigma, outlier=0.03, confusable=0.2):
    """log P(sticker's true colour is c).
    1. Gaussian likelihood of the reading under each reference colour.
    2. Confusion model: a reading of colour a is truly its nearest-neighbour
       colour (red<->orange, white<->yellow under your lighting) with prob
       `confusable`, and anything else with a small `outlier` prob. This makes
       'it was actually orange' a cheap explanation, 'it was actually blue' an
       expensive one – which breaks ties when constraints force a correction.
    Unseen stickers get a uniform distribution."""
    d2 = ((lab[:, None] - refs[None]) ** 2).sum(2)
    g = np.exp(-(d2 - d2.min(1, keepdims=True)) / (2 * sigma**2))
    g /= g.sum(1, keepdims=True)

    rd = np.linalg.norm(refs[:, None] - refs[None], axis=2)
    np.fill_diagonal(rd, np.inf)
    C = np.full((6, 6), outlier / 4)  # C[read, true]
    for a in range(6):
        C[a, a] = 1 - confusable - outlier
        C[a, rd[a].argmin()] += confusable
    C /= C.sum(1, keepdims=True)
    lp = np.log(g @ C)
    lp[~seen] = np.log(1 / 6)
    return lp


# ---------------- piece scoring ----------------
def _scores(lp, facelets, colours, n_ori):
    """S[slot, piece, ori] = sum_k lp[fl[(ori + k) % n], cols[k]] (vectorised over slots and
    pieces; same additions in the same order as the plain loop)."""
    fl, cols = np.asarray(facelets), np.asarray(colours)
    S = np.zeros((len(fl), len(cols), n_ori))
    for o in range(n_ori):
        for k in range(n_ori):
            S[:, :, o] += lp[fl[:, (o + k) % n_ori]][:, cols[:, k]]
    return S


def _parity(perm):
    perm, seen, par = list(perm), set(), 0
    for i in range(len(perm)):
        if i in seen:
            continue
        j, length = i, 0
        while j not in seen:
            seen.add(j)
            j = perm[j]
            length += 1
        par ^= (length - 1) & 1
    return par


def _assign(S):
    best = S.max(2)
    rows, cols = linear_sum_assignment(-best)
    perm = cols.copy()
    ori = S[rows, cols].argmax(1)
    return perm, ori


def _best_swap(S, perm, ori):
    """Cheapest single swap of two pieces (flips permutation parity)."""
    best = (-np.inf, None)
    for i, j in combinations(range(len(perm)), 2):
        gain = (
            S[i, perm[j]].max()
            + S[j, perm[i]].max()
            - S[i, perm[i], ori[i]]
            - S[j, perm[j], ori[j]]
        )
        if gain > best[0]:
            best = (gain, (i, j))
    i, j = best[1]
    perm, ori = perm.copy(), ori.copy()
    perm[i], perm[j] = perm[j], perm[i]
    ori[i], ori[j] = S[i, perm[i]].argmax(), S[j, perm[j]].argmax()
    return perm, ori, best[0]


def _fix_orientation(S, perm, ori, mod):
    """Cheapest change of 1 or 2 piece orientations so the sum is 0 (mod)."""
    need = (-ori.sum()) % mod
    if need == 0:
        return ori
    n = len(perm)

    def cur(i, o):
        return S[i, perm[i], o]

    best = (-np.inf, None)
    for i in range(n):  # single-piece fix
        o = (ori[i] + need) % mod
        g = cur(i, o) - cur(i, ori[i])
        if g > best[0]:
            best = (g, [(i, o)])
    if mod == 3:  # two-corner fix
        for i, j in combinations(range(n), 2):
            for d1 in (1, 2):
                d2 = (need - d1) % 3
                if d2 == 0:
                    continue
                oi, oj = (ori[i] + d1) % 3, (ori[j] + d2) % 3
                g = cur(i, oi) + cur(j, oj) - cur(i, ori[i]) - cur(j, ori[j])
                if g > best[0]:
                    best = (g, [(i, oi), (j, oj)])
    ori = ori.copy()
    for i, o in best[1]:
        ori[i] = o
    return ori


# ---------------- main entry ----------------
def infer_state(lab, seen):
    """
    lab  : (54, 3) LAB colour per facelet (URFDLB order; anything for unseen)
    seen : (54,) bool – False for occluded / glare / skipped stickers
    returns dict with the legal state string, raw per-sticker guesses,
    which stickers were corrected, and which were filled in from constraints.
    """
    lab, seen = np.asarray(lab, float), np.asarray(seen, bool)
    refs, sigma = estimate_refs(lab, seen)
    return legal_state(colour_logp(lab, seen, refs, sigma), seen)


def legal_state(lp, seen):
    """The second half of ``infer_state``, from colour log-probabilities ``lp`` (54, 6) as
    ``colour_logp`` gives them. Lets callers that try many arrangements of the same stickers
    (``mlcube.state.accumulator``) build the colour model once. Same output as ``infer_state``.
    """
    seen = np.asarray(seen, bool)
    Sc = _scores(lp, CORNER_FACELETS, CORNER_COLORS, 3)
    Se = _scores(lp, EDGE_FACELETS, EDGE_COLORS, 2)
    cp, co = _assign(Sc)
    ep, eo = _assign(Se)

    if _parity(cp) != _parity(ep):  # fix permutation parity
        cp2, co2, gc = _best_swap(Sc, cp, co)
        ep2, eo2, ge = _best_swap(Se, ep, eo)
        if gc >= ge:
            cp, co = cp2, co2
        else:
            ep, eo = ep2, eo2
    co = _fix_orientation(Sc, cp, co, 3)
    eo = _fix_orientation(Se, ep, eo, 2)

    state = np.zeros(54, int)
    for f in range(6):
        state[CENTRES[f]] = f
    for s, fl in enumerate(CORNER_FACELETS):
        for k in range(3):
            state[fl[(co[s] + k) % 3]] = CORNER_COLORS[cp[s]][k]
    for s, fl in enumerate(EDGE_FACELETS):
        for k in range(2):
            state[fl[(eo[s] + k) % 2]] = EDGE_COLORS[ep[s]][k]

    raw = lp.argmax(1)
    top2 = np.sort(lp, 1)[:, -2:]
    low_margin = (top2[:, 1] - top2[:, 0]) < np.log(3)
    corrected = [i for i in range(54) if seen[i] and raw[i] != state[i]]
    return {
        # stickers worth a second look: overridden by constraints, or near-ties
        "uncertain": sorted(set(corrected) | {i for i in range(54) if seen[i] and low_margin[i]}),
        "state": "".join(FACES[c] for c in state),
        "raw": "".join(FACES[c] if s else "?" for c, s in zip(raw, seen, strict=True)),
        "corrected": [i for i in range(54) if seen[i] and raw[i] != state[i]],
        "filled": [i for i in range(54) if not seen[i]],
        "log_likelihood": float(lp[np.arange(54), state].sum()),
    }
