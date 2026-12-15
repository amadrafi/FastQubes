"""Named algorithms used for synthetic solves and prompted drills.

No wide moves: a wide turn moves two layers against one, which a single-layer turn label
(``mlcube.moves.turns``) cannot express. Every drill has a small order (applying it 2-6 times
returns to the start), so a drill whose reps are a multiple of it must end where it started.
"""

from __future__ import annotations

# Common speedcubing patterns. PLLs include the AUF that makes them order 2 or 3.
ALGORITHMS = {
    "sexy": "R U R' U'",
    "sledge": "R' F R F'",
    "sune": "R U R' U R U2 R'",
    "antisune": "R U2 R' U' R U' R'",
    "oll_t": "R U R' U' R' F R F'",
    "oll_f": "F R U R' U' F'",
    "tperm": "R U R' U' R' F R2 U' R' U' R U R' F'",
    "jperm": "R U R' F' R U R' U' R' F R2 U' R' U'",
    "yperm": "F R U' R' U' R U R' F' R U R' U' R' F R F'",
    "aperm": "x R' U R' D2 R U' R' D2 R2 x'",
    "hperm": "M2 U M2 U2 M2 U M2",
    "uaperm": "M2 U M U2 M' U M2",
    "zperm": "M2 U M2 U M' U2 M2 U2 M'",
    # F2L-like inserts and pairings.
    "insert_r": "R U R'",
    "insert_r_back": "U R U' R'",
    "insert_l": "L' U' L",
    "insert_l_back": "U' L' U L",
    "insert_f": "U' F' U F",
    "f2l_split": "R U' R' U R U' R'",
    "f2l_long": "R U2 R' U' R U R'",
    "f2l_pair": "U R U' R' U' F' U F",
    "f2l_back": "y' U' L' U L",
}

# What the drill recorder offers, in menu order. Names are used in file names.
DRILLS = {
    **{f: f for f in "RUFLDB"},
    **{f + "p": f + "'" for f in "RUFLDB"},
    "R2": "R2",
    "U2": "U2",
    "Mp": "M'",
    "sexy": ALGORITHMS["sexy"],
    "sledge": ALGORITHMS["sledge"],
    "sune": ALGORITHMS["sune"],
    "antisune": ALGORITHMS["antisune"],
    "tperm": ALGORITHMS["tperm"],
    "jperm": ALGORITHMS["jperm"],
    "hperm": ALGORITHMS["hperm"],
    "uaperm": ALGORITHMS["uaperm"],
    "y": "y",
    "x": "x",
}

# Where the camera is relative to the solver. facing: webcam on the monitor looking at the
# solver (sees the cube's B and U faces); behind: over the shoulder (F and U); top_down: above.
VIEWS = ("facing", "behind", "top_down")
