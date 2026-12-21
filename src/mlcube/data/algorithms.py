"""Named algorithms used for synthetic solves and prompted drills.

``ALGORITHMS`` has no wide moves: a wide turn moves two layers against one, which a
single-layer turn label (``mlcube.moves.turns``) cannot express. The drills do have them.
Every drill has a small order (applying it 2-6 times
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
    # Wide moves, S and whole-cube rotations. The real algorithms first, then single moves
    # (pause between those: two quick Rw look like one Rw2).
    "fat_sexy": "Rw U Rw' U'",
    "fat_sune": "Rw U R' U R U2 Rw'",
    "fat_antisune": "Rw U2 R' U' R U' Rw'",
    "fat_left": "Lw' U' L U' L' U2 Lw",
    "oll_line": "Fw R U R' U' Fw'",
    "oll_h": "R U R' U' M' U R U' Rw'",
    "uw_comm": "R Uw R' Uw'",
    "s_comm": "S R2 S' R2",
    "s_u": "S U2 S' U2",
    "x_sexy": "x R U R' U' x'",
    "z_insert": "R U R' z U' R U z'",
    "z_x": "z x",
    "y_z": "y z",
    **{f + "w": f + "w" for f in "RLUF"},
    **{f + "wp": f + "w'" for f in "RLUF"},
    "S": "S",
    "Sp": "S'",
    "z": "z",
    "zp": "z'",
    "xp": "x'",
    "yp": "y'",
}

# Where the camera is relative to the solver. facing: webcam on the monitor looking at the
# solver (sees the cube's B and U faces); behind: over the shoulder (F and U); top_down: above,
# solver at the bottom of the image; overhead: above, solver at the top (``moves/view.py``).
VIEWS = ("overhead", "facing", "behind", "top_down")
