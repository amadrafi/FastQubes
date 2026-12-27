"""The moments of a healed solve that a person can check against its video, and what they said.

Healing lists the stretches whose moves could also have been others
(``healing["verification"]["unsure"]``, capture times). Short ones make a question: "is this what
you did?", asked with the video beside it. Long ones do not; how much of the solve they cover is
said instead. The answers are saved as ``healing["marks"]``: they are about these moves, so another
healing starts without them.
"""

from __future__ import annotations

from mlcube.analytics.solve import SolveRecord

MOVES, SECONDS = 4, 3.0  # the longest stretch that is asked about
MARKS = ("right", "wrong")
SAME = 0.005  # seconds: times go through JSON rounded


def doubts(record: SolveRecord, t0: float) -> dict | None:
    """``{"moments": [{"start", "end", "first", "last", "mark"}], "wide": share}``: times from
    ``t0``, ``first`` to ``last`` the moves (indices of the best moves), ``mark`` "right",
    "wrong" or None; ``wide``: the share of the moves that are in longer stretches. None for a
    solve whose moves are not healed ones."""
    info = record.healing or {}
    spans = (info.get("verification") or {}).get("unsure")
    if record.healed is None or spans is None:
        return None
    moves = record.healed
    said = {round(m["start"], 3): m["mark"] for m in info.get("marks") or []}
    moments, wide = [], 0
    for a, b in spans:
        inside = [i for i, m in enumerate(moves) if a - SAME <= m.start <= b + SAME]
        if not inside:
            continue  # what may be missing there cannot be shown
        if len(inside) > MOVES or b - a > SECONDS:
            wide += len(inside)
            continue
        moments.append(
            {"start": round(a - t0, 3), "end": round(b - t0, 3), "first": inside[0],
             "last": inside[-1], "mark": said.get(round(a, 3))}
        )  # fmt: skip
    return {"moments": moments, "wide": round(wide / max(len(moves), 1), 3)}


def mark(record: SolveRecord, t0: float, start: float, said: str) -> None:
    """Save what the person said of the moment that starts at ``start`` (as ``doubts`` gives it):
    "right", "wrong", or "" to take it back. ValueError when there is no such moment."""
    if said not in ("", *MARKS):
        raise ValueError(f"mark must be one of {('', *MARKS)}")
    found = doubts(record, t0)
    if not any(abs(m["start"] - start) <= SAME for m in (found or {"moments": []})["moments"]):
        raise ValueError("no such moment: the solve may have been reconstructed again")
    spans = record.healing["verification"]["unsure"]
    a, b = min(spans, key=lambda s: abs(s[0] - t0 - start))
    marks = [m for m in record.healing.get("marks") or [] if abs(m["start"] - a) > SAME]
    if said:
        marks.append({"start": a, "end": b, "mark": said})
    record.healing = {**record.healing, "marks": sorted(marks, key=lambda m: m["start"])}
