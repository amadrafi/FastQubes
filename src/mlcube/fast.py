"""The Rust part of healing (``native/heal``, built by its ``build.sh``), when it is there.

``heal()`` gives the module ``mlcube._heal`` ready to use, or None: then ``moves.heal`` and
``data.cfop`` do the same work with numpy, with the same answers, several times slower.
``MLCUBE_HEAL=python`` asks for that (the tests compare the two). ``MLCUBE_HEAL_THREADS`` sets how
many threads it works with; by default two performance cores are left for the camera.
"""

from __future__ import annotations

import os
import subprocess
from contextlib import contextmanager
from functools import cache


def performance_cores() -> int:
    """The Mac's fast cores (all cores elsewhere)."""
    try:
        got = subprocess.run(["/usr/sbin/sysctl", "-n", "hw.perflevel0.physicalcpu"],
                             capture_output=True, text=True, timeout=5)  # fmt: skip
        return int(got.stdout)
    except (OSError, ValueError, subprocess.SubprocessError):
        return os.cpu_count() or 1


@cache
def _module():
    try:
        from mlcube import _heal
    except ImportError:
        return None
    from mlcube.data import cfop

    _heal.setup(*cfop.fast_tables())
    threads = int(os.environ.get("MLCUBE_HEAL_THREADS") or 0)
    _heal.set_threads(threads or max(performance_cores() - 2, 1))
    return _heal


_on = os.environ.get("MLCUBE_HEAL", "").lower() != "python"


def heal():
    return _module() if _on else None


@contextmanager
def python_only():
    """Without the Rust part, for comparing."""
    global _on
    before, _on = _on, False
    try:
        yield
    finally:
        _on = before
