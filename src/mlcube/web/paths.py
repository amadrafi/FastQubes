"""Where the timer app keeps its things. In a checkout: beside the code (``web/``, ``models/``,
``runs/solves/``). Installed (the ``fastqubes`` command): the page inside the package, the models
where the installer put them (``FASTQUBES_MODELS``, set by ``packaging/homebrew/fastqubes.rb``)
and the solves in ``~/Library/Application Support/FastQubes``."""

from __future__ import annotations

import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
CHECKOUT = (REPO / "pyproject.toml").is_file() and (REPO / "web" / "index.html").is_file()
SUPPORT = Path.home() / "Library" / "Application Support" / "FastQubes"

WEB = REPO / "web" if CHECKOUT else Path(__file__).with_name("page")
MODELS = Path(
    os.environ.get("FASTQUBES_MODELS") or (REPO / "models" if CHECKOUT else SUPPORT / "models")
)
SOLVES = REPO / "runs" / "solves" if CHECKOUT else SUPPORT / "solves"
