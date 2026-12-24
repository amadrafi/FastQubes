#!/bin/bash
# Does the engine in the app run, with nothing of this Mac's own Python or settings?
#
#   packaging/macos/check_engine.sh dist/FastQubes.app
set -euo pipefail
resources=$(cd "$1/Contents/Resources" && pwd)
python=$resources/engine/bin/python3
cd /
env -i HOME="$HOME" PATH=/usr/bin:/bin FASTQUBES_MODELS="$resources/models" "$python" -I -B -c "
import coremltools, kociemba
from mlcube import _heal, fast
from mlcube.moves import offline
from mlcube.ui.healer import approved_sequence
from mlcube.web.main import DEFAULT_MODEL, DEFAULT_TURN, MODELS
for path in (DEFAULT_MODEL, DEFAULT_TURN, offline.DETECTOR, offline.TURN_MODEL, offline.SEQUENCE_MODEL):
    assert path.exists() and path.is_relative_to(MODELS), path
assert approved_sequence(MODELS).suffix == '.npz'
from mlcube.web.paths import CHECKOUT, WEB
assert fast.heal() is _heal and not CHECKOUT and (WEB / 'index.html').is_file()
assert kociemba.solve('DRLUUBFBRBLURRLRUBLRDDFDLFUFUFFDBRDUBRUFLLFDDBFLUBLRBD')"
env -i HOME="$HOME" PATH=/usr/bin:/bin "$python" -I -B -m mlcube.web.main --help > /dev/null
