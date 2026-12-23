#!/bin/bash
# Builds the Mac app, complete and on its own: dist/FastQubes.app, and dist/FastQubes-<version>.tar.xz
# for Homebrew. Needs uv, npm, Rust and Xcode's command line tools; run it in a checkout.
#
#   packaging/macos/build_app.sh [models.zip]     # scripts/package_models.py's zip; made when left out
#
# The app: the window (native/app), and in Resources the engine: a Python of its own
# (python-build-standalone, which runs from any folder) with this package, the page, the Rust part
# of healing and the pinned packages, and the models. After a change of the `app` extra in
# pyproject.toml, pin again:
#
#   uv pip compile pyproject.toml --extra app --python-version 3.12 --python-platform \
#     aarch64-apple-darwin --generate-hashes -o packaging/macos/requirements.txt
set -euo pipefail
cd "$(dirname "$0")/../.."
export MACOSX_DEPLOYMENT_TARGET=15.0
PYTHON=3.12.11
version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)
work=$PWD/build/app
app=$PWD/dist/FastQubes.app
rm -rf "$work" "$app"
mkdir -p "$work" dist "$app/Contents/MacOS" "$app/Contents/Resources"
resources=$app/Contents/Resources

echo "== The page"
(cd web && npm ci --no-fund --no-audit && npm run build)

echo "== The window"
cargo build --release --locked --manifest-path native/app/Cargo.toml
cp native/app/target/release/FastQubes "$app/Contents/MacOS/"
cp native/app/icons/icon.icns "$resources/"
sed "s/VERSION/$version/" packaging/macos/Info.plist > "$app/Contents/Info.plist"

echo "== Python"
uv python install --no-bin --install-dir "$work/python" "$PYTHON"
engine=$resources/engine
cp -R "$work/python/cpython-$PYTHON-macos-aarch64-none" "$engine"
python=$engine/bin/python3
packages=$engine/lib/python3.12/site-packages
rm -rf "$packages"/* "$engine"/lib/python3.12/EXTERNALLY-MANAGED
uv pip install --python "$python" --python-platform aarch64-apple-darwin --require-hashes --no-deps -r packaging/macos/requirements.txt
uv build --wheel --python 3.12 -o "$work/wheel" .
uv pip install --python "$python" --no-deps "$work"/wheel/mlcube-*.whl

echo "== Healing and the voice"
PYO3_PYTHON=$python bash native/heal/build.sh
cp src/mlcube/_heal.abi3.so "$packages/mlcube/"
swiftc -O src/mlcube/web/say.swift -o "$packages/mlcube/web/say"

echo "== The models"
if [ $# -gt 0 ]; then models=$1; else
  .venv/bin/python scripts/package_models.py --version local --out "$work"
  models=$work/fastqubes-models-local.zip
fi
mkdir "$resources/models"
unzip -q "$models" -d "$resources/models"

echo "== Out with what the timer never uses"
lib=$engine/lib/python3.12
rm -rf "$engine"/{include,share} "$lib"/{idlelib,tkinter,turtledemo,lib2to3,ensurepip,test,config-3.12-darwin} \
  "$lib"/turtle.py "$engine"/lib/{tcl*,tk*,itcl*,thread*,pkgconfig,libtcl*,libtk*} "$lib"/lib-dynload/_tkinter* \
  "$packages"/{pip,pip-*,bin}
# Not numpy's tests: numpy.testing, which scipy loads, reads a file there.
find "$packages"/{sympy,scipy,coremltools,mpmath} -type d \( -name tests -o -name test \) -prune -exec rm -rf {} +
find "$engine" -name __pycache__ -prune -exec rm -rf {} +
find "$engine/bin" -type f ! -name 'python3.12' -delete
find "$engine/bin" -type l ! -name 'python3' -delete
# Compiled now, checked never: nothing may be written into a signed app.
"$python" -I -m compileall -q -j 0 --invalidation-mode unchecked-hash "$lib" > "$work/compile.log" || true

echo "== Does the engine run?"
(cd / && env -i HOME="$HOME" PATH=/usr/bin:/bin FASTQUBES_MODELS="$resources/models" "$python" -I -B -c "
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
assert kociemba.solve('DRLUUBFBRBLURRLRUBLRDDFDLFUFUFFDBRDUBRUFLLFDDBFLUBLRBD')" &&
  env -i HOME="$HOME" PATH=/usr/bin:/bin "$python" -I -B -m mlcube.web.main --help > /dev/null)

cp LICENSE "$resources/"
echo "== Signed for this Mac's rules, without a paid certificate"
codesign --force --sign - "$app"
codesign --verify --strict "$app"
du -sh "$app"

echo "== The archive"
# Two things in it: of an archive with one folder, Homebrew keeps only what is inside.
mkdir "$work/archive"
cp -c -R "$app" "$work/archive/" && cp LICENSE "$work/archive/"
tar -C "$work/archive" --options xz:threads=0 -cJf "dist/FastQubes-$version.tar.xz" FastQubes.app LICENSE
ls -lh "dist/FastQubes-$version.tar.xz"
rm -rf "$work/archive" # a second FastQubes.app would turn up in Spotlight
