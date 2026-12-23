#!/bin/sh
# Builds the Rust part of healing and puts it where Python finds it: src/mlcube/_heal.abi3.so
# (git-ignored). Without it healing runs on numpy, with the same answers, several times slower.
set -eu
here=$(cd "$(dirname "$0")" && pwd)
export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-15.0}"
export RUSTFLAGS="${RUSTFLAGS:--C target-cpu=apple-m1}"
export PYO3_PYTHON="${PYO3_PYTHON:-$here/../../.venv/bin/python}"
cargo build --release --locked --manifest-path "$here/Cargo.toml"
out="$here/../../src/mlcube/_heal.abi3.so"
cp "$here/target/release/lib_heal.dylib" "$out.part"
mv -f "$out.part" "$out" # a new file: macOS remembers the signature of one it has loaded
echo "built $out"
