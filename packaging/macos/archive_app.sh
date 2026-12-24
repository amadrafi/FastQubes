#!/bin/bash
# Packs dist/FastQubes.app as it is now into dist/FastQubes-<version>.tar.xz for Homebrew.
set -euo pipefail
cd "$(dirname "$0")/../.."
version=$(sed -n 's/^version = "\(.*\)"/\1/p' pyproject.toml | head -1)
work=$PWD/build/app
app=$PWD/dist/FastQubes.app

echo "== The archive"
# Two things in it: of an archive with one folder, Homebrew keeps only what is inside.
rm -rf "$work/archive"
mkdir -p "$work/archive"
cp -c -R "$app" "$work/archive/" && cp LICENSE "$work/archive/"
tar -C "$work/archive" --options xz:threads=0 -cJf "dist/FastQubes-$version.tar.xz" FastQubes.app LICENSE
ls -lh "dist/FastQubes-$version.tar.xz"
rm -rf "$work/archive" # a second FastQubes.app would turn up in Spotlight
