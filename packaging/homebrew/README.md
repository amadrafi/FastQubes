# Releasing the Mac app for Homebrew

People install it with `brew install amadrafi/tap/fastqubes` and open it with `fastqubes`: a formula
in the separate repository `amadrafi/homebrew-tap`, pointing at a prebuilt package (a "bottle") on
this repository's release. The bottle holds the finished app as one closed archive. The `fastqubes`
command puts it into `~/Applications`, where Homebrew itself may not write, and does so again after
an upgrade. No Apple certificate is needed: what Homebrew fetches for a formula does not get the
mark that makes macOS refuse apps from the internet. Without a bottle Homebrew would call it a
build, and refuse when Apple's Command Line Tools are not the newest.

For each release, with `0.2.0` as the example:

1. Set `version` in `pyproject.toml`, commit, push.
2. `python scripts/package_models.py --version 2` makes `dist/fastqubes-models-2.zip`. The models
   are not in git, so the release carries them. Changed models get a new number.
3. `gh release create v0.2.0 dist/fastqubes-models-2.zip --title "FastQubes 0.2.0"`
4. `gh workflow run release.yml -f version=0.2.0 -f models=2` builds the app and the bottle on a clean
   Mac (`.github/workflows/release.yml`), tests them, and attaches them and `fastqubes.rb`.
5. Copy that `fastqubes.rb` to `Formula/fastqubes.rb` in `homebrew-tap`, commit, push.

To try it all here first: `packaging/macos/build_app.sh`, then `make_formula.py --local`.
