# Releasing the Mac app for Homebrew

People install it with `brew install amadrafi/tap/fastqubes`: a cask in the separate repository
`amadrafi/homebrew-tap`, pointing at the finished app on this repository's release. Homebrew puts it
into `/Applications`, replaces it on `brew upgrade` and removes it on `brew uninstall`; solves stay.

The app is not notarized (that takes a paid Apple Developer account), and Homebrew marks what a cask
fetches as from the internet, so macOS would refuse to open it. The cask takes that mark off, for
this app only, after Homebrew has checked its SHA-256. The release signs and notarizes the app, and
leaves that step out of the cask, once it has the certificate: `packaging/macos/SIGNING.md`.

For each release, with `0.2.0` as the example:

1. Set `version` in `pyproject.toml`, commit, push.
2. `python scripts/package_models.py --version 2` makes `dist/fastqubes-models-2.zip`. The models
   are not in git, so the release carries them. Changed models get a new number.
3. `gh release create v0.2.0 dist/fastqubes-models-2.zip --title "FastQubes 0.2.0"`
4. `gh workflow run release.yml -f version=0.2.0 -f models=2` builds the app on a clean Mac, installs
   and tests it (`.github/workflows/release.yml`), and attaches it and `fastqubes.rb`. The
   app alone is attached as `FastQubes.tar.xz` too: the landing page downloads that name from the
   latest release.
5. Copy that `fastqubes.rb` to `Casks/fastqubes.rb` in `homebrew-tap`, commit, push.

At first it was a formula. People who have that one are told by `brew update` what to run
(`tap_migrations.json` in the tap); Homebrew does not switch them by itself, as they have not trusted
the cask. In short: `brew uninstall --formula fastqubes`, then `brew install amadrafi/tap/fastqubes`.
