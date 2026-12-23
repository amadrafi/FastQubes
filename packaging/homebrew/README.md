# Releasing the timer for Homebrew

People install it with `brew install amadrafi/tap/fastqubes`: a formula in the separate repository
`amadrafi/homebrew-tap`, pointing at a prebuilt package (a "bottle") on this repository's release.
Without a bottle Homebrew builds on the person's Mac, and refuses when Apple's Command Line Tools
are not the newest.

Once: make the public repository `amadrafi/homebrew-tap` with an empty `Formula/` folder.

For each release, with `0.1.0` as the example:

1. Set `version` in `pyproject.toml`, commit, push.
2. `python scripts/package_models.py --version 1` makes `dist/fastqubes-models-1.zip`. The models
   are not in git, so the release carries them. Changed models get a new number.
3. `gh release create v0.1.0 dist/fastqubes-models-1.zip --title "FastQubes 0.1.0"`
4. `gh workflow run release.yml -f version=0.1.0 -f models=1` builds and tests the bottle on a clean
   Mac (`.github/workflows/release.yml`), and attaches it and `fastqubes.rb` to the release.
5. Copy that `fastqubes.rb` to `Formula/fastqubes.rb` in `homebrew-tap`, commit, push.

`make_formula.py` writes the formula: every dependency with its own URL and SHA-256. The versions
are the `app` extra in `pyproject.toml`. `--local` points it at files here, to try one unreleased.
