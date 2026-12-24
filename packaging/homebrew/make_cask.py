"""Writes the Homebrew cask of a release: ``brew install amadrafi/tap/fastqubes``.

    python packaging/homebrew/make_cask.py --version 0.2.0 --app dist/FastQubes-0.2.0.tar.xz \\
        --out ../homebrew-tap/Casks/fastqubes.rb

``--app`` is what ``packaging/macos/build_app.sh`` made and the release carries: its hash goes in.
A cask is how Homebrew installs apps: into /Applications, replaced by an upgrade, removed by an
uninstall. ``--name`` gives it another name, to try it beside the real one. ``--notarized`` is for
an app that went through ``packaging/macos/sign_app.sh``: the cask then leaves macOS's mark on it.
"""

import argparse
import hashlib
from pathlib import Path

GITHUB = "https://github.com/amadrafi/FastQubes"

TEMPLATE = """\
# Made by packaging/homebrew/make_cask.py in {github}: change it there.
cask "{name}" do
  version "{version}"
  sha256 "{sha}"

  url "{github}/releases/download/v#{{version}}/FastQubes-#{{version}}.tar.xz"
  name "FastQubes"
  desc "Speedcubing timer that reads your solves with a webcam"
  homepage "{github}"

  depends_on arch: :arm64
  depends_on macos: :sequoia

  app "FastQubes.app"
  # Opens the app; with arguments it runs the engine itself (fastqubes --help).
  command_wrapper "{name}", content: <<~SH
    #!/bin/bash
    app="#{{appdir}}/FastQubes.app"
    [ $# -eq 0 ] && exec /usr/bin/open "$app"
    export FASTQUBES_MODELS="$app/Contents/Resources/models"
    exec "$app/Contents/Resources/engine/bin/python3" -I -B -m mlcube.web.main "$@"
  SH

{unmark}  uninstall quit: "dev.amadrafi.fastqubes"

  zap trash: [
    "~/Library/Application Support/dev.amadrafi.fastqubes",
    "~/Library/Caches/dev.amadrafi.fastqubes",
    "~/Library/Logs/FastQubes",
    "~/Library/WebKit/dev.amadrafi.fastqubes",
  ]

  caveats <<~EOS
    FastQubes is in your Applications folder. macOS asks once for the camera.

    Your solves and their videos stay when you uninstall it. They are kept in:
      ~/Library/Application Support/FastQubes
  EOS
end
"""

# Left out for a notarized app, which macOS opens as it is.
UNMARK = """\
  # The app has no paid Apple certificate, so macOS would refuse to open it while it is marked as
  # from the internet. Homebrew has checked that it is the released file (sha256 above).
  postflight_steps do
    run "/usr/bin/xattr", args:           ["-dr", "com.apple.quarantine", "{{appdir}}/FastQubes.app"],
                          writable_paths: ["FastQubes.app"], writable_base: :appdir
  end

"""  # noqa: E501 (Homebrew's own style lines the arguments up)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--app", type=Path, required=True, help="FastQubes-<version>.tar.xz")
    parser.add_argument("--name", default="fastqubes", help="of the cask and its command")
    parser.add_argument("--notarized", action="store_true", help="the app is notarized by Apple")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        TEMPLATE.format(
            github=GITHUB,
            name=args.name,
            version=args.version,
            unmark="" if args.notarized else UNMARK,
            sha=hashlib.sha256(args.app.read_bytes()).hexdigest(),
        )
    )
    print(args.out)


if __name__ == "__main__":
    main()
