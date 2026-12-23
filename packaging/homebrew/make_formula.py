"""Writes the Homebrew formula of a release: ``brew install amadrafi/tap/fastqubes``.

    python packaging/homebrew/make_formula.py --version 0.2.0 \\
        --app dist/FastQubes-0.2.0.tar.xz --out ../homebrew-tap/Formula/fastqubes.rb

``--app`` is what ``packaging/macos/build_app.sh`` made and the release carries: its hash goes in.
The formula keeps the archive closed: unpacked, Homebrew would rewrite the library names inside the
app's packages, which some have no room for and which would break its signature. The ``fastqubes``
command (``fastqubes.sh``) unpacks it into ~/Applications. ``--local`` writes a ``file://`` URL to
the archive instead, to try a formula before anything is released.
"""

import argparse
import hashlib
from pathlib import Path

GITHUB = "https://github.com/amadrafi/FastQubes"
SCRIPT = Path(__file__).with_name("fastqubes.sh")

TEMPLATE = """\
# Made by packaging/homebrew/make_formula.py in {github}: change it there.
class Fastqubes < Formula
  desc "Speedcubing timer that reads your solves with a webcam"
  homepage "{github}"
  url "{url}", using: :nounzip
  version "{version}"
  sha256 "{sha}"
  license "AGPL-3.0-only"

  depends_on arch: :arm64
  depends_on macos: :sequoia

  def install
    libexec.install Dir["*.tar.xz"].fetch(0) => "FastQubes.tar.xz"
    script = <<~'SH'
{script}
    SH
    archive = (opt_libexec/"FastQubes.tar.xz").to_s
    (bin/"fastqubes").write script.sub("@VERSION@", version.to_s).sub("@ARCHIVE@", archive)
    chmod 0755, bin/"fastqubes"
  end

  def caveats
    <<~EOS
      Open the app with:
        fastqubes
      The first time this puts FastQubes into ~/Applications; after that it also opens from
      Spotlight and the Dock. Run it again after an upgrade. macOS asks once for the camera.

      Solves and their videos are kept in:
        ~/Library/Application Support/FastQubes
      To remove the app itself, move ~/Applications/FastQubes.app to the Trash.
    EOS
  end

  test do
    ENV["FASTQUBES_APPLICATIONS"] = testpath/"Applications"
    assert_match "Cube timer", shell_output("#{{bin}}/fastqubes --help")
    assert_path_exists testpath/"Applications/FastQubes.app/Contents/MacOS/FastQubes"
  end
end
"""


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--app", type=Path, required=True, help="FastQubes-<version>.tar.xz")
    parser.add_argument("--local", action="store_true", help="a file:// URL, to try it unreleased")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    url = f"{GITHUB}/releases/download/v{args.version}/{args.app.name}"
    script = SCRIPT.read_text().rstrip().splitlines()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        TEMPLATE.format(
            github=GITHUB,
            url=args.app.resolve().as_uri() if args.local else url,
            version=args.version,
            sha=hashlib.sha256(args.app.read_bytes()).hexdigest(),
            script="\n".join(f"      {line}".rstrip() for line in script),
        )  # fmt: skip
    )
    print(args.out)


if __name__ == "__main__":
    main()
