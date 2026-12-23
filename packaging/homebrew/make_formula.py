"""Writes the Homebrew formula of a release: ``brew install amadrafi/tap/fastqubes``.

    python packaging/homebrew/make_formula.py --version 0.1.0 \\
        --source v0.1.0.tar.gz --models dist/fastqubes-models-1.zip --models-version 1 \\
        --out ../homebrew-tap/Formula/fastqubes.rb

Every dependency (the ``app`` extra of ``pyproject.toml``, resolved by ``uv`` for Python 3.12 on
Apple silicon) becomes a resource with its own URL and SHA-256, so Homebrew checks all of them and
the build needs no network. ``--source`` and ``--models`` are the files the formula's GitHub URLs
serve: their hashes go in. ``--local`` writes ``file://`` URLs to them instead, to try a formula
before anything is released.

The Python environment is made after the install, from the wheels in the package: made before,
Homebrew would rewrite the library names inside torch, OpenCV and the others, which some have no
room for. People get a bottle, built by ``.github/workflows/release.yml``: without one Homebrew
builds on their Mac, and refuses when Apple's Command Line Tools are not the newest.
"""

import argparse
import hashlib
import os
import subprocess
import tempfile
import tomllib
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
GITHUB = "https://github.com/amadrafi/FastQubes"
# In order: the first of these endings that a package has a wheel for.
TAGS = (
    "cp312-cp312-macosx_",
    "abi3-macosx_",
    "py3-none-macosx_",
    "cp312-none-macosx_",
    "-none-any",
)

TEMPLATE = """\
# Made by packaging/homebrew/make_formula.py in {github}: change it there.
class Fastqubes < Formula
  desc "Speedcubing timer that reads your solves with a webcam"
  homepage "{github}"
  url "{source_url}"
  version "{version}"
  sha256 "{source_sha}"
  license "AGPL-3.0-only"

  depends_on arch: :arm64
  depends_on macos: :sequoia
  depends_on "python@3.12"

  resource "models" do
    url "{models_url}"
    sha256 "{models_sha}"
  end

{resources}
  def install
    (pkgshare/"models").install resource("models")
    wheels = libexec/"wheels"
    (resources.map(&:name) - ["models", "kociemba"]).each {{ |name| wheels.install resource(name) }}

    # The app itself and kociemba, built with the wheels just fetched.
    python = formula_opt_bin("python@3.12")/"python3.12"
    tools = buildpath/"tools"
    needs = %w[
{tools}
    ]
    system python, "-m", "venv", "--without-pip", tools
    system python, "-m", "pip", "--python=#{{tools}}/bin/python", "install", "--no-deps",
           "--no-index", "--disable-pip-version-check",
           *needs.map {{ |name| Dir[wheels/"#{{name}}-*.whl"].fetch(0) }}
    buildpath.install resource("kociemba")
    system python, "-m", "pip", "--python=#{{tools}}/bin/python", "wheel", "--no-deps",
           "--no-index", "--no-build-isolation", "--disable-pip-version-check",
           "--wheel-dir", wheels,
           Dir["kociemba-*.tar.gz"].fetch(0), "."

    (libexec/"make-environment").write <<~SH
      #!/bin/bash
      set -e
      cd "$(dirname "$0")"
      rm -rf venv
      "#{{python}}" -m venv --without-pip venv
      "#{{python}}" -m pip --python=venv/bin/python install --no-deps --no-index \\
        --disable-pip-version-check --quiet wheels/*.whl
    SH
    chmod 0755, libexec/"make-environment"

    (bin/"fastqubes").write_env_script opt_libexec/"venv/bin/fastqubes",
                                       FASTQUBES_MODELS: opt_pkgshare/"models"
  end

  post_install_steps do
    run "make-environment", base: :libexec, writable_paths: ["."], writable_base: :libexec
  end

  def caveats
    <<~EOS
      Start the timer with:
        fastqubes
      The first time, macOS asks to let your terminal use the camera.

      Solves and their videos are kept in:
        ~/Library/Application Support/FastQubes
    EOS
  end

  test do
    assert_match "Cube timer", shell_output("#{{bin}}/fastqubes --help")
  end
end
"""


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def resolve(inputs: list[str]) -> list[dict]:
    """The packages ``uv`` picks, with the files they have."""
    with tempfile.TemporaryDirectory() as tmp:
        lock = Path(tmp) / "pylock.toml"
        subprocess.run(
            ["uv", "pip", "compile", *inputs, "--python-version", "3.12", "--python-platform",
             "aarch64-apple-darwin", "--format", "pylock.toml", "-o", str(lock), "-q"],
            cwd=REPO, check=True, env=_env(),
        )  # fmt: skip
        return tomllib.loads(lock.read_text())["packages"]


def _env() -> dict:
    return {**os.environ, "MACOSX_DEPLOYMENT_TARGET": "15.0"}  # the formula's oldest macOS


def file_of(package: dict) -> dict:
    """The wheel for Python 3.12 on Apple silicon, else the source."""
    for tag in TAGS:
        for wheel in package.get("wheels", []):
            name = wheel["url"].rsplit("/", 1)[1]
            mac = "macosx" not in tag or name.endswith(("_arm64.whl", "_universal2.whl"))
            if tag in name and mac:
                return wheel
    return package["sdist"]


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--version", required=True)
    parser.add_argument("--source", type=Path, required=True, help="the tag's .tar.gz from GitHub")
    parser.add_argument(
        "--models", type=Path, required=True, help="scripts/package_models.py's zip"
    )
    parser.add_argument("--models-version", required=True)
    parser.add_argument("--local", action="store_true", help="file:// URLs, to try it unreleased")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    build = str(HERE / "build-requirements.in")
    names = sorted(p["name"].replace("-", "_") for p in resolve([build]))
    tools = "\n".join(f"      {name}" for name in names)
    blocks = []
    for package in resolve(["pyproject.toml", "--extra", "app", build]):
        file = file_of(package)
        blocks.append(
            f'  resource "{package["name"]}" do\n'
            f'    url "{file["url"]}", using: :nounzip\n'
            f'    sha256 "{file["hashes"]["sha256"]}"\n'
            "  end\n"
        )
    source_url = f"{GITHUB}/archive/refs/tags/v{args.version}.tar.gz"
    models_url = (
        f"{GITHUB}/releases/download/v{args.version}/fastqubes-models-{args.models_version}.zip"
    )
    if args.local:
        source_url, models_url = args.source.resolve().as_uri(), args.models.resolve().as_uri()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        TEMPLATE.format(
            github=GITHUB,
            version=args.version,
            tools=tools,
            resources="\n".join(blocks),
            source_url=source_url,
            source_sha=sha256(args.source),
            models_url=models_url,
            models_sha=sha256(args.models),
        )  # fmt: skip
    )
    print(f"{args.out}: {len(blocks)} dependencies")


if __name__ == "__main__":
    main()
