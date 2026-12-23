"""The app's icon: one face of a scrambled cube, on macOS's icon shape.

python packaging/make_icon.py        # writes native/app/icons/icon.png and icon.icns
"""

import subprocess
import tempfile
from pathlib import Path

from PIL import Image, ImageDraw

OUT = Path(__file__).resolve().parents[1] / "native" / "app" / "icons"
SIZE, SCALE = 1024, 4  # drawn larger, then scaled down: smooth edges
MARGIN, ROUND = 100, 185  # Apple's grid: 824 px of the 1024, corners of 185
FACE = ["#ecebe6", "#d8433d", "#2b9e5f", "#e8c53a", "#ecebe6", "#ea7826", "#2d66c9", "#2b9e5f",
        "#d8433d"]  # fmt: skip


def draw() -> Image.Image:
    img = Image.new("RGBA", (SIZE * SCALE,) * 2)
    d = ImageDraw.Draw(img)

    def box(x, y, w, r, colour):
        d.rounded_rectangle([v * SCALE for v in (x, y, x + w, y + w)], r * SCALE, colour)

    box(MARGIN, MARGIN, SIZE - 2 * MARGIN, ROUND, "#141413")
    side, gap = 196, 30
    start = (SIZE - 3 * side - 2 * gap) / 2
    for i, colour in enumerate(FACE):
        box(start + i % 3 * (side + gap), start + i // 3 * (side + gap), side, 40, colour)
    return img.resize((SIZE, SIZE), Image.LANCZOS)


def main() -> None:
    icon = draw()
    OUT.mkdir(parents=True, exist_ok=True)
    icon.resize((512, 512), Image.LANCZOS).save(OUT / "icon.png")
    with tempfile.TemporaryDirectory(suffix=".iconset") as folder:
        for size in (16, 32, 128, 256, 512):
            for scale in (1, 2):
                name = f"icon_{size}x{size}{'@2x' if scale == 2 else ''}.png"
                icon.resize((size * scale,) * 2, Image.LANCZOS).save(Path(folder) / name)
        subprocess.run(["iconutil", "-c", "icns", folder, "-o", OUT / "icon.icns"], check=True)


if __name__ == "__main__":
    main()
