"""Turn the frames from make_clips.js into the animated pictures in the README."""

import sys
from pathlib import Path

from PIL import Image

OUT = Path(__file__).parents[1] / "reports" / "figures"
MS = 50  # per frame

for folder in sorted(p for p in Path(sys.argv[1]).iterdir() if p.is_dir()):
    frames = [Image.open(f).convert("RGB") for f in sorted(folder.glob("*.png"))]
    path = OUT / f"{folder.name}.webp"
    # The last picture stays a moment before the clip starts again.
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=[MS] * (len(frames) - 1) + [900],
                   loop=0, quality=72, method=3, minimize_size=False)
    print(path.name, frames[0].size, len(frames), "frames", path.stat().st_size // 1024, "KB")
