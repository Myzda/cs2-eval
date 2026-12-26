"""Valve's overhead map images, used instead of the drawn maps when they are available.

They belong to Valve, so they are not part of this repository. They are downloaded once from a
public npm package that extracts them from the game, checked against a fixed checksum, and kept
in the user's cache folder. Nothing in that package is run."""

from __future__ import annotations

import base64
import hashlib
import io
import os
import re
import tarfile
import urllib.request
from pathlib import Path

import numpy as np
from PIL import Image

URL = "https://registry.npmjs.org/@cs2-toolkit/assets/-/assets-0.1.2.tgz"
SHA512 = "yjmhpg9TWtagJ2c8VIUw3/CNWomwNK8wmBfWCL5FPCUwva1BxKqKB3v2srSBPNpWwCxETiFVdxTo0LjvWAIRMQ=="
SIZE = 1024
EDGE = 3
# World position of the image's top left corner, game units per pixel, height between floors.
PLACED = {
    "de_ancient": (-2953, 2164, 5, None), "de_anubis": (-2796, 3328, 5.22, None),
    "de_cache": (-2000, 3250, 5.5, None), "de_dust2": (-2476, 3239, 4.4, None),
    "de_inferno": (-2087, 3870, 4.9, None), "de_mirage": (-3230, 1713, 5, None),
    "de_nuke": (-3453, 2887, 7, -495), "de_overpass": (-4831, 1781, 5.2, None),
    "de_train": (-2308, 2078, 4.082077, -50), "de_vertigo": (-3168, 1762, 4, 11700),
}
OFF = "CS2EVAL_DRAWN_MAPS"  # set to 1 to always use the drawn maps


def folder() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "cs2-eval" / "maps"


def _files(name: str) -> list[Path]:
    return [folder() / f"{name}-{part}.png" for part in (("default", "lower") if PLACED[name][3] is not None else ("default",))]


def fetch() -> bool:
    """Download the images if they are not here yet. False if that is not possible."""
    if os.environ.get(OFF) == "1":
        return False
    if all(f.exists() for name in PLACED for f in _files(name)):
        return True
    try:
        with urllib.request.urlopen(URL, timeout=30) as r:
            blob = r.read(20_000_000)
        if base64.b64encode(hashlib.sha512(blob).digest()).decode() != SHA512:
            raise ValueError("the downloaded file is not the expected one")
        folder().mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            for member in tar:
                m = re.fullmatch(r"package/files/maps/(de_\w+)/(default|lower)\.\w+\.png", member.name)
                if m and member.isfile():
                    tmp = folder() / f"{m[1]}-{m[2]}.{os.getpid()}"
                    tmp.write_bytes(tar.extractfile(member).read())
                    tmp.replace(folder() / f"{m[1]}-{m[2]}.png")
    except (OSError, ValueError, tarfile.TarError) as e:
        print(f"Using the drawn maps: Valve's map images could not be downloaded ({e}).")
        return False
    return True


def improve(name: str, drawn: dict) -> dict:
    """The drawing with Valve's images in it, or unchanged if there are none for this map."""
    if os.environ.get(OFF) == "1" or name not in PLACED or not all(f.exists() for f in _files(name)):
        return drawn
    x0, y0, scale, split = PLACED[name]
    floors, light = [], []
    for i, file in enumerate(_files(name)):
        im = Image.open(file).convert("RGBA")
        k = scale * SIZE / im.width
        # Some images have a thin frame along their edge.
        clean = Image.new("RGBA", im.size)
        clean.paste(im.crop((EDGE, EDGE, im.width - EDGE, im.height - EDGE)), (EDGE, EDGE))
        im = clean
        solid = np.asarray(im)[..., 3] > 40
        rows, cols = np.flatnonzero(solid.sum(1) > 3), np.flatnonzero(solid.sum(0) > 3)
        light.append(np.asarray(im.convert("L"))[solid].mean())
        pad = 8
        box = (max(cols[0] - pad, 0), max(rows[0] - pad, 0), min(cols[-1] + pad, im.width), min(rows[-1] + pad, im.height))
        buf = io.BytesIO()
        im.crop(box).save(buf, "PNG", optimize=True)
        floors.append({"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
                       "x": round(x0 + box[0] * k), "y": round(y0 - box[1] * k),
                       "w": round((box[2] - box[0]) * k), "h": round((box[3] - box[1]) * k),
                       "labels": drawn["floors"][i]["labels"] if i < len(drawn["floors"]) else []})
    return {"split": split, "floors": floors,
            # Some images are bright enough to hide the players on them.
            "opacity": round(float(np.clip(78 / max(light), 0.45, 1)), 2)}
