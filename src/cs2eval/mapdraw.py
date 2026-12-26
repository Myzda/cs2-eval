"""Draw a map from where players walked, so no game artwork is needed.

Run `python -m cs2eval.mapdraw` to draw every map in data/parsed into the package."""

from __future__ import annotations

import argparse
import base64
import io
import json
import re
from functools import reduce
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image
from scipy import ndimage

from .model import ASSETS

UNIT = 8          # game units per pixel
MARGIN = 20       # pixels around the map
# Maps with one playable floor above another: height that separates them.
FLOORS = {"de_nuke": -495.0, "de_vertigo": 11700.0, "de_train": -50.0}
GROUND, WALL = np.array([[44, 47, 52], [84, 89, 97]]), (128, 134, 144)


def _label(place: str) -> str:
    site = re.fullmatch(r"Bombsite([AB])", place)
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", " ", place)
    return site[1] if site else re.sub(r"(Top|Back)of ", r"\1 of ", spaced)


def pixels(match_players: pl.DataFrame) -> pl.DataFrame:
    """Visits per pixel, height band and callout. Small enough to add up over many matches."""
    return (match_players.filter("alive")
            .select((pl.col("x") / UNIT).floor().cast(pl.Int32).alias("px"),
                    (pl.col("y") / UNIT).floor().cast(pl.Int32).alias("py"),
                    (pl.col("z") / 32).floor().cast(pl.Int32).alias("pz"), "place")
            .group_by("px", "py", "pz", "place").agg(pl.len().alias("n")))


def _floor(p: pl.DataFrame, few: int) -> dict:
    x0, y1 = p["px"].min() - MARGIN, p["py"].max() + MARGIN
    w, h = p["px"].max() - x0 + MARGIN, y1 - p["py"].min() + MARGIN
    n, z = np.zeros((h, w)), np.zeros((h, w))
    iy, ix = y1 - p["py"].to_numpy(), p["px"].to_numpy() - x0
    np.add.at(n, (iy, ix), p["n"].to_numpy())
    np.add.at(z, (iy, ix), (p["n"] * p["pz"]).to_numpy())
    # With many matches a pixel seen once is a glitch. Spread each visit over a player's width.
    keep = n >= few
    near = ndimage.gaussian_filter(keep.astype(float), 2.2)
    ground = ndimage.binary_closing(near > 0.16, iterations=3)
    ground = ndimage.binary_opening(ndimage.gaussian_filter(ground.astype(float), 1.5) > 0.5, iterations=1)
    parts, count = ndimage.label(ground)
    if count:  # drop specks
        size = ndimage.sum(ground, parts, range(1, count + 1))
        ground = np.isin(parts, 1 + np.flatnonzero(size > 150))
    weight = ndimage.gaussian_filter(n * keep, 5)
    height = ndimage.gaussian_filter(z * keep, 5) / np.maximum(weight, 1e-9)
    lo, hi = np.percentile(height[ground], [3, 97]) if ground.any() else (0, 1)
    shade = np.clip((height - lo) / max(hi - lo, 1), 0, 1)[..., None]
    rgba = np.zeros((h, w, 4), np.uint8)
    rgba[..., :3] = GROUND[0] + shade * (GROUND[1] - GROUND[0])
    rgba[ground, 3] = 255
    rgba[ndimage.binary_dilation(ground, iterations=2) & ~ground] = (*WALL, 255)
    buf = io.BytesIO()
    Image.fromarray(rgba).quantize(64, method=Image.Quantize.FASTOCTREE).save(buf, "PNG", optimize=True)

    labels = []
    total = p["n"].sum()
    for (place,), q in p.filter(pl.col("place").is_not_null() & (pl.col("place") != "")).group_by("place", maintain_order=True):
        if q["n"].sum() < total * 0.002:
            continue
        # The visited spot closest to the middle of the area, so the label is on the ground.
        mx, my = q["px"].median(), q["py"].median()
        d = (q["px"] - mx) ** 2 + (q["py"] - my) ** 2
        i = d.arg_min()
        labels.append([_label(place), q["px"][i] * UNIT, q["py"][i] * UNIT, int(q["n"].sum())])
    return {"image": "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode(),
            "x": x0 * UNIT, "y": (y1 + 1) * UNIT, "w": w * UNIT, "h": h * UNIT,
            "labels": [q[:3] for q in sorted(labels, key=lambda q: -q[3])]}


def draw(map_name: str, visits: pl.DataFrame, few: int = 1) -> dict:
    """{"split": height or None, "floors": [upper, lower?]}. x, y is the top left corner."""
    split = FLOORS.get(map_name)
    if split is None:
        return {"split": None, "floors": [_floor(visits, few)]}
    upper = pl.col("pz") * 32 >= split
    parts = [visits.filter(upper), visits.filter(~upper)]
    if min(q.height for q in parts) < 200:
        return {"split": None, "floors": [_floor(visits, few)]}
    return {"split": split, "floors": [_floor(q, few) for q in parts]}


def map_for(map_name: str, players: pl.DataFrame) -> dict:
    """The shipped drawing, or for a map we do not know, one made from this match."""
    path = ASSETS / "maps" / f"{Path(map_name).name}.json"
    if path.exists():
        return json.loads(path.read_text())
    return draw(map_name, pixels(players))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--min-matches", type=int, default=20)
    ap.add_argument("--per-map", type=int, default=80, help="matches to use for each map")
    a = ap.parse_args()
    man = pl.read_csv(a.data / "manifest.csv", infer_schema=False).filter(pl.col("status") == "ok")
    (ASSETS / "maps").mkdir(exist_ok=True)
    for (name,), g in man.sort("map_id").group_by("map_name", maintain_order=True):
        if g.height < a.min_matches:
            continue
        ids = g["map_id"].head(a.per_map).to_list()
        seen = [pixels(pl.read_parquet(a.data / "parsed" / i / "players.parquet",
                                       columns=["alive", "x", "y", "z", "place"])) for i in ids]
        visits = reduce(lambda s, t: pl.concat([s, t]).group_by("px", "py", "pz", "place").agg(pl.col("n").sum()), seen)
        out = draw(name, visits.sort("px", "py", "pz", "place"), few=max(1, len(ids) // 25))
        path = ASSETS / "maps" / f"{name}.json"
        path.write_text(json.dumps(out))
        print(name, len(ids), "matches", path.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
