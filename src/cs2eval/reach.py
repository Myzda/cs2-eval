"""How far a bullet flies before a wall or the ground stops it.

Demos say where every bullet starts and which way it goes, but not where it ends. The shipped
grids say where bullets can fly: every spot where players walked, and every spot that several
real kills were shot through. `python -m cs2eval.reach` makes them from data/parsed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import polars as pl

from .mapdraw import FLOORS
from .model import ASSETS

CELL = 16       # game units
STEP = 8        # distance between two looks along a bullet's way
FARTHEST = 6000
EYE = 60        # above a player's feet
NOBODY = -128   # floor height of a cell where nobody walked
ENDS = ["attacker_x", "attacker_y", "attacker_z", "victim_x", "victim_y", "victim_z"]
NOT_BULLETS = "grenade|molotov|inferno|knife|bayonet|world|c4|flash|decoy|taser"


def visits(players: pl.DataFrame) -> pl.DataFrame:
    def cell(a):
        return (pl.col(a) / CELL).floor().cast(pl.Int32)
    return players.filter("alive").select(cell("x"), cell("y"), cell("z")).group_by("x", "y", "z").len("n")


def lines(kills: pl.DataFrame) -> np.ndarray:
    return kills.filter(~pl.col("weapon").str.contains(NOT_BULLETS)).select(ENDS).drop_nulls().to_numpy()


class Reach:
    """`open` and `floor` have one layer per storey: the upper one, then the lower one."""

    def __init__(self, x0: int, y0: int, split: float | None, open_: np.ndarray, floor: np.ndarray):
        self.x0, self.y0, self.split, self.open, self.floor = x0, y0, split, open_, floor

    @classmethod
    def make(cls, map_name: str, v: pl.DataFrame, k: np.ndarray, few_visits: int = 3, few_lines: int = 4, wide: int = 0) -> Reach:
        split = FLOORS.get(map_name)
        x0, y0 = v["x"].min() - 4, v["y"].min() - 4
        w, h = v["x"].max() - x0 + 5, v["y"].max() - y0 + 5
        layers = 1 if split is None else 2
        walked, floor = np.zeros((layers, h, w), int), np.full((layers, h, w), 999)
        v = v.filter(pl.col("z").is_between(-127, 900))
        x, y, z, n = (v[a].to_numpy() for a in ("x", "y", "z", "n"))
        low = np.zeros(len(z), int) if split is None else (z * CELL < split).astype(int)
        np.add.at(walked, (low, y - y0, x - x0), n)
        often = n >= few_visits
        np.minimum.at(floor, (low[often], y[often] - y0, x[often] - x0), z[often])
        shot = np.zeros(walked.size, int)
        for part in np.array_split(k, len(k) // 2000 + 1):
            at = part[:, None, :3] + (part[:, None, 3:] - part[:, None, :3]) * np.linspace(0, 1, 700)[None, :, None]
            c = np.floor(at[..., :2] / CELL).astype(int) - (x0, y0)
            low = np.zeros(c.shape[:2], int) if split is None else (at[..., 2] + EYE < split).astype(int)
            c = (low * h + np.clip(c[..., 1], 0, h - 1)) * w + np.clip(c[..., 0], 0, w - 1)
            # Where people walk on a bridge, bullets that passed below it show that the ground is lower.
            np.minimum.at(floor.reshape(-1), c.ravel(), np.floor((at[..., 2].ravel() + EYE / 2) / CELL).astype(int))
            c.sort(axis=1)
            np.add.at(shot, c[np.diff(c, axis=1, prepend=-1) != 0], 1)  # once per kill
        open_ = (walked >= few_visits) | (shot.reshape(walked.shape) >= few_lines)
        if wide:  # few matches leave holes
            from scipy import ndimage
            open_ = np.stack([ndimage.binary_closing(np.pad(q, wide), iterations=wide)[wide:-wide, wide:-wide] for q in open_])
        return cls(x0, y0, split, open_, np.where(floor == 999, NOBODY * 9, floor))

    def save(self, path: Path) -> None:
        # Heights are stored from the lowest one up, so that they fit in a byte.
        known = self.floor > NOBODY * 9
        base = int(self.floor[known].min())
        np.savez_compressed(path, at=[self.x0, self.y0, base], shape=self.open.shape, open=np.packbits(self.open),
                            floor=np.where(known, np.clip(self.floor - base, 0, 254), 255).astype(np.uint8))

    @classmethod
    def load(cls, map_name: str) -> Reach | None:
        path = ASSETS / "maps" / f"{Path(map_name).name}.npz"
        if not path.exists():
            return None
        with np.load(path) as f:
            x0, y0, base = f["at"].tolist()
            shape = tuple(f["shape"])
            floor = f["floor"].astype(int)
            return cls(x0, y0, FLOORS.get(map_name), np.unpackbits(f["open"], count=int(np.prod(shape))).reshape(shape).astype(bool),
                       np.where(floor == 255, NOBODY * 9, floor + base))

    def far(self, start: np.ndarray, pitch: np.ndarray, yaw: np.ndarray) -> np.ndarray:
        """Distance over the ground until each bullet stops. Angles in degrees, pitch down is positive."""
        out = np.zeros(len(start))
        s = np.arange(0, FARTHEST, STEP)
        _, h, w = self.open.shape
        for i in range(0, len(start), 1000):
            a, p, y = start[i:i + 1000], np.radians(np.clip(pitch[i:i + 1000], -88, 88)), np.radians(yaw[i:i + 1000])
            cx = np.floor((a[:, :1] + np.cos(y)[:, None] * s) / CELL).astype(int) - self.x0
            cy = np.floor((a[:, 1:2] + np.sin(y)[:, None] * s) / CELL).astype(int) - self.y0
            z = a[:, 2:3] - np.tan(p)[:, None] * s
            low = np.zeros(z.shape, int) if self.split is None else (z < self.split).astype(int)
            inside = (cx >= 0) & (cy >= 0) & (cx < w) & (cy < h)
            c = low, np.clip(cy, 0, h - 1), np.clip(cx, 0, w - 1)
            shut = np.pad(~(inside & self.open[c]), ((0, 0), (0, 3)), constant_values=True)
            shut[:, 0] = False
            # One closed cell can be a hole in the grid. A wall is wider: players keep half a body from it.
            stop = shut[:, :-3] & shut[:, 1:-2] & shut[:, 2:-1] & shut[:, 3:]
            stop |= z < self.floor[c] * CELL
            out[i:i + 1000] = s[np.where(stop.any(1), stop.argmax(1), len(s) - 1)]
        return out


def reach_for(match) -> Reach:
    """The shipped grid, or for a map we do not know, one made from this match."""
    name = match.meta["map_name"]
    return Reach.load(name) or Reach.make(name, visits(match.players), lines(match.kills), 1, 1, wide=4)


def gather(data: Path, ids: list[str]) -> tuple[pl.DataFrame, np.ndarray]:
    seen, shot = [], []
    for i in ids:
        seen.append(visits(pl.read_parquet(data / "parsed" / i / "players.parquet", columns=["alive", "x", "y", "z"])))
        shot.append(lines(pl.read_parquet(data / "parsed" / i / "kills.parquet")))
        if len(seen) == 20:
            seen = [pl.concat(seen).group_by("x", "y", "z").agg(pl.col("n").sum())]
    return pl.concat(seen).group_by("x", "y", "z").agg(pl.col("n").sum()), np.concatenate(shot)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--per-map", type=int, default=150, help="matches to use for each map")
    ap.add_argument("--test", type=int, default=15, help="other matches to test each map with")
    ap.add_argument("maps", nargs="*", help="only these maps")
    a = ap.parse_args()
    man = pl.read_csv(a.data / "manifest.csv", infer_schema=False).filter(pl.col("status") == "ok").sort("map_id")
    for name in a.maps or sorted(p.stem for p in (ASSETS / "maps").glob("*.json")):
        ids = [i for i in man.filter(pl.col("map_name") == name)["map_id"] if (a.data / "parsed" / i).exists()]
        test, ids = ids[:a.test], ids[a.test:a.test + a.per_map]
        Reach.make(name, *gather(a.data, ids)).save(ASSETS / "maps" / f"{name}.npz")
        # A real kill must reach its victim.
        k = np.concatenate([lines(pl.read_parquet(a.data / "parsed" / i / "kills.parquet")) for i in test])
        way = k[:, 3:] - k[:, :3]
        long = np.hypot(way[:, 0], way[:, 1])
        got = Reach.load(name).far(k[:, :3] + (0, 0, EYE), -np.degrees(np.arctan2(way[:, 2], long)),
                                   np.degrees(np.arctan2(way[:, 1], way[:, 0])))
        print(f"{name}: {len(ids)} matches, {len(k)} kills in {len(test)} other matches, "
              f"{np.mean(got < long - 40):.1%} stopped too early", flush=True)


if __name__ == "__main__":
    main()
