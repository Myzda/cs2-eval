"""Walking distance to the bombsites, learned from how players actually move.

No navigation mesh is needed: the map is cut into cells, two cells are connected if some
player walked from one to the other between two snapshots, and distances follow those
connections. This respects walls, stairs and one-way drops."""

from __future__ import annotations

import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .context import CLASSES, BINS, Duels, Sight
from .tables import Match

CELL = 128.0      # game units; a running player covers about 125 per snapshot
MAX_STEP = 260.0  # longer jumps between two snapshots are not walking
SITE_RADIUS = 200.0
NAN = float("nan")

Cell = tuple[int, int, int]


def cell_of(x: float, y: float, z: float) -> Cell:
    return math.floor(x / CELL), math.floor(y / CELL), math.floor(z / CELL)


def _cells(prefix: str = "") -> list[pl.Expr]:
    return [(pl.col(a) / CELL).floor().cast(pl.Int32).alias(prefix + a) for a in "xyz"]


def match_moves(match: Match) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(steps between cells with their counts and lengths, plant positions) for one match."""
    p = match.players.filter("alive").sort("round_num", "player_id", "tick")
    nxt = [pl.col(a).shift(-1).over("round_num", "player_id").alias("n" + a) for a in "xyz"]
    steps = p.select("round_num", "player_id", "x", "y", "z").with_columns(nxt).drop_nulls("nx")
    steps = steps.with_columns(d=((pl.col("nx") - pl.col("x")) ** 2 + (pl.col("ny") - pl.col("y")) ** 2
                                  + (pl.col("nz") - pl.col("z")) ** 2).sqrt())
    steps = (steps.filter(pl.col("d") < MAX_STEP)
             .select(*_cells(), *[(pl.col("n" + a) / CELL).floor().cast(pl.Int32).alias("n" + a) for a in "xyz"])
             .filter((pl.col("x") != pl.col("nx")) | (pl.col("y") != pl.col("ny")) | (pl.col("z") != pl.col("nz")))
             .group_by("x", "y", "z", "nx", "ny", "nz").agg(pl.len().alias("n")))
    plants = match.bomb.filter((pl.col("action") == "plant") & pl.col("site").is_not_null()
                               & pl.col("x").is_not_null()).select("site", "x", "y", "z")
    name = pl.lit(match.meta["map_name"]).alias("map_name")
    return steps.with_columns(name), plants.with_columns(name)


def _map_distances(steps: pl.DataFrame, plants: pl.DataFrame, min_count: int) -> dict[Cell, dict[str, float]]:
    steps = steps.filter(pl.col("n") >= min_count)
    index: dict[Cell, int] = {}
    src, dst, cost = [], [], []
    for x, y, z, nx, ny, nz in steps.select("x", "y", "z", "nx", "ny", "nz").iter_rows():
        a, b = (x, y, z), (nx, ny, nz)
        src.append(index.setdefault(a, len(index)))
        dst.append(index.setdefault(b, len(index)))
        cost.append(CELL * math.dist(a, b))
    out: dict[Cell, dict[str, float]] = defaultdict(dict)
    if not index:
        return out
    # Reversed, so that one search from the site gives the distance *to* it from everywhere.
    graph = csr_matrix((cost, (dst, src)), shape=(len(index), len(index)))
    for site, x, y, z in plants.group_by("site").agg(pl.col("x", "y", "z").median()).iter_rows():
        near = plants.filter((pl.col("site") == site)
                             & (((pl.col("x") - x) ** 2 + (pl.col("y") - y) ** 2).sqrt() < SITE_RADIUS))
        starts = {index[c] for c in map(lambda r: cell_of(*r), near.select("x", "y", "z").iter_rows())
                  if c in index}
        if starts:
            dist = dijkstra(graph, indices=sorted(starts), min_only=True)
            for c, i in index.items():
                if np.isfinite(dist[i]):
                    out[c][site] = float(dist[i])
    return out


class Geometry:
    """What was learned about the maps: distance to each bombsite from any position, which spots
    can see each other, and which guns win at which range."""

    def __init__(self, maps: dict[str, dict[Cell, dict[str, float]]], sight: Sight | None = None,
                 duels: Duels | None = None):
        self.maps = maps
        self.sight = sight or Sight({}, {})
        self.duels = duels or Duels(np.zeros((len(CLASSES), len(CLASSES), len(BINS) + 1)))
        self._cache: dict[tuple, dict[str, float]] = {}

    @classmethod
    def from_moves(cls, moves: list[tuple[pl.DataFrame, pl.DataFrame]], min_count: int = 1) -> "Geometry":
        steps = (pl.concat([s for s, _ in moves]).group_by("map_name", "x", "y", "z", "nx", "ny", "nz")
                 .agg(pl.col("n").sum()).sort("map_name", "x", "y", "z", "nx", "ny", "nz"))
        plants = pl.concat([p for _, p in moves])
        return cls({m: _map_distances(steps.filter(pl.col("map_name") == m),
                                      plants.filter(pl.col("map_name") == m), min_count)
                    for m in sorted(steps["map_name"].unique())})

    def covering(self, match: Match) -> "Geometry":
        """Itself, or for a map it does not know, one learned from this match alone."""
        if self.maps.get(match.meta["map_name"]):
            return self
        out = Geometry.from_moves([match_moves(match)])
        out.sight, out.duels = self.sight, self.duels
        return out

    def distances(self, map_name: str, x: float, y: float, z: float) -> dict[str, float]:
        """{"A": units, "B": units}; a site that cannot be placed is missing."""
        c = cell_of(x, y, z)
        key = (map_name, c)
        hit = self._cache.get(key)
        if hit is None:
            cells = self.maps.get(map_name) or {}
            hit = cells.get(c)
            if hit is None:  # a spot nobody walked over: use the closest known cell within 3
                near = [(math.dist(c, (c[0] + i, c[1] + j, c[2] + k)), (c[0] + i, c[1] + j, c[2] + k))
                        for i in range(-3, 4) for j in range(-3, 4) for k in range(-3, 4)
                        if (c[0] + i, c[1] + j, c[2] + k) in cells]
                hit = cells[min(near)[1]] if near else {}
            self._cache[key] = hit
        return hit

    def save(self, path: Path) -> None:
        pl.DataFrame([{"map_name": m, "x": c[0], "y": c[1], "z": c[2], "a": d.get("A"), "b": d.get("B")}
                      for m, cells in self.maps.items() for c, d in sorted(cells.items())],
                     schema={"map_name": pl.String, "x": pl.Int16, "y": pl.Int16, "z": pl.Int16,
                             "a": pl.Float32, "b": pl.Float32}).write_parquet(path, compression="zstd")
        if self.sight.maps:
            self.sight.save(path.with_name("sight.parquet"))
        self.duels.save(path.with_name("duels.json"))

    @classmethod
    def load(cls, path: Path) -> "Geometry":
        maps: dict[str, dict[Cell, dict[str, float]]] = {}
        for m, x, y, z, a, b in pl.read_parquet(path).iter_rows():
            maps.setdefault(m, {})[(x, y, z)] = {s: d for s, d in (("A", a), ("B", b)) if d is not None}
        sight, duels = path.with_name("sight.parquet"), path.with_name("duels.json")
        return cls(maps, Sight.load(sight) if sight.exists() else None, Duels.load(duels) if duels.exists() else None)
