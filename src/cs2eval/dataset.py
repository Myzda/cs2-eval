"""Build the state table: one row per game state, labelled with who won the round."""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import polars as pl

from .state import FEATURES, Sites, replay, site_centroids
from .tables import Match

STATE_SCHEMA = {
    "match_id": pl.String, "map_id": pl.String, "date": pl.String, "round_num": pl.Int64,
    "tick": pl.Int64, "kind": pl.String, "t_win": pl.Int8,
    **{f: pl.String if f in ("map_name", "bomb_site")
       else pl.Float64 if "secs" in f or "dist" in f else pl.Int64 for f in FEATURES},
}


def match_states(match: Match, sites: Sites) -> pl.DataFrame:
    """States whose winner is already fixed by the rules are left out: WPA uses the rules
    there, and keeping them would flatter the model's metrics."""
    rows = []
    for r, steps in replay(match, sites):
        for s in steps:
            if s.decided_after is None:
                rows.append({"match_id": match.meta["match_id"], "map_id": match.meta["map_id"],
                             "date": match.meta["date"], "round_num": r["round_num"],
                             "tick": s.tick, "kind": s.kind, "t_win": int(r["winner"] == "T"),
                             **s.after})
    return pl.DataFrame(rows, schema=STATE_SCHEMA)


def _slim(folder: Path) -> Match:
    """Everything but the player table, which is large and not needed for the site positions."""
    m = Match.load(folder)
    m.players = m.players.clear()
    return m


def _states(folder: Path, sites: Sites) -> pl.DataFrame:
    return match_states(Match.load(folder), sites)


def write_report(df: pl.DataFrame, rounds: pl.DataFrame, dropped: dict, path: Path) -> None:
    maps = (rounds.group_by("map_name")
            .agg(pl.col("map_id").n_unique().alias("maps"), pl.len().alias("rounds"),
                 pl.col("t_win").mean().alias("t_rate"))
            .join(df.group_by("map_name").agg(pl.len().alias("rows")), on="map_name")
            .sort("rounds", descending=True))
    months = (rounds.with_columns(month=pl.col("date").str.slice(0, 7)).group_by("month")
              .agg(pl.col("map_id").n_unique().alias("maps")).sort("month"))
    kinds = df.group_by("kind").len().sort("len", descending=True)
    out = ["# Dataset", "",
           "Source: ESTA (CS:GO professional matches). One row per game state, taken at freeze "
           "end, after every kill, damage event and plant, and every 5 seconds.",
           "States where the rules have already decided the round are excluded.", "",
           f"- Rows: **{df.height:,}**", f"- Maps played: **{rounds['map_id'].n_unique()}** "
           f"from {rounds['match_id'].n_unique()} matches", f"- Rounds: **{rounds.height:,}**",
           f"- Dates: {rounds['date'].min()} to {rounds['date'].max()}",
           f"- T win rate over all rounds: {rounds['t_win'].mean():.1%}",
           "- Rounds dropped while parsing: "
           + (", ".join(f"{k} {v}" for k, v in sorted(dropped.items(), key=lambda x: -x[1])) or "none"),
           "", "## By map", "", "| Map | Maps played | Rounds | Rows | T win rate |",
           "|---|---:|---:|---:|---:|"]
    out += [f"| {r['map_name']} | {r['maps']} | {r['rounds']:,} | {r['rows']:,} | {r['t_rate']:.1%} |"
            for r in maps.iter_rows(named=True)]
    out += ["", "## Rows by sampling reason", "", "| Reason | Rows |", "|---|---:|"]
    out += [f"| {k} | {n:,} |" for k, n in kinds.iter_rows()]
    out += ["", "## Maps played per month", "", "| Month | Maps played |", "|---|---:|"]
    out += [f"| {m} | {n} |" for m, n in months.iter_rows()]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--report", type=Path, default=Path("reports/dataset.md"))
    a = ap.parse_args()
    folders = sorted(p.parent for p in (a.data / "parsed").glob("*/meta.json"))
    if not folders:
        raise SystemExit("No parsed maps found. Run scripts/download_data.py first.")
    # spawn, not fork: Polars and LightGBM threads can deadlock in forked workers.
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        matches = list(ex.map(_slim, folders, chunksize=8))
        sites = site_centroids(matches)
        frames = list(ex.map(partial(_states, sites=sites), folders, chunksize=4))
    df = pl.concat(frames)
    dropped: dict[str, int] = {}
    for m in matches:
        for k, v in m.dropped_rounds.items():
            dropped[k] = dropped.get(k, 0) + v
    df.write_parquet(a.data / "states.parquet")
    (a.data / "sites.json").write_text(json.dumps(sites, indent=1))
    rounds = df.unique(["map_id", "round_num"]).select("match_id", "map_id", "map_name", "date", "t_win")
    write_report(df, rounds, dropped, a.report)
    print(f"{df.height:,} rows, {rounds.height:,} rounds, {len(folders)} maps -> {a.report}")


if __name__ == "__main__":
    main()
