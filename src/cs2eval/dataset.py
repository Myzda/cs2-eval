"""Build the state table: one row per game state, labelled with who won the round."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from .context import Duels, Sight, duel_counts, visits
from .geometry import Geometry, match_moves
from .matchwin import t_team_won
from .model import ASSETS
from .players import DTYPE, SHAPE
from .state import ALL_FEATURES, LOADOUT, PLAYERS, replay
from .tables import Match

HOLDOUT = 0.2  # newest share of the training matches, used to choose features
WHOLE = {f"{s}_{f}" for s in ("t", "ct") for f in ("alive", "hp", "armor", "equip", "helmets", *LOADOUT, "round_type")}
STATE_SCHEMA = {
    "match_id": pl.String, "map_id": pl.String, "split": pl.String, "round_num": pl.Int64,
    "tick": pl.Int64, "kind": pl.String, "t_win": pl.Int8,
    "t_match_win": pl.Int8, "t_score": pl.Int32, "ct_score": pl.Int32,  # for the match model
    **{f: pl.String if f in ("map_name", "bomb_site")
       else pl.Int32 if f in WHOLE else pl.Float32 for f in ALL_FEATURES},
    PLAYERS: pl.Binary,
}


def match_states(match: Match, geo: Geometry, split: str = "") -> pl.DataFrame:
    """States whose winner is already fixed by the rules are left out: WPA uses the rules
    there, and keeping them would flatter the model's metrics."""
    rows = []
    won = t_team_won(match)
    for r, steps in replay(match, geo, befores=False):
        for s in steps:
            if s.decided_after is None:
                rows.append({"match_id": match.meta["match_id"], "map_id": match.meta["map_id"],
                             "split": split, "round_num": r["round_num"],
                             "tick": s.tick, "kind": s.kind, "t_win": int(r["winner"] == "T"),
                             "t_match_win": won.get(r["round_num"]),
                             **s.after})
    return pl.DataFrame(rows, schema=STATE_SCHEMA)


def load_players(data: Path) -> np.ndarray:
    """[state, player, feature] for every row of states.parquet, read from disk only when used."""
    return np.memmap(data / "players.bin", DTYPE, "r").reshape(-1, *SHAPE)


def _moves(folder: Path):
    m = Match.load(folder)
    return *match_moves(m), visits(m), duel_counts(m), m.dropped_rounds


def _states(job: tuple[Path, str]) -> pl.DataFrame:
    folder, split = job
    return match_states(Match.load(folder), Geometry.load(ASSETS / "geometry.parquet"), split)


def write_report(df: pl.DataFrame, rounds: pl.DataFrame, dropped: dict, path: Path) -> None:
    maps = (rounds.group_by("map_name")
            .agg(pl.col("map_id").n_unique().alias("maps"), pl.len().alias("rounds"),
                 pl.col("t_win").mean().alias("t_rate"))
            .join(df.group_by("map_name").agg(pl.len().alias("rows")), on="map_name")
            .sort("rounds", descending=True))
    splits = rounds.group_by("split").agg(
        pl.col("match_id").n_unique().alias("matches"), pl.col("map_id").n_unique().alias("maps"),
        pl.len().alias("rounds"), pl.col("t_win").mean().alias("t_rate"),
        pl.col("match_id").min().alias("lo"), pl.col("match_id").max().alias("hi")).sort("split", descending=True)
    kinds = df.group_by("kind").len().sort("len", descending=True)
    out = ["# Dataset", "",
           "Source: professional CS2 demos. One row per game state, taken at freeze "
           "end, after every kill, damage event and plant, and every 5 seconds.",
           "States where the rules have already decided the round are excluded.", "",
           f"- Rows: **{df.height:,}**", f"- Maps played: **{rounds['map_id'].n_unique()}** "
           f"from {rounds['match_id'].n_unique()} matches", f"- Rounds: **{rounds.height:,}**",
           f"- T win rate over all rounds: {rounds['t_win'].mean():.1%}",
           "- Rounds dropped while parsing: "
           + (", ".join(f"{k} {v}" for k, v in sorted(dropped.items(), key=lambda x: -x[1])) or "none"),
           "", "## By map", "", "| Map | Maps played | Rounds | Rows | T win rate |",
           "|---|---:|---:|---:|---:|"]
    out += [f"| {r['map_name']} | {r['maps']} | {r['rounds']:,} | {r['rows']:,} | {r['t_rate']:.1%} |"
            for r in maps.iter_rows(named=True)]
    out += ["", "## Rows by sampling reason", "", "| Reason | Rows |", "|---|---:|"]
    out += [f"| {k} | {n:,} |" for k, n in kinds.iter_rows()]
    out += ["", "## Training and test sets", "",
            "HLTV match ids grow over time. `newest` is the main test: all its matches are newer than every other "
            "match. `test` holds the tournament matches used to test earlier versions. No match is in two sets.", "",
            "| Set | Matches | Maps played | Rounds | T win rate | HLTV match ids |", "|---|---:|---:|---:|---:|---|"]
    out += [f"| {r['split']} | {r['matches']} | {r['maps']} | {r['rounds']:,} | {r['t_rate']:.1%} | "
            f"{r['lo']} to {r['hi']} |" for r in splits.iter_rows(named=True)]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(out) + "\n")


def read_manifests(data: Path) -> pl.DataFrame:
    """The usable maps of both sources. Splits: train; newest, the main test, later than everything
    else; test, the tournament matches that earlier versions were tested on."""
    found = [pl.read_csv(p, infer_schema=False) for n in ("manifest.csv", "manifest_cs25k.csv") if (p := data / n).exists()]
    man = pl.concat(found).filter(pl.col("status") == "ok")
    tested = man.filter(pl.col("split") == "test")["match_id"].unique().to_list()
    # Another map of a test match, from the other source, must not be trained on.
    return man.with_columns(split=pl.when(pl.col("match_id").is_in(tested)).then(pl.lit("test")).otherwise("split"))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--report", type=Path, default=Path("reports/dataset.md"))
    a = ap.parse_args()
    man = read_manifests(a.data)
    jobs = [(a.data / "parsed" / m, split) for m, split in man.sort("map_id").select("map_id", "split").iter_rows()]
    if not jobs:
        raise SystemExit("No parsed maps found. Run scripts/download_data.py first.")
    # spawn, not fork: Polars and LightGBM threads can deadlock in forked workers.
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        moves = list(ex.map(_moves, [f for f, _ in jobs], chunksize=8))
        # Distances come from training matches only. A step seen once is likely a glitch.
        train = [m for m, (_, split) in zip(moves, jobs) if split == "train"]
        geo = Geometry.from_moves([(m[0], m[1]) for m in train], min_count=2)
        geo.sight = Sight.from_visits(pl.concat([m[2] for m in train]))
        # Gun matchups come from the older matches only, so that the newest training matches
        # stay unseen when features are compared (folders are sorted by match id).
        geo.duels = Duels(sum(m[3] for m in train[:int(len(train) * (1 - HOLDOUT))]))
        ASSETS.mkdir(exist_ok=True)
        geo.save(ASSETS / "geometry.parquet")
        # The players are too large to keep in memory for all maps, so they get a file of their own.
        states = []
        with open(a.data / "players.bin", "wb") as f:
            for part in ex.map(_states, jobs, chunksize=4):
                f.write(b"".join(part[PLAYERS].to_list()))
                states.append(part.drop(PLAYERS))
        df = pl.concat(states)
    dropped: dict[str, int] = {}
    for *_, d in moves:
        for k, v in d.items():
            dropped[k] = dropped.get(k, 0) + v
    df.write_parquet(a.data / "states.parquet")
    rounds = df.unique(["map_id", "round_num"]).select("match_id", "map_id", "map_name", "split", "t_win")
    write_report(df, rounds, dropped, a.report)
    print(f"{df.height:,} rows, {rounds.height:,} rounds, {len(jobs)} maps -> {a.report}")


if __name__ == "__main__":
    main()
