"""Stretch S2: rank test-set players by WPA per round and by kills per round, and compare."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from .model import WinProbModel
from .tables import Match
from .wpa import accounting_error, analyze


def _one(folder: Path) -> tuple[pl.DataFrame, float]:
    model = WinProbModel.load()
    model.booster.params["num_threads"] = 1  # one process per core already
    a = analyze(Match.load(folder), model)
    r = a.rounds.select("round_num", "winner")
    won = (a.match.players.select("round_num", "player_id", "side").unique()
           .join(r, on="round_num").group_by("player_id")
           .agg((pl.col("side") == pl.col("winner")).sum().alias("won")))
    return a.players().join(won, on="player_id", how="left"), accounting_error(a)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--min-rounds", type=int, default=75)
    ap.add_argument("--report", type=Path, default=Path("reports/ranking.md"))
    a = ap.parse_args()
    cut = WinProbModel.load().info["test_from"]
    man = pl.read_csv(a.data / "manifest.csv").filter((pl.col("status") == "ok") & (pl.col("date") >= cut))
    # spawn, not fork: Polars and LightGBM threads can deadlock in forked workers.
    with ProcessPoolExecutor(mp_context=get_context("spawn")) as ex:
        res = list(ex.map(_one, [a.data / "parsed" / m for m in man["map_id"]], chunksize=2))
    df = (pl.concat([d for d, _ in res]).sort("player_id").group_by("player_id")
          .agg(pl.col("name").mode().sort().first(), pl.len().alias("maps"),
               pl.col("rounds", "kills", "deaths", "won", "wpa", "from_kills",
                      "from_damage_assists", "from_bomb", "from_dying").sum())
          .filter(pl.col("rounds") >= a.min_rounds)
          .with_columns(kpr=pl.col("kills") / pl.col("rounds"), dpr=pl.col("deaths") / pl.col("rounds"),
                        wpr=pl.col("wpa") / pl.col("rounds"), win=pl.col("won") / pl.col("rounds"),
                        per_kill=pl.col("from_kills") / pl.col("kills"),
                        support=pl.col("from_damage_assists") / pl.col("rounds"))
          .with_columns(rank_wpa=pl.col("wpr").rank("ordinal", descending=True).cast(pl.Int64),
                        rank_kpr=pl.col("kpr").rank("ordinal", descending=True).cast(pl.Int64))
          .with_columns(move=pl.col("rank_kpr") - pl.col("rank_wpa")).sort("rank_wpa"))
    corr = lambda x, y: df.select(pl.corr(x, y, method="spearman")).item()
    line = lambda r: (f"| {r['name'].replace('|', chr(92) + '|')} | {r['rounds']} | {r['rank_wpa']} | {r['rank_kpr']} | "
                      f"{r['wpr']:+.3f} | {r['kpr']:.2f} | {r['dpr']:.2f} | {r['per_kill']:.3f} | {r['support']:.3f} | {r['win']:.0%} |")
    head = ["| Player | Rounds | WPA rank | KPR rank | WPA/round | Kills/round | Deaths/round | WPA per kill | Damage and assist WPA/round | Rounds won |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    # How much of the rank difference each factor explains, as a rank correlation.
    why = [("Deaths per round (lower is better)", "dpr"), ("Average WPA per kill", "per_kill"),
           ("Damage and assist WPA per round", "support"), ("Share of rounds won", "win")]
    out = ["# WPA ranking against kills per round", "",
           f"Test-set matches only ({man.height} maps from {cut}). Players with at least {a.min_rounds} rounds: {df.height}.",
           "These samples are small (a few maps each), so read this as a comparison of two metrics, "
           "not as a verdict on players.", "",
           f"- Rank correlation between the two rankings: **{corr('wpr', 'kpr'):.2f}**",
           f"- Median rank difference: {df['move'].abs().median():.0f} places out of {df.height}", "",
           "## What explains the differences", "",
           "Rank correlation between each factor and the places a player gains under WPA:", "",
           "| Factor | Correlation |", "|---|---:|"]
    out += [f"| {label} | {corr('move', col):+.2f} |" for label, col in why]
    out += ["", "## Top 10 by WPA per round", "", *head, *[line(r) for r in df.head(10).iter_rows(named=True)],
            "", "## Rank much higher by WPA than by kills", "", *head,
            *[line(r) for r in df.sort("move", descending=True).head(6).iter_rows(named=True)],
            "", "## Rank much lower by WPA than by kills", "", *head,
            *[line(r) for r in df.sort("move").head(6).iter_rows(named=True)]]
    a.report.write_text("\n".join(out) + "\n")
    print("\n".join(out))
    print("largest accounting error on any test map:", np.max([e for _, e in res]))


if __name__ == "__main__":
    main()
