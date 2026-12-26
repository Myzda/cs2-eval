"""Which groups of context features earn their place in the round model?

Judged by five-fold cross-validation on the training matches: every match is predicted by a
model that has not seen it. One group is added at a time, in a fixed order, and stays only if
the improvement holds when whole matches are resampled. The test set is never opened."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from .context import GROUPS
from .model import CATEGORICAL
from .state import BASE
from .train import MONOTONE, match_bootstrap

CONFIG = dict(num_leaves=31, min_child_samples=1000, learning_rate=0.06)
ORDER = ["trading", "guns", "utility", "positioning", "spread", "information", "round_type", "economy",
         "spread_simple", "guns_simple", "utility_simple"]


def matrix(df: pl.DataFrame, features: list[str], cats: dict) -> np.ndarray:
    cols = [df[f].replace_strict({c: i for i, c in enumerate(cats[f])}, default=None, return_dtype=pl.Float32)
            if f in CATEGORICAL else df[f].cast(pl.Float32) for f in features]
    return np.column_stack([c.to_numpy() for c in cols]).astype(np.float32)


def out_of_fold(df: pl.DataFrame, features: list[str], cats: dict, folds: list) -> tuple[np.ndarray, int]:
    x, y = matrix(df, features, cats), df["t_win"].to_numpy().astype(float)
    p = dict(objective="binary", verbosity=-1, seed=7, deterministic=True, force_col_wise=True, num_threads=4,
             feature_fraction=0.7, bagging_fraction=0.8, bagging_freq=1, lambda_l2=5.0,
             monotone_constraints=[MONOTONE.get(f, 0) for f in features], **CONFIG)
    data = lgb.Dataset(x, y, feature_name=features, categorical_feature=[f for f in CATEGORICAL if f in features],
                       free_raw_data=False)
    cv = lgb.cv(p, data, 600, folds=folds, return_cvbooster=True, callbacks=[lgb.early_stopping(25, verbose=False)])
    trees = len(cv["valid binary_logloss-mean"])
    out = np.empty(len(y))
    for (_, va), b in zip(folds, cv["cvbooster"].boosters):
        out[va] = b.predict(x[va], num_iteration=trees)
    return out, trees


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--report", type=Path, default=Path("reports/features.md"))
    a = ap.parse_args()
    df = pl.scan_parquet(a.data / "states.parquet").filter(pl.col("split") == "train").collect()
    cats = {c: sorted(df[c].unique().to_list()) for c in CATEGORICAL}
    y = df["t_win"].to_numpy().astype(float)
    folds = list(GroupKFold(5, shuffle=True, random_state=7).split(y, y, df["match_id"].to_numpy()))
    held = df.select("match_id")
    run = lambda groups: out_of_fold(df, BASE + [f for g in groups for f in GROUPS[g]], cats, folds)

    kept: list[str] = []
    best, trees = run(kept)
    start = best
    print(f"base {log_loss(y, best):.4f} ({trees} trees)", flush=True)
    rows = []
    for g in ORDER:
        p, trees = run([*kept, g])
        d, lo, hi = match_bootstrap(held, y, best, p)["log_loss"]
        keep = hi < 0
        rows.append((g, len(GROUPS[g]), log_loss(y, p), d, lo, hi, keep))
        print(f"+{g}: {log_loss(y, p):.4f} {d:+.4f} [{lo:+.4f}, {hi:+.4f}] {'KEEP' if keep else 'drop'} ({trees} trees)", flush=True)
        if keep:
            kept, best = [*kept, g], p
    # What is lost without each kept group, now that the others are there?
    without = []
    for g in kept if len(kept) > 1 else []:
        p, _ = run([k for k in kept if k != g])
        d, lo, hi = match_bootstrap(held, y, best, p)["log_loss"]
        without.append((g, d, lo, hi))
        print(f"without {g}: {d:+.4f} [{lo:+.4f}, {hi:+.4f}]", flush=True)
    d, lo, hi = match_bootstrap(held, y, start, best)["log_loss"]
    print("KEPT", kept, f"total {d:+.4f} [{lo:+.4f}, {hi:+.4f}]")
    name = lambda g: g.replace("_", " ").capitalize()
    out = ["# Which feature groups help", "",
           f"Five-fold cross-validation on {df['match_id'].n_unique()} training matches ({df.height:,} states). "
           "The test set is not used. Lower log loss is better.", "",
           "One group is added at a time and stays only if the whole 95% interval, from resampling "
           "matches, is below zero.", "", f"Starting point: **{log_loss(y, start):.4f}**", "",
           "| Added group | Features | Log loss | Change | 95% interval | Kept |", "|---|---:|---:|---:|---|---|"]
    out += [f"| {name(g)} | {n} | {l:.4f} | {d:+.4f} | {lo:+.4f} to {hi:+.4f} | {'yes' if k else 'no'} |"
            for g, n, l, d, lo, hi, k in rows]
    out += ["", f"All kept groups together: **{log_loss(y, best):.4f}**, a change of {d:+.4f} ({lo:+.4f} to {hi:+.4f})."]
    if without:
        out += ["", "## Leaving one kept group out", "", "A positive change means the model gets worse without it.", "",
                "| Left out | Change | 95% interval |", "|---|---:|---|"]
        out += [f"| {name(g)} | {d:+.4f} | {lo:+.4f} to {hi:+.4f} |" for g, d, lo, hi in without]
    a.report.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
