"""Which features help, and would more data help? Cross-validated on training matches only."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl
from sklearn.metrics import log_loss
from sklearn.model_selection import GroupKFold

from .model import CATEGORICAL, WinProbModel
from .state import FEATURES, LOADOUT
from .train import matrix, params

GROUPS = {
    "Walking distances and players near sites": [f for f in FEATURES if "_dist_" in f and "bomb" not in f or "_near_" in f],
    "Bomb position before the plant": [f for f in FEATURES if f.startswith("bomb_d")],
    "Grenades": [f"{s}_{g}" for s in ("t", "ct") for g in LOADOUT[:4]],
    "Primary weapons": [f"{s}_{g}" for s in ("t", "ct") for g in LOADOUT[4:]],
}


def fit_predict(x, y, tr, va, keep, cfg, trees) -> np.ndarray:
    p = params(cfg)
    p["monotone_constraints"] = [p["monotone_constraints"][i] for i in keep]
    names = [FEATURES[i] for i in keep]
    data = lgb.Dataset(x[np.ix_(tr, keep)], y[tr], feature_name=names,
                       categorical_feature=[c for c in CATEGORICAL if c in names])
    return lgb.train(p, data, trees).predict(x[np.ix_(va, keep)])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--report", type=Path, default=Path("reports/ablation.md"))
    a = ap.parse_args()
    info = WinProbModel.load().info
    df = pl.scan_parquet(a.data / "states.parquet").filter(pl.col("split") == "train").select(
        "match_id", "t_win", *FEATURES).collect()
    x = matrix(df, {c: sorted(df[c].unique()) for c in CATEGORICAL})
    y, ids = df["t_win"].to_numpy().astype(float), df["match_id"].to_numpy()
    folds = list(GroupKFold(4, shuffle=True, random_state=7).split(x, y, ids))
    everything = list(range(len(FEATURES)))

    rng, matches = np.random.default_rng(7), np.unique(ids)
    third = rng.choice(matches, len(matches) // 3, replace=False)  # all matches would take hours
    few = np.isin(ids, third)

    def cv(keep) -> list[float]:
        return [log_loss(y[va[few[va]]], fit_predict(x, y, tr[few[tr]], va[few[va]], keep, info["params"], info["trees"]))
                for tr, va in folds]

    full = cv(everything)
    rows = []
    new = set(sum(GROUPS.values(), []))
    for name, cols in [*GROUPS.items(), ("All four groups", list(new))]:
        diff = np.array(cv([i for i in everything if FEATURES[i] not in cols])) - full
        rows.append((name, np.mean(full) + diff.mean(), diff))
        print(name, f"{diff.mean():+.4f}", flush=True)
    curve = []
    for share in (0.125, 0.25, 0.5, 1.0):
        losses, sizes = [], []
        for tr, va in folds:
            m = np.unique(ids[tr])
            use = rng.choice(m, int(len(m) * share), replace=False)
            part = tr[np.isin(ids[tr], use)]
            losses.append(log_loss(y[va], fit_predict(x, y, part, va, everything, info["params"], info["trees"])))
            sizes.append(len(use))
        curve.append((int(np.mean(sizes)), np.mean(losses)))
        print(share, curve[-1], flush=True)
    out = ["# What helps the model", "",
           "All numbers are four-fold cross-validated log loss on training matches, grouped by match. "
           "The test set is not used here. This is LightGBM alone, without the networks.", "",
           "## Leaving feature groups out", "",
           f"Tested on a random third of the matches ({len(third)}). With every group: **{np.mean(full):.4f}**. "
           "A positive change means the model gets worse without the group.", "",
           "| Left out | Log loss | Change | Worse in |", "|---|---:|---:|---:|"]
    out += [f"| {n} | {l:.4f} | {d.mean():+.4f} | {(d > 0).sum()} of 4 folds |" for n, l, d in rows]
    out += ["", "## Learning curve", "", "With every group, tested on all training matches.", "", "| Training matches | Log loss |", "|---:|---:|"]
    out += [f"| {n} | {l:.4f} |" for n, l in curve]
    a.report.write_text("\n".join(out) + "\n")


if __name__ == "__main__":
    main()
