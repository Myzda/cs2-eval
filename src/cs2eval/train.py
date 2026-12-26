"""Train and evaluate the win-probability model, and write reports/model.md."""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import plotly.graph_objects as go
import polars as pl
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from .geometry import Geometry
from .model import ASSETS, CATEGORICAL, WinProbModel, encode, logit, sigmoid
from .state import FEATURES, LOADOUT

NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
# More of these can only help the side that has them, so WP must not move the other way.
# Without this, noise can make a kill look bad for the killer.
_GOOD = ["alive", "hp", "armor", "equip", "helmets", *LOADOUT]
MONOTONE = {**{f"t_{f}": 1 for f in _GOOD}, **{f"ct_{f}": -1 for f in _GOOD}, "ct_defusers": -1,
            "defusing": -1, "defuse_secs_spare": -1}
GRID = [dict(num_leaves=n, min_child_samples=m, learning_rate=0.08)
        for n in (7, 15, 31) for m in (200, 1000)]


def newest_matches(df: pl.DataFrame, share: float) -> tuple[pl.DataFrame, pl.DataFrame]:
    """(older, newest share) by HLTV match id, which grows over time. Matches stay whole."""
    ids = sorted(df["match_id"].unique(), key=int)
    new = pl.Series(ids[int(len(ids) * (1 - share)):], dtype=pl.String).implode()
    is_new = pl.col("match_id").is_in(new)
    return df.filter(~is_new), df.filter(is_new)


def params(cfg: dict, monotone: bool = True) -> dict:
    p = dict(objective="binary", verbosity=-1, seed=7, deterministic=True, force_col_wise=True,
             num_threads=4, feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1,
             lambda_l2=5.0, **cfg)
    if monotone:
        p |= dict(monotone_constraints=[MONOTONE.get(f, 0) for f in FEATURES],
                  monotone_constraints_method="basic")
    return p


def dataset(x, y=None, ref=None):
    return lgb.Dataset(x, y, reference=ref, feature_name=FEATURES,
                       categorical_feature=CATEGORICAL, free_raw_data=False)


def cross_validate(x, y, groups, cfg, monotone=True, folds=4) -> tuple[float, int]:
    data = dataset(x, y)
    splits = list(GroupKFold(folds, shuffle=True, random_state=7).split(x, y, groups))
    res = lgb.cv(params(cfg, monotone), data, num_boost_round=900, folds=splits,
                 callbacks=[lgb.early_stopping(40, verbose=False)])
    curve = res["valid binary_logloss-mean"]
    return float(curve[-1]), len(curve)


def ece(y, p, bins=20) -> float:
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return sum(abs(y[idx == b].mean() - p[idx == b].mean()) * (idx == b).mean()
               for b in range(bins) if (idx == b).any())


def scores(y, p) -> dict:
    return {"log_loss": log_loss(y, p), "brier": brier_score_loss(y, p),
            "auc": roc_auc_score(y, p), "ece": ece(y, p)}


def fit_platt(p, y) -> tuple[float, float]:
    lr = LogisticRegression(C=1e6).fit(logit(p).reshape(-1, 1), y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def match_bootstrap(test: pl.DataFrame, y, p_base, p_main, n=1000) -> dict:
    """95% interval for main minus baseline, resampling whole matches."""
    rng = np.random.default_rng(7)
    ids = test["match_id"].to_numpy()
    names, inv = np.unique(ids, return_inverse=True)
    ll = lambda p: -(y * np.log(p) + (1 - y) * np.log(1 - p))
    size = np.bincount(inv).astype(float)
    draws = rng.multinomial(len(names), np.ones(len(names)) / len(names), size=n)
    out = {}
    for name, diff in (("log_loss", ll(p_main) - ll(p_base)),
                       ("brier", (p_main - y) ** 2 - (p_base - y) ** 2)):
        boot = draws @ np.bincount(inv, diff) / (draws @ size)
        out[name] = [float(diff.mean()), *np.quantile(boot, [0.025, 0.975]).tolist()]
    return out


def calibration_plot(y, preds: dict, path: Path) -> None:
    fig = go.Figure(go.Scatter(x=[0, 1], y=[0, 1], mode="lines", name="perfect",
                               line=dict(color="#9c9c9c", width=1, dash="dot")))
    for (name, p), color in zip(preds.items(), ("#257de0", "#f47230")):
        idx = np.minimum((p * 20).astype(int), 19)
        b = [k for k in range(20) if (idx == k).sum() >= 50]
        fig.add_scatter(x=[p[idx == k].mean() for k in b], y=[y[idx == k].mean() for k in b],
                        mode="lines+markers", name=name, line=dict(color=color, width=2),
                        marker=dict(size=8, line=dict(width=2, color="white")))
    fig.update_layout(title="Calibration on the test set (20 bins)", template="simple_white",
                      width=760, height=620, font=dict(family="sans-serif", color="#191919"),
                      legend=dict(x=0.02, y=0.98))
    fig.update_xaxes(title="predicted chance that T wins the round", range=[0, 1], tickformat=".0%")
    fig.update_yaxes(title="rounds T actually won", range=[0, 1], tickformat=".0%")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.write_image(path, scale=2)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    a = ap.parse_args()
    df = pl.read_parquet(a.data / "states.parquet")
    geo = Geometry.load(ASSETS / "geometry.parquet")
    train, test = df.filter(pl.col("split") == "train"), df.filter(pl.col("split") == "test")
    assert train["match_id"].cast(pl.Int64).max() < test["match_id"].cast(pl.Int64).min()
    cats = {c: sorted(train[c].unique().to_list()) for c in CATEGORICAL}
    xtr, ytr = encode(train, cats), train["t_win"].to_numpy().astype(float)
    xte, yte = encode(test, cats), test["t_win"].to_numpy().astype(float)

    # Baseline 1: the map's T win rate, per round, from training data.
    rates = (train.unique(["map_id", "round_num"]).group_by("map_name")
             .agg(pl.col("t_win").mean().alias("p")))
    overall = float(train.unique(["map_id", "round_num"])["t_win"].mean())
    p_map = (test.select("map_name").join(rates, on="map_name", how="left", maintain_order="left")
             ["p"].fill_null(overall).to_numpy())
    # Baseline 2: logistic regression on the same features.
    prep = ColumnTransformer([
        ("num", make_pipeline(SimpleImputer(), StandardScaler()), NUMERIC),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL)])
    logreg = make_pipeline(prep, LogisticRegression(max_iter=1000)).fit(
        train.select(FEATURES).to_pandas(), ytr)
    p_lr = logreg.predict_proba(test.select(FEATURES).to_pandas())[:, 1]

    groups = train["match_id"].to_numpy()
    cv = []
    for cfg in GRID:
        loss, rounds = cross_validate(xtr, ytr, groups, cfg)
        cv.append((loss, rounds, cfg))
        print(f"cv {cfg} logloss={loss:.4f} trees={rounds}", flush=True)
    best_loss, best_rounds, best = min(cv, key=lambda t: t[0])
    free_loss, _ = cross_validate(xtr, ytr, groups, best, monotone=False)

    # Calibration check on the newest 15% of training matches, which this model has not seen.
    fit, held = newest_matches(train, 0.15)
    early = lgb.train(params(best), dataset(encode(fit, cats), fit["t_win"].to_numpy()), best_rounds)
    p_held, y_held = early.predict(encode(held, cats)), held["t_win"].to_numpy().astype(float)
    ids = held["match_id"].to_numpy()
    p_cal = np.empty_like(p_held)
    for tr, va in GroupKFold(5, shuffle=True, random_state=7).split(p_held, y_held, ids):
        k, b = fit_platt(p_held[tr], y_held[tr])
        p_cal[va] = sigmoid(k * logit(p_held[va]) + b)
    raw_ll, cal_ll = log_loss(y_held, p_held), log_loss(y_held, p_cal)
    use_platt = cal_ll < raw_ll - 0.0005
    if use_platt:
        booster, platt = early, fit_platt(p_held, y_held)
    else:
        booster, platt = lgb.train(params(best), dataset(xtr, ytr), best_rounds), None

    model = WinProbModel(booster, cats, geo, platt, {
        "trained_on": "professional CS2 matches", "train_matches": train["match_id"].n_unique(),
        "train_maps": train["map_id"].n_unique(), "test_from": test["match_id"].min(),
        "params": best, "trees": best_rounds})
    p = model.predict(test)
    res = {"Map T win rate": scores(yte, p_map), "Logistic regression": scores(yte, p_lr),
           "LightGBM": scores(yte, p)}
    diffs = {"map T win rate": match_bootstrap(test, yte, p_map, p),
             "logistic regression": match_bootstrap(test, yte, p_lr, p)}
    model.info["test"] = {k: round(v, 4) for k, v in res["LightGBM"].items()}
    model.save(ASSETS)
    calibration_plot(yte, {"LightGBM": p, "logistic regression": p_lr},
                     a.reports / "figures/calibration.png")

    beats = all(res["LightGBM"][m] < res[b][m] for m in ("log_loss", "brier")
                for b in ("Map T win rate", "Logistic regression"))
    n = lambda d: (f"{d['match_id'].n_unique()} matches, {d['map_id'].n_unique()} maps, "
                   f"{d.unique(['map_id', 'round_num']).height:,} rounds, {d.height:,} states, "
                   f"HLTV match ids {d['match_id'].min()} to {d['match_id'].max()}")
    out = ["# Win-probability model", "", "Predicts P(T side wins the round) from one game state.", "",
           f"- Training: {n(train)}", f"- Test: {n(test)}",
           "- Every test match is newer than every training match, and no match is in both sets.", "",
           "## Results on the test set", "",
           "| Model | Log loss | Brier | AUC | Calibration error |", "|---|---:|---:|---:|---:|"]
    out += [f"| {k} | {v['log_loss']:.4f} | {v['brier']:.4f} | {v['auc']:.4f} | {v['ece']:.4f} |"
            for k, v in res.items()]
    out += ["", "Lower is better except for AUC. Calibration error is the average gap between "
            "predicted and actual win rate over 20 bins.", "",
            f"**Main model beats both baselines on log loss and Brier score: {'yes' if beats else 'NO'}.**",
            "", "LightGBM minus baseline, with 95% intervals from resampling whole test matches "
            "(negative means LightGBM is better):", "",
            "| Baseline | Log loss | Brier |", "|---|---|---|"]
    f = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
    out += [f"| {k} | {f(v['log_loss'])} | {f(v['brier'])} |" for k, v in diffs.items()]
    out += ["", "## Calibration", "", "![Calibration](figures/calibration.png)", "",
            f"On the newest 15% of training matches, log loss was {raw_ll:.4f} uncalibrated and "
            f"{cal_ll:.4f} with cross-validated Platt scaling. "
            + ("Platt scaling is used." if use_platt else
               "That is not a useful gain, so no calibration step is used and the final model is "
               "refitted on all training matches."),
            "", "## Tuning", "", "Four-fold cross-validation on the training set, grouped by match.", "",
            "| Leaves | Min rows per leaf | Trees | CV log loss |", "|---:|---:|---:|---:|"]
    out += [f"| {c['num_leaves']} | {c['min_child_samples']} | {r} | {l:.4f}"
            f"{' (chosen)' if c is best else ''} |" for l, r, c in cv]
    out += ["", "Monotone constraints keep alive players, HP, armor, equipment, helmets, defusers and grenades "
            f"from ever hurting the side that has them. CV log loss is {best_loss:.4f} with them and "
            f"{free_loss:.4f} without.", "", "## Test log loss by map", "",
            "| Map | States | LightGBM | Logistic regression | Map T win rate |", "|---|---:|---:|---:|---:|"]
    maps = test["map_name"].to_numpy()
    for m in sorted(set(maps)):
        i = maps == m
        out.append(f"| {m} | {i.sum():,} | " + " | ".join(
            f"{log_loss(yte[i], q[i], labels=[0, 1]):.4f}" for q in (p, p_lr, p_map)) + " |")
    out += ["", "## Test results by moment in the round", "",
            "| Moment | States | LightGBM log loss | LightGBM AUC |", "|---|---:|---:|---:|"]
    s, planted = test["secs_since_freeze"].to_numpy(), test["bomb_planted"].to_numpy() == 1
    for name, i in (("Freeze end", test["kind"].to_numpy() == "start"),
                    ("First 30 s, no plant", (s < 30) & ~planted),
                    ("After 30 s, no plant", (s >= 30) & ~planted), ("Bomb planted", planted)):
        out.append(f"| {name} | {i.sum():,} | {log_loss(yte[i], p[i]):.4f} | {roc_auc_score(yte[i], p[i]):.4f} |")
    gain = booster.feature_importance("gain")
    out += ["", "## What the model uses most", "", "| Feature | Share of gain |", "|---|---:|"]
    out += [f"| {FEATURES[i]} | {gain[i] / gain.sum():.1%} |" for i in np.argsort(-gain)[:15]]
    (a.reports / "model.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[9:22]))
    if not beats:
        raise SystemExit("The main model does not beat both baselines.")


if __name__ == "__main__":
    main()
