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

from .context import DIRECTION
from .geometry import Geometry
from .matchwin import MatchModel
from .model import ASSETS, CATEGORICAL, WinProbModel, blend, encode, logit, sigmoid
from .network import Network
from .state import FEATURES, LOADOUT

USED = "LightGBM and network averaged (used)"
NETWORKS = 3  # networks averaged in the shipped model
NUMERIC = [f for f in FEATURES if f not in CATEGORICAL]
# More of these can only help the side that has them, so WP must not move the other way.
# Without this, noise can make a kill look bad for the killer.
_GOOD = ["alive", "hp", "armor", "equip", "helmets", *LOADOUT]
MONOTONE = {**{f"t_{f}": 1 for f in _GOOD}, **{f"ct_{f}": -1 for f in _GOOD}, "ct_defusers": -1,
            "defusing": -1, "defuse_secs_spare": -1,
            **DIRECTION}
GRID = [dict(num_leaves=n, min_child_samples=m, learning_rate=0.08)
        for n, m in ((15, 1000), (31, 1000), (63, 1000), (127, 1000))]
MATCH_INPUTS = ["t_score", "ct_score", "t_power_win", "t_power_lose", "ct_power_win", "ct_power_lose", "t_money",
                "ct_money", "t_equip", "ct_equip", "t_loss_streak", "ct_loss_streak"]
COLUMNS = list(dict.fromkeys(["match_id", "map_id", "split", "round_num", "tick", "kind", "t_win", "t_match_win",
                              *MATCH_INPUTS, *FEATURES]))
LINEAR_ROWS = 600_000  # enough for the simple baseline, which would need several copies of the data


def matrix(df: pl.DataFrame, cats: dict) -> np.ndarray:
    """encode() in half the memory. The states are stored with this precision, so nothing is lost."""
    step = 200_000
    return np.concatenate([encode(df[i:i + step], cats).astype(np.float32) for i in range(0, max(len(df), 1), step)])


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


def out_of_fold(train: pl.DataFrame, x, cats: dict, cfg: dict, trees: int) -> tuple[np.ndarray, np.ndarray]:
    """Trees' predictions and the network's log odds for every training state, from models that
    did not see the match."""
    y = train["t_win"].to_numpy().astype(float)
    folds = list(GroupKFold(5, shuffle=True, random_state=7).split(x, y, train["match_id"].to_numpy()))
    p, z = np.empty(len(y)), np.empty(len(y))
    for tr, va in folds:
        p[va] = lgb.train(params(cfg), dataset(x[tr], y[tr]), trees).predict(x[va])
    for (_, va), net in zip(folds, Network.fit_many(train, [tr for tr, _ in folds], cats)):
        z[va] = net.logit(train[va])
    return p, z


def fit_match_model(train: pl.DataFrame, test: pl.DataFrame, p: np.ndarray, p_test: np.ndarray,
                    report: Path) -> MatchModel:
    """Fit the map-winning model on training matches and write reports/match_model.md.

    p: round predictions for the training states, made by models that did not see the match."""
    known = train["t_match_win"].is_not_null().to_numpy()
    df, p = train.filter(known), p[known]
    won = df["t_match_win"].to_numpy().astype(float)
    weigh = lambda d: (1 / pl.Series(d.select(pl.len().over("map_id"))["len"])).to_numpy()  # each map counts the same
    rounds = df.unique(["map_id", "round_num"])
    overall = float(rounds["t_win"].mean())
    # Side balance per map, pulled towards the average by 200 imaginary rounds.
    sides = {m: (w + 200 * overall) / (n + 200) for m, w, n in rounds.group_by("map_name").agg(
        pl.col("t_win").sum(), n=pl.len()).sort("map_name").iter_rows()}
    model = MatchModel(sides).fit(df, p, won, weigh(df))

    keep = test["t_match_win"].is_not_null().to_numpy()
    t, pt = test.filter(keep), p_test[keep]
    yt, w = t["t_match_win"].to_numpy().astype(float), weigh(t)
    br = model.branches(t)
    # A free-form model on the same information, to see whether the formula misses something.
    mat = lambda d, q: np.column_stack([d.select(MATCH_INPUTS).to_numpy(), q, model.predict(d, q)])
    ids = df["match_id"].to_numpy()
    free = dict(objective="binary", verbosity=-1, seed=7, num_leaves=7, min_child_samples=4000, learning_rate=0.03,
                lambda_l2=20.0, num_threads=4)
    cv = lgb.cv(free, lgb.Dataset(mat(df, p), won, weight=weigh(df)), 400, callbacks=[lgb.early_stopping(30, verbose=False)],
                folds=list(GroupKFold(4, shuffle=True, random_state=7).split(p, won, ids)))
    best = len(cv["valid binary_logloss-mean"])
    lgbm = lgb.train(free, lgb.Dataset(mat(df, p), won, weight=weigh(df)), best).predict(mat(t, pt))
    level = np.full(len(pt), 0.5)
    score = MatchModel(sides).fit(df, np.full(len(p), overall), won, weigh(df), economy=False)
    no_eco = MatchModel(sides).fit(df, p, won, weigh(df), economy=False)
    preds = {
        "Always 50%": level,
        "Score only": score.combine(br, np.full(len(pt), overall)),
        "Score and current round": no_eco.combine(br, pt),
        "Score, current round and economy (used)": model.combine(br, pt),
        "Free-form LightGBM on the same information": lgbm}
    clip = lambda q: np.clip(q, 1e-6, 1 - 1e-6)
    ll = lambda q: -(yt * np.log(clip(q)) + (1 - yt) * np.log(1 - clip(q)))
    used = "Score, current round and economy (used)"
    rng = np.random.default_rng(7)
    names, inv = np.unique(t["match_id"].to_numpy(), return_inverse=True)
    draws = rng.multinomial(len(names), np.ones(len(names)) / len(names), size=2000)
    size = np.bincount(inv, w)

    def versus(q):
        d = (ll(preds[used]) - ll(q)) * w
        boot = draws @ np.bincount(inv, d) / (draws @ size)
        return d.sum() / w.sum(), *np.quantile(boot, [0.025, 0.975])

    out = ["# Chance of winning the map", "",
           f"Fitted on {df['map_id'].n_unique()} training maps, tested on {t['map_id'].n_unique()} newer maps "
           f"({len(names)} matches). Every map counts the same.", "",
           f"- An advantage counts {model.alpha:.2f} times what it would between two equal teams (in log odds).",
           f"- Being able to bring $5,000 more gear into the next round turns an even round into "
           f"{sigmoid(5 * model.beta):.0%}. This number also stands in for the rounds after that one.", "",
           "| Model | Log loss | Brier | Used model minus this one (95% interval) |", "|---|---:|---:|---|"]
    for k, q in preds.items():
        d = "" if k == used else "{:+.4f} [{:+.4f}, {:+.4f}]".format(*versus(q))
        out.append(f"| {k} | {np.average(ll(q), weights=w):.4f} | {np.average((q - yt) ** 2, weights=w):.4f} | {d} |")
    q = preds[used]
    out += ["", "## Calibration on the test maps", "", "| Predicted | Average prediction | Won | States | Maps |", "|---|---:|---:|---:|---:|"]
    ids = t["map_id"].to_numpy()
    for lo in np.arange(0, 1, 0.1):
        i = (q >= lo) & (q < lo + 0.1 if lo < 0.89 else q <= 1)
        if i.any():
            out.append(f"| {lo:.0%} to {lo + 0.1:.0%} | {np.average(q[i], weights=w[i]):.0%} | {np.average(yt[i], weights=w[i]):.0%} "
                       f"| {i.sum():,} | {len(set(ids[i]))} |")
    report.write_text("\n".join(out) + "\n")
    print("\n".join(out[4:14]))
    model.info = {"maps": df["map_id"].n_unique(), "test_log_loss": round(float(np.average(ll(q), weights=w)), 4)}
    return model


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data", type=Path, default=Path("data"))
    ap.add_argument("--reports", type=Path, default=Path("reports"))
    a = ap.parse_args()
    df = pl.read_parquet(a.data / "states.parquet", columns=COLUMNS)
    geo = Geometry.load(ASSETS / "geometry.parquet")
    train, test, earlier = (df.filter(pl.col("split") == s) for s in ("train", "newest", "test"))
    del df
    if test.is_empty():  # without the CounterStrike-25K matches
        test, earlier = earlier, test
    assert train["match_id"].cast(pl.Int64).max() < test["match_id"].cast(pl.Int64).min()
    assert not set(train["match_id"]) & set(earlier["match_id"])
    cats = {c: sorted(train[c].unique().to_list()) for c in CATEGORICAL}
    xtr, ytr = matrix(train, cats), train["t_win"].to_numpy().astype(float)
    xte, yte = matrix(test, cats), test["t_win"].to_numpy().astype(float)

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
    some = train.sample(min(LINEAR_ROWS, len(train)), seed=7)
    logreg = make_pipeline(prep, LogisticRegression(max_iter=1000)).fit(
        some.select(FEATURES).to_pandas(), some["t_win"].to_numpy().astype(float))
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
    del some
    early = lgb.train(params(best), dataset(matrix(fit, cats), fit["t_win"].to_numpy()), best_rounds)
    p_held = blend(early.predict(matrix(held, cats)), Network.fit(fit, cats).logit(held))
    y_held = held["t_win"].to_numpy().astype(float)
    ids = held["match_id"].to_numpy()
    p_cal = np.empty_like(p_held)
    for tr, va in GroupKFold(5, shuffle=True, random_state=7).split(p_held, y_held, ids):
        k, b = fit_platt(p_held[tr], y_held[tr])
        p_cal[va] = sigmoid(k * logit(p_held[va]) + b)
    raw_ll, cal_ll = log_loss(y_held, p_held), log_loss(y_held, p_cal)
    use_platt = cal_ll < raw_ll - 0.0005
    platt = fit_platt(p_held, y_held) if use_platt else None
    booster = lgb.train(params(best), dataset(xtr, ytr), best_rounds)
    network = Network.fit(train, cats, seeds=NETWORKS)

    model = WinProbModel(booster, cats, geo, platt, {
        "trained_on": "professional CS2 matches", "train_matches": train["match_id"].n_unique(),
        "train_maps": train["map_id"].n_unique(), "test_from": test["match_id"].min(),
        "params": best, "trees": best_rounds, "networks": NETWORKS}, network=network)
    p, p_trees, p_net = model.predict(test), booster.predict(xte), sigmoid(network.logit(test))
    res = {"Map T win rate": scores(yte, p_map), "Logistic regression": scores(yte, p_lr),
           "LightGBM alone": scores(yte, p_trees), "Neural network alone": scores(yte, p_net),
           "LightGBM and network averaged (used)": scores(yte, p)}
    diffs = {"map T win rate": match_bootstrap(test, yte, p_map, p),
             "logistic regression": match_bootstrap(test, yte, p_lr, p),
             "LightGBM alone": match_bootstrap(test, yte, p_trees, p)}
    y_old, old = earlier["t_win"].to_numpy().astype(float), {}
    if len(y_old):
        t, z = booster.predict(matrix(earlier, cats)), network.logit(earlier)
        old = {"LightGBM alone": scores(y_old, t), "Neural network alone": scores(y_old, sigmoid(z)),
               "LightGBM and network averaged (used)": scores(y_old, model.predict(earlier))}
    model.info["test"] = {k: round(v, 4) for k, v in res[USED].items()}
    model.save(ASSETS)
    t_cv, z_cv = out_of_fold(train, xtr, cats, best, best_rounds)
    b_cv = blend(t_cv, z_cv)
    cv_gain = match_bootstrap(train, ytr, t_cv, b_cv)["log_loss"]
    fit_match_model(train, test, b_cv, p, a.reports / "match_model.md").save(ASSETS)
    calibration_plot(yte, {"model": p, "logistic regression": p_lr},
                     a.reports / "figures/calibration.png")

    beats = all(res[USED][m] < res[b][m] for m in ("log_loss", "brier")
                for b in ("Map T win rate", "Logistic regression"))
    n = lambda d: (f"{d['match_id'].n_unique()} matches, {d['map_id'].n_unique()} maps, "
                   f"{d.unique(['map_id', 'round_num']).height:,} rounds, {d.height:,} states, "
                   f"HLTV match ids {d['match_id'].min()} to {d['match_id'].max()}")
    out = ["# Win-probability model", "", "Predicts P(T side wins the round) from one game state.", "",
           f"- Training: {n(train)}", f"- Test: {n(test)}",
           "- Every test match is newer than every training match, and no match is in two sets.", "",
           "## Results on the test set", "",
           "| Model | Log loss | Brier | AUC | Calibration error |", "|---|---:|---:|---:|---:|"]
    out += [f"| {k} | {v['log_loss']:.4f} | {v['brier']:.4f} | {v['auc']:.4f} | {v['ece']:.4f} |"
            for k, v in res.items()]
    out += ["", "Lower is better except for AUC. Calibration error is the average gap between "
            "predicted and actual win rate over 20 bins.", "",
            f"**Main model beats both baselines on log loss and Brier score: {'yes' if beats else 'NO'}.**",
            "", "Used model minus the other, with 95% intervals from resampling whole test matches "
            "(negative means the used model is better):", "",
            "| Compared with | Log loss | Brier |", "|---|---|---|"]
    f = lambda t: f"{t[0]:+.4f} [{t[1]:+.4f}, {t[2]:+.4f}]"
    out += [f"| {k} | {f(v['log_loss'])} | {f(v['brier'])} |" for k, v in diffs.items()]
    if old:
        out += ["", "## Results on the earlier test", "",
                f"The tournament matches that earlier versions were tested on: {n(earlier)}. They are not newer than all "
                "training matches, but none of them is in the training set.", "",
                "| Model | Log loss | Brier | AUC | Calibration error |", "|---|---:|---:|---:|---:|"]
        out += [f"| {k} | {v['log_loss']:.4f} | {v['brier']:.4f} | {v['auc']:.4f} | {v['ece']:.4f} |"
                for k, v in old.items()]
    out += ["", "## Calibration", "", "![Calibration](figures/calibration.png)", "",
            f"On the newest 15% of training matches, log loss was {raw_ll:.4f} uncalibrated and "
            f"{cal_ll:.4f} with cross-validated Platt scaling. "
            + ("Platt scaling is used." if use_platt else
               "That is not a useful gain, so no calibration step is used and the final model is "
               "refitted on all training matches."),
            "", "## The neural network", "",
            f"Averaging LightGBM with a small neural network was decided on training matches only, by five-fold "
            f"cross-validation: log loss {log_loss(ytr, t_cv):.4f} for LightGBM, {log_loss(ytr, sigmoid(z_cv)):.4f} for the "
            f"network and {log_loss(ytr, b_cv):.4f} for the average. That is {f(cv_gain)} against LightGBM.",
            "", "## Tuning LightGBM", "", "Four-fold cross-validation on the training set, grouped by match.", "",
            "| Leaves | Min rows per leaf | Trees | CV log loss |", "|---:|---:|---:|---:|"]
    out += [f"| {c['num_leaves']} | {c['min_child_samples']} | {r} | {l:.4f}"
            f"{' (chosen)' if c is best else ''} |" for l, r, c in cv]
    out += ["", "Monotone constraints keep alive players, HP, armor, equipment, helmets, defusers and grenades "
            f"from ever hurting the side that has them. CV log loss is {best_loss:.4f} with them and "
            f"{free_loss:.4f} without.", "", "## Test log loss by map", "",
            "| Map | States | Used model | Logistic regression | Map T win rate |", "|---|---:|---:|---:|---:|"]
    maps = test["map_name"].to_numpy()
    for m in sorted(set(maps)):
        i = maps == m
        out.append(f"| {m} | {i.sum():,} | " + " | ".join(
            f"{log_loss(yte[i], q[i], labels=[0, 1]):.4f}" for q in (p, p_lr, p_map)) + " |")
    out += ["", "## Test results by moment in the round", "",
            "| Moment | States | Log loss | AUC |", "|---|---:|---:|---:|"]
    s, planted = test["secs_since_freeze"].to_numpy(), test["bomb_planted"].to_numpy() == 1
    for name, i in (("Freeze end", test["kind"].to_numpy() == "start"),
                    ("First 30 s, no plant", (s < 30) & ~planted),
                    ("After 30 s, no plant", (s >= 30) & ~planted), ("Bomb planted", planted)):
        out.append(f"| {name} | {i.sum():,} | {log_loss(yte[i], p[i]):.4f} | {roc_auc_score(yte[i], p[i]):.4f} |")
    gain = booster.feature_importance("gain")
    out += ["", "## What LightGBM uses most", "", "| Feature | Share of gain |", "|---|---:|"]
    out += [f"| {FEATURES[i]} | {gain[i] / gain.sum():.1%} |" for i in np.argsort(-gain)[:15]]
    (a.reports / "model.md").write_text("\n".join(out) + "\n")
    print("\n".join(out[9:22]))
    if not beats:
        raise SystemExit("The main model does not beat both baselines.")


if __name__ == "__main__":
    main()
