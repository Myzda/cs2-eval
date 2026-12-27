"""How well the model does in matchmaking, next to the professional test matches. Run after
test_matchmaking.py. Writes reports/matchmaking.md. Needs the training extra."""

import json
from pathlib import Path

import numpy as np
import polars as pl
from sklearn.metrics import log_loss, roc_auc_score

from cs2eval.dataset import load_players
from cs2eval.model import WinProbModel, logit, sigmoid
from cs2eval.state import FEATURES
from cs2eval.train import ece, fit_platt

DATA = Path("data")
PRO = next((p for p in (DATA, DATA / "v3") if (p / "players.bin").exists()), DATA)
BANDS = [(0, 10_000), (10_000, 15_000), (15_000, 20_000), (20_000, 25_000), (25_000, 99_999)]
USE = ["match_id", "round_num", "kind", "t_win", "p", "p_trees", *FEATURES]


def losses(y, p):
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def interval(d: pl.DataFrame, value: np.ndarray) -> list[float]:
    """95% range of a mean over states, resampling whole matches."""
    inv = np.unique(d["match_id"].to_numpy(), return_inverse=True)[1]
    n, s, rng = np.bincount(inv), np.bincount(inv, value), np.random.default_rng(7)
    i = rng.integers(0, len(n), (2000, len(n)))
    return np.quantile(s[i].sum(1) / n[i].sum(1), [0.025, 0.975]).tolist()


def line(name: str, d: pl.DataFrame) -> str:
    y, p = d["t_win"].to_numpy().astype(float), d["p"].to_numpy()
    lo, hi = interval(d, losses(y, p))
    expected = -(p * np.log(p) + (1 - p) * np.log(1 - p)).mean()
    return (f"| {name} | {d['match_id'].n_unique()} | {log_loss(y, p):.4f} ({lo:.3f} to {hi:.3f}) | {expected:.4f} | "
            f"{((p > .5) == y).mean():.1%} | {roc_auc_score(y, p):.3f} | {ece(y, p):.3f} |")


HEAD = ["| | Maps | Log loss (95% range) | Expected by the model | Right winner | AUC | Calibration error |",
        "|---|---:|---:|---:|---:|---:|---:|"]


def recalibrated(d: pl.DataFrame, folds: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Predictions with a two-number correction, learned on the other matches."""
    y, p = d["t_win"].to_numpy().astype(float), d["p"].to_numpy()
    part = np.unique(d["match_id"].to_numpy(), return_inverse=True)[1] % folds
    out, fits = p.copy(), []
    for k in range(folds):
        a, b = fit_platt(p[part != k], y[part != k])
        fits.append((a, b))
        out[part == k] = sigmoid(a * logit(p[part == k]) + b)
    return out, np.mean(fits, 0)


def professional() -> pl.DataFrame:
    """The newest professional test matches. Takes minutes, so the predictions are kept."""
    done = DATA / "matchmaking" / "professional.parquet"
    if done.exists():
        return pl.read_parquet(done)
    split = pl.read_parquet(PRO / "states.parquet", columns=["split"])["split"]
    rows = np.flatnonzero((split == "newest").to_numpy())
    pro = pl.read_parquet(PRO / "states.parquet", columns=["map_id", "round_num", "kind", "t_win", *FEATURES])[rows]
    model, players = WinProbModel.load(), load_players(PRO)
    pro = pro.rename({"map_id": "match_id"}).with_columns(p=pl.Series(np.concatenate(
        [model.predict(pro[i:i + 20_000], players[rows[i:i + 20_000]]) for i in range(0, len(rows), 20_000)])))
    pro.write_parquet(done)
    return pro


def main() -> None:
    info = [json.loads(f.read_text()) for f in sorted((DATA / "matchmaking").glob("*.json"))]
    ok = [i for i in info if i["status"] == "ok"]
    mm = pl.concat([pl.read_parquet(DATA / "matchmaking" / f"{i['match']}.parquet", columns=USE) for i in ok])
    meta = pl.DataFrame({"match_id": [i["match"] for i in ok], "mode": [i["mode"] for i in ok],
                         "rating": [float(np.mean(i["ratings"])) if i["mode"] == "Premier" and len(i["ratings"]) >= 5
                                    else None for i in ok]}, schema_overrides={"rating": pl.Float64})
    mm = mm.join(meta, on="match_id", how="left", maintain_order="left")
    pro = professional()
    premier = mm.filter(pl.col("mode") == "Premier")
    out = ["# Matchmaking test", "", "The model learned only from professional matches. These are public Valve matchmaking demos from "
           "[dkmgaming/cs2-demos](https://huggingface.co/datasets/dkmgaming/cs2-demos). Nothing was trained or chosen on them.", "",
           f"- Demos: {len(info)}, used: {len(ok)}, " + ", ".join(
               f"{m}: {sum(i['mode'] == m for i in ok)}" for m in sorted({i["mode"] for i in ok})),
           f"- Rounds: {mm.unique(['match_id', 'round_num']).height:,}, game states: {mm.height:,}",
           f"- Different people: {len({p for i in ok for p in i['people']}):,}",
           "- The collector kept these demos to look at again and says that being included is not an accusation against anyone. "
           "Suspected cheaters may still be more common here than usual, and a few people are in many of the matches.",
           "- Rounds left out: " + (", ".join(f"{k} {v}" for k, v in sorted(
               pl.DataFrame([{"k": k, "v": v} for i in ok for k, v in i["dropped"].items()], schema={"k": pl.String, "v": pl.Int64})
               .group_by("k").agg(pl.col("v").sum()).iter_rows())) or "none"), "", *HEAD,
           line("Professional (newest test)", pro)]
    out += [line(m, mm.filter(pl.col("mode") == m)) for m in ("Premier", "Competitive") if (mm["mode"] == m).any()]
    out += ["", "## Premier by average rating", "", *HEAD]
    for lo, hi in BANDS:
        d = premier.filter((pl.col("rating") >= lo) & (pl.col("rating") < hi))
        if d["match_id"].n_unique() >= 5:
            out.append(line(f"{lo:,} to {hi:,}" if hi < 99_999 else f"{lo:,} and up", d))
    out += ["", "## By situation", "", "| | Professional | Matchmaking |", "|---|---:|---:|"]
    gap = pl.col("t_alive") - pl.col("ct_alive")
    for name, e in {"Round start": pl.col("kind") == "start", "Even numbers": gap == 0, "One player more": gap.abs() == 1,
                    "Two or more players more": gap.abs() >= 2, "After the plant": pl.col("bomb_planted") == 1,
                    "1 against 1": (pl.col("t_alive") == 1) & (pl.col("ct_alive") == 1)}.items():
        f = lambda d: log_loss(d["t_win"].to_numpy(), d["p"].to_numpy(), labels=[0, 1])
        out.append(f"| {name} | {f(pro.filter(e)):.4f} | {f(mm.filter(e)):.4f} |")
    out += ["", "## By map", "", "| Map | Maps | T wins, professional | T wins, matchmaking | Predicted at round start | Log loss |", "|---|---:|---:|---:|---:|---:|"]
    for m, n in mm.unique("match_id")["map_name"].value_counts(sort=True).iter_rows():
        d, start = mm.filter(pl.col("map_name") == m), pl.col("kind") == "start"
        q = pro.filter(start & (pl.col("map_name") == m))["t_win"].mean()
        out.append(f"| {m} | {n} | {'–' if q is None else f'{q:.1%}'} | {d.filter(start)['t_win'].mean():.1%} | {d.filter(start)['p'].mean():.1%} | "
                   f"{log_loss(d['t_win'].to_numpy(), d['p'].to_numpy(), labels=[0, 1]):.4f} |")
    y, p = mm["t_win"].to_numpy().astype(float), mm["p"].to_numpy()
    fixed, (slope, shift) = recalibrated(mm)
    lo, hi = interval(mm, losses(y, fixed) - losses(y, p))
    out += ["", "## Would a correction for matchmaking help?", "",
            f"A two-number correction (slope {slope:.3f}, shift {shift:+.3f}), learned on four fifths of these matches and tested on the "
            f"rest, changes the log loss by {log_loss(y, fixed) - log_loss(y, p):+.4f} ({lo:+.4f} to {hi:+.4f}). A slope of 1 and a shift of 0 mean "
            "that the percentages are already right; a slope under 1 means the model is too sure.", "",
            "| The model says T wins | T won | States |", "|---|---:|---:|"]
    for b in range(10):
        i = np.minimum((p * 10).astype(int), 9) == b
        out.append(f"| {p[i].mean():.1%} | {y[i].mean():.1%} | {i.sum():,} |")
    Path("reports/matchmaking.md").write_text("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
