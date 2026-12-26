"""Chance of winning the map, from the score, the economy and the current round.

For both ways the round can end, the score after it is worth what a fair coin-by-coin count of
the remaining rounds says, where the next round leans towards the team that can bring more
gear. The two are then weighted by the round model's win chance:

    P(map) = P(T wins round) * V(T wins it) + P(CT wins round) * V(CT wins it)

Everything is seen from the team that plays T right now."""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
import polars as pl
from scipy.optimize import minimize

from .model import ASSETS, logit, sigmoid

HALF, OT_HALF = 12, 3


def _swaps(played: int) -> bool:
    """Do the teams change sides (and lose their money) after this many rounds?"""
    if played <= 2 * HALF:
        return played in (HALF, 2 * HALF)
    return (played - 2 * HALF) % OT_HALF == 0


def _won(a: int, b: int) -> float | None:
    if a <= HALF and b <= HALF:
        return None
    if min(a, b) < HALF:
        return float(a > b)
    # overtime: first to 4 of 6 rounds, again and again
    base = HALF + OT_HALF * ((min(a, b) - HALF) // OT_HALF)
    return float(a > b) if max(a, b) == base + OT_HALF + 1 else None


@lru_cache(None)
def after(a: int, b: int, q: float) -> tuple[float, float] | float:
    """The score is now a-b, a being the team that just played T. A number once the map is
    over, else (chance for a to win the map if the team on T wins the next round, if CT wins it)
    turned to a's view: (a wins the next round, a loses it)."""
    w = _won(a, b)
    if w is not None:
        return w
    return value(a + 1, b, q, _swaps(a + b)), value(a, b + 1, q, _swaps(a + b))


@lru_cache(None)
def value(a: int, b: int, q: float, a_is_ct: bool) -> float:
    """Chance that team a wins the map at score a-b, all rounds equal except for the map's side
    balance q = P(T wins a round). a_is_ct: the side a played in the round that was just won."""
    w = _won(a, b)
    if w is not None:
        return w
    if a == b and a >= HALF and (a - HALF) % OT_HALF == 0:
        return 0.5
    ct = a_is_ct != _swaps(a + b)
    p = 1 - q if ct else q
    return p * value(a + 1, b, q, ct) + (1 - p) * value(a, b + 1, q, ct)


class MatchModel:
    """alpha: how much more an advantage counts than for two equal teams (the leader is usually
    better); beta: how much $1000 more gear moves the next round, in log odds."""

    def __init__(self, sides: dict[str, float], alpha: float = 1.0, beta: float = 0.0, info: dict | None = None):
        self.sides, self.alpha, self.beta, self.info = sides, alpha, beta, info or {}

    def branches(self, df: pl.DataFrame) -> tuple[np.ndarray, ...]:
        """For each result: (a wins the next round, a loses it, log odds that a wins it, gear lead)."""
        out = []
        for t_won, t_pow, ct_pow in ((1, "t_power_win", "ct_power_lose"), (0, "t_power_lose", "ct_power_win")):
            hi, lo, base = np.empty(df.height), np.empty(df.height), np.zeros(df.height)
            fresh = np.zeros(df.height, bool)
            for i, (m, a, b) in enumerate(df.select("map_name", "t_score", "ct_score").iter_rows()):
                a, b, q = int(a) + t_won, int(b) + 1 - t_won, self.sides.get(m, 0.5)
                v = after(a, b, q)
                if isinstance(v, tuple):
                    fresh[i] = _swaps(a + b)
                    hi[i], lo[i], base[i] = *v, logit(1 - q if fresh[i] else q)
                else:
                    hi[i] = lo[i] = v
            lead = np.where(fresh, 0.0, (df[t_pow] - df[ct_pow]).to_numpy())  # both start afresh
            out.append((hi, lo, base, lead))
        return tuple(out)

    def combine(self, branches, p: np.ndarray, alpha=None, beta=None) -> np.ndarray:
        alpha, beta = self.alpha if alpha is None else alpha, self.beta if beta is None else beta
        total = np.zeros(len(p))
        for w, (hi, lo, base, lead) in zip((p, 1 - p), branches):
            q = sigmoid(base + beta * lead)
            v = q * hi + (1 - q) * lo
            total += w * np.where(hi == lo, v, sigmoid(alpha * logit(v)))
        return total

    def predict(self, df: pl.DataFrame, p: np.ndarray) -> np.ndarray:
        """P(the team on T wins the map). p: the round model's chance for each row."""
        return self.combine(self.branches(df), np.asarray(p, float)) if df.height else np.empty(0)

    def fit(self, df: pl.DataFrame, p: np.ndarray, won: np.ndarray, weight: np.ndarray,
            economy: bool = True) -> "MatchModel":
        br = self.branches(df)

        def loss(x):
            v = np.clip(self.combine(br, p, x[0], x[1] if economy else 0.0), 1e-6, 1 - 1e-6)
            return -np.average(won * np.log(v) + (1 - won) * np.log(1 - v), weights=weight)

        x = minimize(loss, [1.0, 0.05] if economy else [1.0], method="Nelder-Mead").x
        self.alpha, self.beta = float(x[0]), float(x[1]) if economy else 0.0
        return self

    def save(self, folder: Path = ASSETS) -> None:
        (folder / "match_model.json").write_text(json.dumps(
            {"sides": self.sides, "alpha": self.alpha, "beta": self.beta, "info": self.info}, indent=1))

    @classmethod
    def load(cls, folder: Path = ASSETS) -> "MatchModel":
        return cls(**json.loads((folder / "match_model.json").read_text()))


def map_winner(match) -> str | None:
    """Which side the map's winner played in the last round, or None if the demo ends early."""
    eco = match.extras.get("eco")
    if eco is None:
        return None
    last = eco.filter(pl.col("tick") == match.extras["ends"]["tick"].max())
    score = dict(last.group_by("team_num").agg(pl.col("team_rounds_total").max()).iter_rows())
    a, b = score.get(2) or 0, score.get(3) or 0
    w = _won(a, b)
    return None if w is None else "T" if w else "CT"


def t_team_won(match) -> dict[int, bool]:
    """Per round: does the team playing T in it win the map?"""
    side = map_winner(match)
    if side is None:
        return {}
    rounds = match.rounds["round_num"].to_list()
    ids = {rn: set(g.filter(pl.col("side") == "T")["player_id"]) for (rn,), g in match.players.group_by("round_num")}
    eco, last = match.extras["eco"], match.extras["ends"]["tick"].max()
    t_last = set(eco.filter((pl.col("tick") == last) & (pl.col("team_num") == 2))["steamid"])
    return {rn: (len(ids[rn] & t_last) >= 3) == (side == "T") for rn in rounds}
