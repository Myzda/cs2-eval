"""The shipped win-probability model: LightGBM averaged with neural networks."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import polars as pl

from .geometry import Geometry
from .network import Network
from .state import FEATURES
from .trees import Trees

ASSETS = Path(__file__).parent / "assets"
CATEGORICAL = ["map_name", "bomb_site"]
NETWORK_SHARE = 2 / 3  # weight of the networks in the average, chosen on training matches

# The model learned from professional matches and is too sure of itself in matchmaking, where leads
# are lost more often. This pulls its log odds towards 50% there. See reports/matchmaking.md.
MATCHMAKING_SLOPE = 0.82


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def blend(p_trees: np.ndarray, network_logit: np.ndarray) -> np.ndarray:
    return sigmoid((1 - NETWORK_SHARE) * logit(p_trees) + NETWORK_SHARE * network_logit)


def encode(df: pl.DataFrame, categories: dict[str, list[str]]) -> np.ndarray:
    """Feature matrix. A map the model has never seen becomes missing, not an error."""
    cols = []
    for f in FEATURES:
        if f in CATEGORICAL:
            index = {c: float(i) for i, c in enumerate(categories[f])}
            cols.append(np.array([index.get(v, np.nan) for v in df[f].to_list()], dtype=float))
        else:
            cols.append(df[f].cast(pl.Float64).to_numpy())
    return np.column_stack(cols) if df.height else np.empty((0, len(FEATURES)))


class WinProbModel:
    def __init__(self, booster, categories: dict, geo: Geometry,
                 platt: tuple[float, float] | None = None, info: dict | None = None, match=None,
                 network: Network | None = None):
        # Trees, or a LightGBM Booster right after training
        self.booster, self.categories, self.geo = booster, categories, geo
        self.platt, self.info = platt, info or {}
        self.network = network
        self.match = match  # chance to win the map, see matchwin.py

    def predict(self, df: pl.DataFrame, players: np.ndarray | None = None,
                mode: str | None = None) -> np.ndarray:
        """P(T wins the round) for each row. players: the ten players of each row, if not a column of df.
        mode: "Premier" or "Competitive" for Valve matchmaking, see demo.py."""
        if df.height == 0:
            return np.empty(0)
        p = self.booster.predict(encode(df, self.categories))
        if self.network:
            p = blend(p, self.network.logit(df, players))
        if self.platt:
            p = sigmoid(self.platt[0] * logit(p) + self.platt[1])
        if mode:
            p = sigmoid(MATCHMAKING_SLOPE * logit(p))
        return p

    def save(self, folder: Path = ASSETS) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / "wp_model.txt"))
        if self.network:
            self.network.save(folder / "network.npz")
        (folder / "wp_model.json").write_text(json.dumps({
            "features": FEATURES, "categories": self.categories, "platt": self.platt, "info": self.info}, indent=1))

    @classmethod
    def load(cls, folder: Path = ASSETS) -> "WinProbModel":
        meta = json.loads((folder / "wp_model.json").read_text())
        if meta["features"] != FEATURES:
            raise ValueError("The saved model uses different features: run python -m cs2eval.train")
        from .matchwin import MatchModel
        match = MatchModel.load(folder) if (folder / "match_model.json").exists() else None
        net = folder / "network.npz"
        return cls(Trees.load(folder / "wp_model.txt"), meta["categories"],
                   Geometry.load(folder / "geometry.parquet"), meta["platt"], meta["info"], match,
                   Network.load(net, meta["categories"]) if net.exists() else None)
