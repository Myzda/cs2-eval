"""The shipped win-probability model: LightGBM plus optional Platt scaling."""

from __future__ import annotations

import json
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

from .geometry import Geometry
from .state import FEATURES

ASSETS = Path(__file__).parent / "assets"
CATEGORICAL = ["map_name", "bomb_site"]


def logit(p):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def sigmoid(z):
    return 1 / (1 + np.exp(-z))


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
    def __init__(self, booster: lgb.Booster, categories: dict, geo: Geometry,
                 platt: tuple[float, float] | None = None, info: dict | None = None):
        self.booster, self.categories, self.geo = booster, categories, geo
        self.platt, self.info = platt, info or {}

    def predict(self, df: pl.DataFrame) -> np.ndarray:
        """P(T wins the round) for each row."""
        if df.height == 0:
            return np.empty(0)
        p = self.booster.predict(encode(df, self.categories))
        if self.platt:
            p = sigmoid(self.platt[0] * logit(p) + self.platt[1])
        return p

    def save(self, folder: Path = ASSETS) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        self.booster.save_model(str(folder / "wp_model.txt"))
        (folder / "wp_model.json").write_text(json.dumps({
            "features": FEATURES, "categories": self.categories, "platt": self.platt, "info": self.info}, indent=1))

    @classmethod
    def load(cls, folder: Path = ASSETS) -> "WinProbModel":
        meta = json.loads((folder / "wp_model.json").read_text())
        if meta["features"] != FEATURES:
            raise ValueError("The saved model uses different features: run python -m cs2eval.train")
        return cls(lgb.Booster(model_file=str(folder / "wp_model.txt")), meta["categories"],
                   Geometry.load(folder / "geometry.parquet"), meta["platt"], meta["info"])
