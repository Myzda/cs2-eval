"""A small neural network on the same features, averaged with LightGBM in model.py.

On its own it is about as good as LightGBM, but it makes different mistakes, so the average is
better than either. Training needs PyTorch (pip install -e '.[train]'); predicting only needs NumPy."""

from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import polars as pl

from .state import FEATURES

HIDDEN, DROPOUT, RATE, DECAY, EPOCHS, BATCH = (256, 256), 0.5, 0.002, 0.1, 5, 2048
LIMIT = 6.0  # inputs further than this many standard deviations from the mean are cut off


class Inputs:
    """Turns states into network inputs: numbers scaled, missing values flagged, categories as 0/1."""

    def __init__(self, mean: np.ndarray, std: np.ndarray, flagged: list[str], categories: dict[str, list[str]]):
        self.mean, self.std, self.flagged, self.categories = mean, std, flagged, categories
        self.numeric = [f for f in FEATURES if f not in categories]

    @classmethod
    def fit(cls, df: pl.DataFrame, categories: dict[str, list[str]]) -> "Inputs":
        x = cls._numbers(df, [f for f in FEATURES if f not in categories])
        flagged = [f for f, m in zip([f for f in FEATURES if f not in categories], np.isnan(x).any(0)) if m]
        return cls(np.nanmean(x, 0), np.nanstd(x, 0) + 1e-6, flagged, categories)

    @staticmethod
    def _numbers(df: pl.DataFrame, names: list[str]) -> np.ndarray:
        return np.column_stack([df[f].cast(pl.Float64).fill_null(float("nan")).to_numpy() for f in names])

    def __call__(self, df: pl.DataFrame) -> np.ndarray:
        x = self._numbers(df, self.numeric)
        missing = np.isnan(x)
        scaled = np.where(missing, 0.0, np.clip((x - self.mean) / self.std, -LIMIT, LIMIT))
        flags = missing[:, [self.numeric.index(f) for f in self.flagged]]
        known = [(df[f] == c).fill_null(False).to_numpy() for f, cs in self.categories.items() for c in cs]
        return np.column_stack([scaled, flags, *known]).astype(np.float32)


def _train(x: np.ndarray, y: np.ndarray, seed: int) -> list[np.ndarray]:
    import torch
    from torch import nn
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    layers, width = [], x.shape[1]
    for h in HIDDEN:
        layers += [nn.Linear(width, h), nn.SiLU(), nn.Dropout(DROPOUT)]
        width = h
    net = nn.Sequential(*layers, nn.Linear(width, 1))
    tx, ty = torch.from_numpy(x), torch.from_numpy(y.astype(np.float32))
    steps = max(1, len(y) // BATCH)
    opt = torch.optim.AdamW(net.parameters(), RATE, weight_decay=DECAY)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=EPOCHS * steps, pct_start=0.1)
    for _ in range(EPOCHS):
        order = torch.randperm(len(ty))
        for i in range(steps):
            b = order[i * BATCH:(i + 1) * BATCH]
            loss = nn.functional.binary_cross_entropy_with_logits(net(tx[b])[:, 0], ty[b])
            opt.zero_grad()
            loss.backward()
            opt.step()
            plan.step()
    return [p.detach().numpy() for p in net.parameters()]


class Network:
    """The average of a few networks trained from different random starts."""

    def __init__(self, inputs: Inputs, nets: list[list[np.ndarray]]):
        self.inputs, self.nets = inputs, nets

    @classmethod
    def fit(cls, df: pl.DataFrame, categories: dict[str, list[str]], seeds: int = 1) -> "Network":
        return cls.fit_many([df], categories, seeds)[0]

    @classmethod
    def fit_many(cls, frames: list[pl.DataFrame], categories: dict, seeds: int = 1) -> list["Network"]:
        """One network per data set, trained side by side."""
        inputs = [Inputs.fit(df, categories) for df in frames]
        with ProcessPoolExecutor(4, mp_context=get_context("spawn")) as ex:
            jobs = [[ex.submit(_train, i(df), df["t_win"].to_numpy(), s) for s in range(seeds)]
                    for i, df in zip(inputs, frames)]
            return [cls(i, [j.result() for j in js]) for i, js in zip(inputs, jobs)]

    def logit(self, df: pl.DataFrame) -> np.ndarray:
        x = self.inputs(df)
        out = np.zeros(len(x))
        for net in self.nets:
            h = x
            for w, b in zip(net[:-2:2], net[1:-2:2]):
                z = h @ w.T + b
                h = z / (1 + np.exp(-np.clip(z, -60, 60)))  # SiLU
            out += (h @ net[-2].T + net[-1])[:, 0]
        return out / len(self.nets)

    def save(self, path: Path) -> None:
        i = self.inputs
        np.savez_compressed(path, mean=i.mean, std=i.std, flagged=np.array(i.flagged, dtype=str), layers=len(self.nets[0]),
                            **{f"n{a}_{b}": p for a, net in enumerate(self.nets) for b, p in enumerate(net)})

    @classmethod
    def load(cls, path: Path, categories: dict[str, list[str]]) -> "Network":
        with np.load(path, allow_pickle=False) as z:
            n = int(z["layers"])
            nets = [[z[f"n{a}_{b}"] for b in range(n)] for a in range(sum(k.endswith("_0") for k in z.files))]
            return cls(Inputs(z["mean"], z["std"], z["flagged"].tolist(), categories), nets)
