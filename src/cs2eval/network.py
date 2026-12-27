"""A neural network that sees all ten players, averaged with LightGBM in model.py.

Every player is described on its own (players.py), looks at each of the other players (where they
are, who faces whom, teammate or enemy), and the two teams are then summed up and judged together
with the features LightGBM uses. The order of the players makes no difference.
Training needs PyTorch (pip install -e '.[train]'); predicting only needs NumPy."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import polars as pl

from .players import PLAYER_FEATURES, unpack
from .state import FEATURES, PLAYERS

WIDTH, LOOKS, HEAD = 48, 1, 256  # numbers per player, rounds of looking at each other, size of the last layers
DROPOUT, HEAD_DROPOUT, NOISE = 0.4, 0.5, 0.3
RATE, DECAY, EPOCHS, BATCH = 0.002, 0.1, 4, 4096
CHUNK = 200_000  # rows prepared at a time
WORKERS = 5  # networks trained side by side
BLOCK = 2_000  # rows predicted at a time: small enough for the processor's cache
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
        if len(df) > CHUNK:  # the numbers take several times the room of the result while they are prepared
            return np.concatenate([self(df[i:i + CHUNK]) for i in range(0, len(df), CHUNK)])
        x = self._numbers(df, self.numeric)
        missing = np.isnan(x)
        scaled = np.where(missing, 0.0, np.clip((x - self.mean) / self.std, -LIMIT, LIMIT))
        flags = missing[:, [self.numeric.index(f) for f in self.flagged]]
        known = [(df[f] == c).fill_null(False).to_numpy() for f, cs in self.categories.items() for c in cs]
        return np.column_stack([scaled, flags, *known]).astype(np.float32)


def player_scale(players: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Average and spread over living players. The side and being alive are left as they are."""
    p = np.asarray(players, np.float32)
    p = p[p[..., 1] > 0.5]
    mean, std = p.mean(0), p.std(0) + 1e-3
    mean[:2], std[:2] = 0, 1
    return mean, std


def _module(n_inputs: int, mean: np.ndarray, std: np.ndarray):
    """The network for training. Network._logit is the same calculation in NumPy."""
    import torch
    from torch import nn
    from torch.nn import functional as F

    class Look(nn.Module):
        """Every player looks at every other one. The halves that depend on one player are worked out
        once per player and added per pair."""

        def __init__(self):
            super().__init__()
            self.me, self.them = nn.Linear(WIDTH, WIDTH), nn.Linear(WIDTH, WIDTH, bias=False)
            self.between = nn.Linear(7, WIDTH, bias=False)
            self.out, self.norm = nn.Linear(3 * WIDTH, WIDTH), nn.LayerNorm(WIDTH)

        def forward(self, h, p, alive, is_t):
            way = p[:, None, :, 2:5] - p[:, :, None, 2:5]
            far = way[..., :2].norm(dim=-1, keepdim=True) + 1e-3
            to, mine, theirs = way[..., :2] / far, p[:, :, None, 5:7], p[:, None, :, 5:7]
            facts = torch.cat([way, far, (to * mine).sum(-1, keepdim=True), -(to * theirs).sum(-1, keepdim=True),
                               to[..., :1] * mine[..., 1:] - to[..., 1:] * mine[..., :1]], -1)
            z = self.norm(h)
            e = F.silu(self.me(z)[:, :, None] + self.them(z)[:, None] + self.between(facts))
            other = (alive[:, None] & ~torch.eye(p.shape[1], dtype=torch.bool)).float()
            mate = (is_t[:, None] == is_t[:, :, None]).float()
            seen = (torch.stack([other * mate, other * (1 - mate)], 2) / 2 @ e).flatten(2)
            seen = F.dropout(seen, DROPOUT / 2, self.training)
            return h + F.dropout(self.out(torch.cat([seen, z], -1)), DROPOUT, self.training)

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.state = nn.Linear(n_inputs, WIDTH)
            self.player = nn.ModuleList([nn.Linear(len(PLAYER_FEATURES) + WIDTH, 2 * WIDTH), nn.Linear(2 * WIDTH, WIDTH)])
            self.looks = nn.ModuleList(Look() for _ in range(LOOKS))
            self.head = nn.ModuleList([nn.Linear(n_inputs + 2 * WIDTH, HEAD), nn.Linear(HEAD, HEAD), nn.Linear(HEAD, 1)])
            self.register_buffer("mean", torch.as_tensor(mean, dtype=torch.float32))
            self.register_buffer("std", torch.as_tensor(std, dtype=torch.float32))

        def forward(self, x, p):
            is_t, alive = p[..., 0] > 0.5, p[..., 1] > 0.5
            e = ((p - self.mean) / self.std).clamp(-5, 5)
            if self.training:
                e = e + torch.randn_like(e) * NOISE
            h = torch.cat([e, self.state(x)[:, None].expand(-1, p.shape[1], -1)], -1)
            h = self.player[1](F.dropout(F.silu(self.player[0](h)), DROPOUT, self.training))
            for look in self.looks:
                h = look(h, p, alive, is_t)
            teams = [(h * (alive & s)[..., None]).sum(1) / 5 for s in (is_t, ~is_t)]
            h = torch.cat([x, *teams], -1)
            for layer in self.head[:-1]:
                h = F.dropout(F.silu(layer(h)), HEAD_DROPOUT, self.training)
            return self.head[-1](h)[:, 0]

    return Net()


def _train(folder: Path, k: int, seed: int) -> dict[str, np.ndarray]:
    """Train on the rows with part != k. The numbers are mapped from files, not loaded: all training
    processes then share the same memory."""
    import torch
    from torch.nn import functional as F
    threads = max(1, (os.cpu_count() or 1) // WORKERS)
    torch.set_num_threads(threads)
    torch.manual_seed(seed)
    x, p, y = (torch.from_numpy(np.load(folder / f"{n}.npy", mmap_mode="c")) for n in ("x", "p", "y"))
    rows = torch.from_numpy(np.flatnonzero(np.load(folder / "part.npy") != k))
    net = _module(x.shape[1], *player_scale(p[rows[::max(1, len(rows) // 20_000)]].numpy()))
    batch = min(BATCH, len(rows))
    steps = len(rows) // batch
    opt = torch.optim.AdamW(net.parameters(), RATE, weight_decay=DECAY)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, RATE, total_steps=EPOCHS * steps, pct_start=0.1)
    for epoch in range(EPOCHS):
        order, total = rows[torch.randperm(len(rows))], 0.0
        for i in range(steps):
            b = order[i * batch:(i + 1) * batch].sort().values
            loss = F.binary_cross_entropy_with_logits(net(x[b], p[b].float()), y[b])
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            plan.step()
            total += loss.item()
        print(f"network {k}, epoch {epoch + 1} of {EPOCHS}: training loss {total / steps:.4f}", flush=True)
    return {n: v.detach().numpy() for n, v in net.state_dict().items()}


def _silu(z: np.ndarray) -> np.ndarray:
    return z / (1 + np.exp(-np.clip(z, -60, 60)))


class Network:
    """The average of a few networks, each trained without a different part of the matches."""

    def __init__(self, inputs: Inputs, nets: list[dict[str, np.ndarray]]):
        self.inputs, self.nets = inputs, nets

    @classmethod
    def fit(cls, df: pl.DataFrame, players: np.ndarray, rows: np.ndarray, part: np.ndarray,
            categories: dict[str, list[str]], keep: Path | None = None) -> "Network":
        """Network k is trained on the states whose `part` is not k, so it can judge part k fairly.

        players, rows: the ten players of state i are players[rows[i]].

        keep: folder for finished networks. They are picked up from there if training is started again."""
        inputs = Inputs.fit(df, categories)
        with TemporaryDirectory(dir=keep) as tmp:
            tmp = Path(tmp)
            np.save(tmp / "x.npy", inputs(df))
            ps = np.lib.format.open_memmap(tmp / "p.npy", "w+", players.dtype, (len(rows), *players.shape[1:]))
            for i in range(0, len(rows), CHUNK):
                ps[i:i + CHUNK] = players[rows[i:i + CHUNK]]
            del ps
            np.save(tmp / "y.npy", df["t_win"].to_numpy().astype(np.float32))
            np.save(tmp / "part.npy", part)
            ks = sorted(set(part.tolist()))
            done = {k: dict(np.load(f)) for k in ks if keep and (f := keep / f"network_{k}.npz").exists()}
            with ProcessPoolExecutor(WORKERS, mp_context=get_context("spawn")) as ex:
                for k, job in {k: ex.submit(_train, tmp, k, k) for k in ks if k not in done}.items():
                    done[k] = job.result()
                    if keep:
                        np.savez(keep / f"network_{k}.npz", **done[k])
        return cls(inputs, [done[k] for k in ks])

    def logits(self, df: pl.DataFrame, players: np.ndarray | None = None) -> np.ndarray:
        """Log odds that T wins the round, one column per network."""
        out = np.empty((len(df), len(self.nets)))
        for i in range(0, len(df), CHUNK):
            part = df[i:i + CHUNK]
            x = self.inputs(part)
            ps = unpack(part[PLAYERS].to_list()) if players is None else players[i:i + CHUNK]
            for j in range(0, len(x), BLOCK):
                p = np.asarray(ps[j:j + BLOCK], np.float32)
                for k, net in enumerate(self.nets):
                    out[i + j:i + j + len(p), k] = self._logit(net, x[j:j + BLOCK], p)
        return out

    def logit(self, df: pl.DataFrame, players: np.ndarray | None = None) -> np.ndarray:
        return self.logits(df, players).mean(1)

    @staticmethod
    def _logit(w: dict[str, np.ndarray], x: np.ndarray, p: np.ndarray) -> np.ndarray:
        def linear(name, z):
            z = z @ w[f"{name}.weight"].T
            return z + w[f"{name}.bias"] if f"{name}.bias" in w else z

        is_t, alive = p[..., 0] > 0.5, p[..., 1] > 0.5
        n = p.shape[1]
        e = np.clip((p - w["mean"]) / w["std"], -5, 5)
        h = np.concatenate([e, np.repeat(linear("state", x)[:, None], n, 1)], -1)
        h = linear("player.1", _silu(linear("player.0", h)))
        way = p[:, None, :, 2:5] - p[:, :, None, 2:5]
        far = np.sqrt((way[..., :2] ** 2).sum(-1, keepdims=True)) + 1e-3
        to, mine, theirs = way[..., :2] / far, p[:, :, None, 5:7], p[:, None, :, 5:7]
        facts = np.concatenate([way, far, (to * mine).sum(-1, keepdims=True), -(to * theirs).sum(-1, keepdims=True),
                                to[..., :1] * mine[..., 1:] - to[..., 1:] * mine[..., :1]], -1)
        other = alive[:, None] & ~np.eye(n, dtype=bool)
        mate = is_t[:, None] == is_t[:, :, None]
        share = np.stack([other & mate, other & ~mate], 2).astype(np.float32) / 2
        for i in range(sum(k.endswith(".me.weight") for k in w)):
            z = h - h.mean(-1, keepdims=True)
            z = z / np.sqrt((z ** 2).mean(-1, keepdims=True) + 1e-5) * w[f"looks.{i}.norm.weight"] + w[f"looks.{i}.norm.bias"]
            e = _silu(linear(f"looks.{i}.me", z)[:, :, None] + linear(f"looks.{i}.them", z)[:, None]
                      + linear(f"looks.{i}.between", facts))
            seen = (share @ e).reshape(len(p), n, -1)
            h = h + linear(f"looks.{i}.out", np.concatenate([seen, z], -1))
        teams = [(h * (alive & s)[..., None]).sum(1) / 5 for s in (is_t, ~is_t)]
        h = np.concatenate([x, *teams], -1)
        layers = sum(k.startswith("head.") and k.endswith(".weight") for k in w)
        for i in range(layers - 1):
            h = _silu(linear(f"head.{i}", h))
        return linear(f"head.{layers - 1}", h)[:, 0]

    def save(self, path: Path) -> None:
        i = self.inputs
        np.savez_compressed(path, mean=i.mean, std=i.std, flagged=np.array(i.flagged, dtype=str), nets=len(self.nets),
                            **{f"{k}/{n}": v for k, net in enumerate(self.nets) for n, v in net.items()})

    @classmethod
    def load(cls, path: Path, categories: dict[str, list[str]]) -> "Network":
        with np.load(path, allow_pickle=False) as z:
            nets = [{n.split("/")[1]: z[n] for n in z.files if n.startswith(f"{k}/")} for k in range(int(z["nets"]))]
            return cls(Inputs(z["mean"], z["std"], z["flagged"].tolist(), categories), nets)
