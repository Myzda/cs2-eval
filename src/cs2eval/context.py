"""Everything about a round that needs more than counting: trades, gun matchups, utility,
positioning, what each team knows, and money. Added to the state features in state.py.

Only the past is used. Anything that happens at a tick is applied after the state just
before that tick has been read."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import polars as pl

SIDES = ("t", "ct")
NAN = float("nan")
_both = lambda *names: [f"{s}_{n}" for n in names for s in SIDES]

# Counted for each side.
PAIRED = ("isolated", "mate_dist", "tradeable", "trade_open", "trade_secs", "trade_dist",
          "gun_out", "ammo_low", "pistol_only", "smgs", "scoped",
          "blind", "blind_secs", "route_smoke_a", "route_smoke_b", "route_fire_a", "route_fire_b",
          "crossfires", "behind", "pinch", "watching", "unwatched", "free_looks", "watch_bomb", "can_see",
          "hp_low", "hp_min", "fit_guns", "armed", "best_guns_hp",
          "located", "unseen", "info_age", "located_a", "located_b", "round_type",
          "money", "spent", "loss_streak", "next_buys_win", "next_buys_lose", "power_win", "power_lose")
SHARED = ("gun_edge", "gun_edge_seen", "gun_edge_close", "closest_enemies",
          *[f"{k}_{x}" for k in ("smoke", "fire") for x in ("a", "b", "bomb")], "smoke_bomb_secs", "smoked_pairs",
          "ct_bomb_age")
_lead = lambda *names: [f"{n}_lead" for n in names]  # T minus CT

GROUPS: dict[str, list[str]] = {
    "trading": _lead("isolated", "mate_dist", "tradeable", "trade_open", "trade_secs"),
    "guns": ["gun_edge", "gun_edge_seen", "gun_edge_close", "closest_enemies",
             *_lead("gun_out", "ammo_low", "pistol_only", "smgs", "scoped")],
    "utility": [*[f"{k}_{x}" for k in ("smoke", "fire") for x in ("a", "b", "bomb")], "smoked_pairs",
                *_lead("blind", "blind_secs"), *_both("route_smoke_a", "route_smoke_b", "route_fire_a", "route_fire_b")],
    "positioning": _lead("crossfires", "behind", "pinch", "watching", "unwatched", "free_looks", "watch_bomb", "can_see"),
    "spread": _lead("hp_low", "hp_min", "fit_guns", "armed", "best_guns_hp"),
    "information": [*_lead("located", "unseen", "info_age"), *_both("located_a", "located_b"), "ct_bomb_age"],
    "round_type": _both("round_type"),
    "economy": _lead("money", "spent", "loss_streak", "next_buys_win", "next_buys_lose"),
    # Second tries with only the simplest numbers of groups that did not pass.
    "spread_simple": _lead("hp_low", "fit_guns"),
    "guns_simple": ["gun_edge_seen", *_lead("ammo_low")],
    "utility_simple": ["smoke_bomb", "fire_bomb", *_lead("blind_secs")],
}
CONTEXT = [*_both(*PAIRED), *SHARED, *_lead(*PAIRED)]
# Directions that follow from the game: 1 can only help T, -1 can only help CT.
DIRECTION = {**dict.fromkeys(["gun_edge", "gun_edge_seen", "gun_edge_close", *_lead(
                 "tradeable", "trade_open", "trade_secs", "gun_out", "crossfires", "behind", "watching", "free_looks",
                 "watch_bomb", "hp_min", "fit_guns", "armed", "best_guns_hp", "located")], 1),
             **dict.fromkeys(_lead("isolated", "ammo_low", "pistol_only", "blind", "blind_secs", "unwatched", "hp_low",
                                   "unseen", "info_age"), -1)}

GRID, LAYER = 64.0, 128.0   # cell size of the walked-area map, sideways and up
MIN_VISITS = 3
SIGHT = 3000.0              # units; longer looks hardly happen
SMOKE_RADIUS, SMOKE_SECONDS, FIRE_SECONDS = 144.0, 22.0, 7.0
ISOLATED, TRADE_RANGE, TRADE_SECONDS = 1000.0, 900.0, 5.0
HEAR_SHOT, HEAR_STEPS = 2500.0, 1000.0
BUY_SECONDS = 20
PISTOL_MONEY, FULL_BUY = 4000, 4500  # a rifle, armour and some grenades
WIN_MONEY, LOSS_MONEY = 3250, (1400, 1900, 2400, 2900, 3400)
PLANT_BONUS, FULL_KIT = 800, 5000
# Share of the gear alive mid-round that is still there at the end, measured on training matches,
# by (side, won, bomb planted). CTs who lose after a plant often save; losing Ts almost never do.
KEPT = {("t", False, False): 0.06, ("t", False, True): 0.07, ("t", True, False): 0.63, ("t", True, True): 0.85,
        ("ct", False, False): 0.16, ("ct", False, True): 0.58, ("ct", True, False): 0.67, ("ct", True, True): 0.83}
CLASSES = ("pistol", "smg", "heavy", "rifle", "awp")
BINS = (400.0, 900.0, 1600.0)  # range between two players
SMGS = {"MAC-10", "MP9", "MP7", "MP5-SD", "UMP-45", "P90", "PP-Bizon"}
HEAVY = {"Nova", "XM1014", "MAG-7", "Sawed-Off", "M249", "Negev"}
PISTOLS = {"Glock-18", "USP-S", "P2000", "P250", "Desert Eagle", "Dual Berettas", "Five-SeveN", "Tec-9",
           "CZ75-Auto", "R8 Revolver"}
LOOK_COLUMNS = ("yaw", "flash_duration", "active_weapon_name", "active_weapon_ammo", "is_in_reload", "is_scoped",
                "is_walking", "balance", "cash_spent_this_round", "guns")


def gun_class(name: str | None) -> str | None:
    """The class of a gun, or None for a knife, a grenade or the bomb."""
    if not name:
        return None
    if name in PISTOLS:
        return "pistol"
    if name in SMGS:
        return "smg"
    if name in HEAVY:
        return "heavy"
    if name == "AWP":
        return "awp"
    from .demo import PRIMARY_CLASS
    return "rifle" if name in PRIMARY_CLASS else None


def best_gun(guns: str | None, primary: str | None) -> str:
    found = [c for c in map(gun_class, (guns or "").split(",")) if c]
    if found:
        return max(found, key=CLASSES.index)
    return {"awp": "awp", "rifle": "rifle"}.get(primary or "", "smg" if primary else "pistol")


class Sight:
    """Can two spots see each other? Demos hold no walls, so a line counts as open when it runs
    over ground that players have walked on."""

    def __init__(self, maps: dict[str, np.ndarray], origin: dict[str, tuple]):
        self.maps, self.origin = maps, origin

    @classmethod
    def from_visits(cls, visits: pl.DataFrame, min_visits: int = MIN_VISITS) -> "Sight":
        maps, origin = {}, {}
        v = visits.group_by("map_name", "x", "y", "z").agg(pl.col("n").sum()).filter(pl.col("n") >= min_visits)
        for (m,), g in v.sort("map_name").group_by("map_name", maintain_order=True):
            c = g.select("x", "y", "z").to_numpy().astype(int)
            lo = c.min(0) - 1
            grid = np.zeros(c.max(0) - lo + 2, bool)
            i, j, k = (c - lo).T
            for dz in (-1, 0, 1):  # one layer up or down still counts: stairs, boxes, jumps
                grid[i, j, k + dz] = True
            maps[m], origin[m] = grid, tuple(lo)
        return cls(maps, origin)

    def covering(self, match) -> "Sight":
        if match.meta["map_name"] in self.maps:
            return self
        return Sight.from_visits(visits(match), 1)

    def open(self, name: str, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        """a: (n, 3), b: (m, 3) -> (n, m) of bool"""
        grid = self.maps.get(name)
        if grid is None:
            return np.ones((len(a), len(b)), bool)
        t = np.linspace(0, 1, 64)[:, None]
        line = a[:, None, None] + (b - a[:, None])[:, :, None] * t
        c = np.floor(line / (GRID, GRID, LAYER)).astype(int) - self.origin[name]
        ok = ((c >= 0) & (c < grid.shape)).all(-1)
        c = np.where(ok[..., None], c, 0)
        return (grid[c[..., 0], c[..., 1], c[..., 2]] & ok).mean(-1) >= 0.9

    def save(self, path: Path) -> None:
        pl.concat([pl.DataFrame(np.argwhere(g) + self.origin[m], schema=["x", "y", "z"]).select(
            map_name=pl.lit(m), x=pl.col("x").cast(pl.Int16), y=pl.col("y").cast(pl.Int16), z=pl.col("z").cast(pl.Int16))
            for m, g in self.maps.items()]).write_parquet(path, compression="zstd")

    @classmethod
    def load(cls, path: Path) -> "Sight":
        maps, origin = {}, {}
        for (m,), g in pl.read_parquet(path).group_by("map_name", maintain_order=True):
            c = g.select("x", "y", "z").to_numpy().astype(int)
            lo = c.min(0)
            grid = np.zeros(c.max(0) - lo + 1, bool)
            grid[tuple((c - lo).T)] = True
            maps[m], origin[m] = grid, tuple(lo)
        return cls(maps, origin)


def visits(match) -> pl.DataFrame:
    return (match.players.filter("alive").select(
        (pl.col("x") / GRID).floor().cast(pl.Int32), (pl.col("y") / GRID).floor().cast(pl.Int32),
        (pl.col("z") / LAYER).floor().cast(pl.Int32)).group_by("x", "y", "z").agg(n=pl.len())
        .with_columns(map_name=pl.lit(match.meta["map_name"])))


def duel_counts(match) -> np.ndarray:
    """Kills by (winner's gun, loser's gun, range)."""
    out = np.zeros((len(CLASSES), len(CLASSES), len(BINS) + 1))
    p = with_looks(match)
    guns = {(r, i, t): best_gun(g, pr) for r, i, t, g, pr in
            p.select("round_num", "player_id", "tick", "guns", "primary").iter_rows()}
    ticks = {rn: g["tick"].unique().sort().to_numpy() for (rn,), g in p.group_by("round_num")}
    k = match.kills.filter(pl.col("attacker_side") != pl.col("victim_side")).drop_nulls(["attacker_x", "victim_x"])
    for e in k.iter_rows(named=True):
        ts = ticks[e["round_num"]]
        i = np.searchsorted(ts, e["tick"]) - 1  # the last snapshot before the kill
        if i < 0 or not (gun_class_event(e["weapon"])):
            continue
        a, v = (guns.get((e["round_num"], e[f"{w}_id"], int(ts[i]))) for w in ("attacker", "victim"))
        if a and v:
            d = math.dist([e[f"attacker_{c}"] for c in "xyz"], [e[f"victim_{c}"] for c in "xyz"])
            out[CLASSES.index(a), CLASSES.index(v), np.searchsorted(BINS, d)] += 1
    return out


def gun_class_event(weapon: str | None) -> bool:
    """Killed by a gun, not by a grenade, a knife or the bomb."""
    return not any(w in (weapon or "knife") for w in
                   ("knife", "bayonet", "grenade", "molotov", "inferno", "flashbang", "decoy", "c4", "world", "taser"))


class Duels:
    """How often one class of gun beats another at a given range, learned from kills."""

    def __init__(self, counts: np.ndarray, prior: float = 20.0):
        self.counts = counts
        self.edge = np.log((counts + prior) / (counts.transpose(1, 0, 2) + prior))

    def __call__(self, a: np.ndarray, b: np.ndarray, dist: np.ndarray) -> np.ndarray:
        return self.edge[a[:, None], b[None], np.searchsorted(BINS, dist)]

    def save(self, path: Path) -> None:
        path.write_text(json.dumps({"classes": CLASSES, "bins": BINS, "counts": self.counts.astype(int).tolist()}))

    @classmethod
    def load(cls, path: Path) -> "Duels":
        return cls(np.array(json.loads(path.read_text())["counts"], float))


def with_looks(match) -> pl.DataFrame:
    """The player snapshots with view, weapon in hand and money. Empty when a match has none."""
    looks = match.extras.get("looks")
    p = match.players
    if looks is None:
        return p.with_columns(pl.lit(None).alias(c) for c in LOOK_COLUMNS)
    looks = looks.select(pl.col("tick").cast(pl.Int64), player_id="steamid",
                         *[c for c in LOOK_COLUMNS]).unique(["tick", "player_id"], keep="first")
    return p.join(looks, on=["tick", "player_id"], how="left", maintain_order="left")


def _money(match) -> dict[int, dict[str, int]]:
    """Loss streak of each side at every freeze end."""
    eco = match.extras.get("eco")
    if eco is None:
        return {}
    return {t: {"t": a, "ct": b} for t, a, b in
            eco.select("tick", "t_losing_streak", "ct_losing_streak").unique("tick").iter_rows()}


def round_feeds(match) -> dict[int, dict]:
    """Per round: smokes and fires, and everything that gives a position away, in time order."""
    rounds = match.rounds.select("round_num", "freeze_end_tick", "end_tick").rows()
    out = {rn: {"areas": [], "reveals": [], "streak": {}} for rn, *_ in rounds}
    starts = [a for _, a, _ in rounds]
    streaks = _money(match)

    def where(tick):
        i = int(np.searchsorted(starts, tick, "right")) - 1
        return rounds[i][0] if i >= 0 and tick <= rounds[i][2] else None

    for rn, a, _ in rounds:
        out[rn]["streak"] = streaks.get(a, {})
    util = match.extras.get("utility")
    if util is not None:
        ended = defaultdict(list)
        for e, t, i in util.select("event", "tick", "entity").iter_rows():
            if e in ("smokegrenade_expired", "inferno_expire"):
                ended[i].append(t)
        for e, t, i, x, y, z in util.select("event", "tick", "entity", "x", "y", "z").iter_rows():
            kind = {"smokegrenade_detonate": "smoke", "inferno_startburn": "fire"}.get(e)
            rn = where(t)
            if kind and rn is not None:
                full = t + (SMOKE_SECONDS if kind == "smoke" else FIRE_SECONDS) * match.meta["tick_rate"]
                stop = min([s for s in ended[i] if s > t] + [full])
                # `full` is what players can count on; an early end is only seen when it happens.
                out[rn]["areas"].append((kind, t, stop, full, (x, y, z)))
    side = {}
    for rn, i, s in match.players.select("round_num", "player_id", "side").unique().iter_rows():
        side[rn, i] = s.lower()
    seen = match.extras.get("sightings")
    if seen is not None:
        for t, i, by in seen.select("tick", "steamid", "spotted_by").iter_rows():
            rn = where(t)
            s = side.get((rn, i))
            if s and any(side.get((rn, b)) not in (None, s) for b in by.split(",")):
                out[rn]["reveals"].append((t, "seen", i))
    shots = match.extras.get("shots")
    if shots is not None:
        for t, i, w in shots.iter_rows():
            rn = where(t)
            if (rn, i) in side and gun_class_event(w):
                out[rn]["reveals"].append((t, "shot", i))
    for d in match.damages.filter(pl.col("attacker_side") != pl.col("victim_side")).iter_rows(named=True):
        if d["round_num"] in out:
            out[d["round_num"]]["reveals"] += [(d["tick"], "seen", d["victim_id"]), (d["tick"], "hit", d["attacker_id"])]
    for f in out.values():
        f["reveals"].sort(key=lambda r: r[0])
    return out


def round_type(gear: int, money: int, pistol: bool) -> int:
    """0 pistol, 1 eco, 2 half buy, 3 force buy, 4 full buy, for five players together."""
    if pistol:
        return 0
    if gear >= 20000:
        return 4
    if gear < 7500:
        return 1
    return 3 if money < 6000 else 2  # little gear although all the money is gone: a force buy


ROUND_TYPES = ("Pistol", "Eco", "Half buy", "Force buy", "Full buy")


def buys(match) -> dict[int, dict[str, tuple[int, int, int]]]:
    """Per round and side: round type, worth of the gear and money left, once buying is over."""
    out = {}
    p = with_looks(match)
    for r in match.rounds.iter_rows(named=True):
        until = min(r["freeze_end_tick"] + BUY_SECONDS * match.meta["tick_rate"], r["end_tick"] - 1)
        g = p.filter((pl.col("round_num") == r["round_num"]) & (pl.col("tick") <= until)).sort("tick")
        each = g.group_by("side", "player_id").agg(pl.col("equip").filter("alive").max().fill_null(0),
                                                   pl.col("balance").drop_nulls().last())
        pistol = (r["t_score"] or 0) + (r["ct_score"] or 0) in (0, 12)
        out[r["round_num"]] = {}
        for s in ("T", "CT"):
            q = each.filter(pl.col("side") == s)
            gear, cash = int(q["equip"].sum()), q["balance"]
            if cash.null_count() < len(cash):  # without money there is nothing to say
                money = int(cash.sum())
                out[r["round_num"]][s] = (round_type(gear, money, pistol), gear, money)
    return out


class Context:
    """Follows one round alongside state._Round."""

    def __init__(self, r: dict, map_name: str, rate: float, geo, sight: Sight, duels: Duels, feed: dict):
        self.r, self.map, self.rate, self.geo = r, map_name, rate, geo
        self.sight, self.duels = sight, duels
        self.areas, self.reveals, self.at = feed["areas"], feed["reveals"], 0
        self.streak = feed["streak"]
        self.flash: dict[str, tuple[float, float]] = {}   # player -> duration, end tick
        self.known: dict[str, tuple[int, tuple]] = {}     # player -> last tick and place an enemy located them
        self.trades: list[tuple[str, str, int]] = []      # side that lost a player, killer, tick
        self.gear: dict[str, int] = {}
        self.cash: dict[str, tuple[int, int]] = {}        # player -> money, spent
        self.last_pos: dict[str, tuple] = {}
        total = (r["t_score"] or 0) + (r["ct_score"] or 0)
        self.pistol = total in (0, 12)
        self.dist: dict[tuple, dict] = {}
        self.bomb_seen: int | None = None

    def snapshot(self, tick: int, players: dict[str, dict]) -> None:
        early = tick <= self.r["freeze_end_tick"] + BUY_SECONDS * self.rate
        living = [p for p in players.values() if p["alive"]]
        for p in players.values():
            i = p["player_id"]
            if early and p["alive"]:
                self.gear[i] = max(self.gear.get(i, 0), p["equip"] or 0)
            # At the last tick the money already holds the reward for the result.
            if p.get("balance") is not None and tick < self.r["end_tick"]:
                self.cash[i] = (p["balance"], p["cash_spent_this_round"] or 0)
            d = p.get("flash_duration") or 0.0
            old = self.flash.get(i, (0.0, 0))
            if d > 0 and d != old[0]:  # the value stays after the flash wears off
                self.flash[i] = (d, tick + d * self.rate)
            elif d == 0:
                self.flash.pop(i, None)
        # Running is heard.
        for p in living:
            i, pos = p["player_id"], (p["x"], p["y"], p["z"])
            was, self.last_pos[i] = self.last_pos.get(i), pos
            if was and p.get("is_walking") is False and 60 < math.dist(was, pos) < 300 and any(
                    q["side"] != p["side"] and math.dist(pos, (q["x"], q["y"], q["z"])) < HEAR_STEPS for q in living):
                self._locate(i, tick, pos, p)

    def _locate(self, i: str, tick: int, pos: tuple, p: dict) -> None:
        self.known[i] = (tick, pos)
        if p.get("has_bomb"):
            self.bomb_seen = tick

    def advance(self, tick: int, players: dict[str, dict]) -> None:
        """Apply sightings, shots and hits from before this tick."""
        while self.at < len(self.reveals) and self.reveals[self.at][0] < tick:
            t, how, i = self.reveals[self.at]
            self.at += 1
            p = players.get(i)
            if not p or not p["alive"]:
                continue
            pos = (p["x"], p["y"], p["z"])
            if how != "shot" or any(q["alive"] and q["side"] != p["side"]
                                    and math.dist(pos, (q["x"], q["y"], q["z"])) < HEAR_SHOT for q in players.values()):
                self._locate(i, t, pos, p)

    def traders(self, e: dict, tick: int, players: dict[str, dict]) -> list[str]:
        """Teammates of a player who is being killed that are close by, see the killer and look that way."""
        v, k = players.get(e["victim_id"]), players.get(e["attacker_id"])
        if not v or not k or v["side"] == k["side"]:
            return []
        spot = lambda p: np.array([p["x"], p["y"], p["z"]], float)
        mates = [p for p in players.values() if p["alive"] and p["side"] == v["side"] and p is not v
                 and p.get("yaw") is not None and math.dist(spot(p), spot(v)) < TRADE_RANGE
                 and self.flash.get(p["player_id"], (0, 0))[1] - tick < 0.3 * self.rate]
        smokes = [np.array(c) for kind, a, b, _, c in self.areas if kind == "smoke" and a < tick <= b]
        out = []
        for p in mates:
            way = (spot(k) - spot(p))[:2]
            d = max(float(np.hypot(*way)), 1e-6)
            yaw = math.radians(p["yaw"])
            if (way[0] * math.cos(yaw) + way[1] * math.sin(yaw)) / d < 0.5 or not self.sight.open(
                    self.map, spot(p)[None], spot(k)[None])[0, 0]:
                continue
            near = lambda c: np.hypot(*(spot(p)[:2] + way * np.clip((c - spot(p))[:2] @ way / d ** 2, 0, 1) - c[:2]))
            if not any(near(c) < SMOKE_RADIUS for c in smokes):
                out.append(p["player_id"])
        return out

    def killed(self, e: dict, tick: int, players: dict[str, dict]) -> None:
        v, a = e["victim_id"], e["attacker_id"]
        self.trades = [x for x in self.trades if x[1] != v]
        p = players.get(a)
        if p and p["alive"] and e["attacker_side"] != e["victim_side"]:
            self.trades.append((e["victim_side"].lower(), a, tick))
            self._locate(a, tick, (p["x"], p["y"], p["z"]), p)

    def _sites(self, pos) -> dict:
        key = (math.floor(pos[0] / 64), math.floor(pos[1] / 64), math.floor(pos[2] / 64))
        if key not in self.dist:
            self.dist[key] = self.geo.distances(self.map, *pos)
        return self.dist[key]

    def types(self, players) -> dict[str, int]:
        out = {}
        for s in SIDES:
            mine = [i for i, p in players.items() if p["side"].lower() == s]
            out[s] = round_type(sum(self.gear.get(i, 0) for i in mine),
                                sum(self.cash.get(i, (0, 0))[0] for i in mine), self.pistol)
        return out

    def features(self, tick: int, players: dict[str, dict], bomb_pos, planted: bool) -> dict:
        self.advance(tick, players)
        f = dict.fromkeys(CONTEXT, 0)
        rate = self.rate
        team = {s: [p for p in players.values() if p["alive"] and p["side"].lower() == s] for s in SIDES}
        pos = {s: np.array([(p["x"], p["y"], p["z"]) for p in team[s]], float).reshape(-1, 3) for s in SIDES}
        looks = any(p.get("yaw") is not None for ps in team.values() for p in ps)
        view = {}
        for s in SIDES:
            yaw = np.radians([NAN if p.get("yaw") is None else p["yaw"] for p in team[s]])
            view[s] = np.stack([np.cos(yaw), np.sin(yaw)], -1).reshape(-1, 2)
        blind = {s: np.array([max(0.0, self.flash.get(p["player_id"], (0, 0))[1] - tick) / rate for p in team[s]]) for s in SIDES}
        nt, nc = len(team["t"]), len(team["ct"])

        # Who faces whom. see[t, ct]: nothing in the way, walls or smoke.
        gap = pos["ct"][None, :, :] - pos["t"][:, None, :]
        dist = np.sqrt((gap ** 2).sum(-1))
        flat = np.maximum(np.hypot(gap[..., 0], gap[..., 1]), 1e-6)
        unit = gap[..., :2] / flat[..., None]
        see = (self.sight.open(self.map, pos["t"], pos["ct"]) & (dist < SIGHT)) if nt and nc else np.zeros((nt, nc), bool)
        areas = [(k, full, np.array(c)) for k, a, b, full, c in self.areas if a < tick <= b]
        smokes = [(full, c) for k, full, c in areas if k == "smoke"]
        fires = [(full, c) for k, full, c in areas if k == "fire"]
        for _, c in smokes:
            if nt and nc:
                rel = c[None, None, :2] - pos["t"][:, None, :2]
                u = np.clip((rel * gap[..., :2]).sum(-1) / flat ** 2, 0, 1)
                away = np.hypot(*(rel - u[..., None] * gap[..., :2]).transpose(2, 0, 1))
                high = np.abs(pos["t"][:, None, 2] + u * gap[..., 2] - c[2])
                hidden = see & (away < SMOKE_RADIUS) & (high < 200)
                f["smoked_pairs"] += int(hidden.sum())
                see &= ~hidden
        cos_t = np.einsum("ti,tci->tc", view["t"], unit)        # 1: T looks straight at that CT
        cos_ct = -np.einsum("ci,tci->tc", view["ct"], unit)
        cos_t, cos_ct = np.nan_to_num(cos_t, nan=-1.0), np.nan_to_num(cos_ct, nan=-1.0)
        faces = {"t": (see, cos_t, cos_ct, dist, unit), "ct": (see.T, cos_ct.T, cos_t.T, dist.T, -unit.transpose(1, 0, 2))}

        guns = {s: np.array([CLASSES.index(best_gun(p.get("guns"), p["primary"])) for p in team[s]], int) for s in SIDES}
        f["closest_enemies"] = NAN
        if nt and nc:
            edge = self.duels(guns["t"], guns["ct"], dist)
            f["gun_edge"] = float(edge.mean())
            f["gun_edge_seen"] = float(edge[see].mean()) if see.any() else 0.0
            f["gun_edge_close"] = float(edge.flat[dist.argmin()])
            f["closest_enemies"] = float(dist.min())

        area_dist = [(k, full, c, self._sites(c)) for k, full, c in areas]
        first = {}  # the player with the shortest way to each site
        for s in SIDES if areas else ():
            ways = [self._sites(q) for q in pos[s]]
            for x in "AB":
                first[s, x] = min(((w[x], i) for i, w in enumerate(ways) if x in w), default=None)
        for k, _, _, d in area_dist:
            for x in "AB":
                f[f"{k}_{x.lower()}"] += d.get(x, 1e9) < 700
        if bomb_pos is not None:
            b = np.array(bomb_pos)
            f["smoke_bomb"] = sum(np.linalg.norm(c - b) < 250 for _, c in smokes)
            f["fire_bomb"] = sum(np.linalg.norm(c - b) < 220 for _, c in fires)
            f["smoke_bomb_secs"] = max([(full - tick) / rate for full, c in smokes if np.linalg.norm(c - b) < 250], default=0.0)

        for s, o in (("t", "ct"), ("ct", "t")):
            mine, n, other = team[s], len(team[s]), team[o]
            sees, look, looked, far, _ = faces[s]
            blinded = blind[s] > 0.3
            f[f"{s}_blind"], f[f"{s}_blind_secs"] = int(blinded.sum()), float(blind[s].sum())
            looking = sees & (look > 0.8) & ~blinded[:, None]
            # trading
            mates = np.sqrt(((pos[s][:, None] - pos[s][None]) ** 2).sum(-1)) + np.diag(np.full(n, np.inf))
            near = mates.min(1) if n else np.empty(0)
            f[f"{s}_isolated"] = int((near > ISOLATED).sum())
            f[f"{s}_mate_dist"] = float(near[np.isfinite(near)].mean()) if np.isfinite(near).any() else NAN
            if n and len(other):
                threat = np.where(sees, far, far + 1e4).argmin(1)  # the enemy each player would most likely fight
                ready = (look[:, threat] > 0.5) & (mates.T < TRADE_RANGE) & ~blinded[:, None]
                f[f"{s}_tradeable"] = int(ready.any(0).sum())
            f[f"{s}_trade_secs"] = f[f"{s}_trade_dist"] = NAN
            for side, killer, t in self.trades:
                k = players.get(killer)
                left = TRADE_SECONDS - (tick - t) / rate
                if side == s and left > 0 and n and k and k["alive"]:
                    f[f"{s}_trade_open"] += 1
                    d = float(np.sqrt(((pos[s] - (k["x"], k["y"], k["z"])) ** 2).sum(1)).min())
                    if not f[f"{s}_trade_dist"] <= d:
                        f[f"{s}_trade_dist"], f[f"{s}_trade_secs"] = d, left
            # guns
            f[f"{s}_pistol_only"] = int((guns[s] == 0).sum())
            f[f"{s}_smgs"] = int((guns[s] == 1).sum())
            if looks:
                f[f"{s}_gun_out"] = sum(gun_class(p.get("active_weapon_name")) is not None for p in mine)
                f[f"{s}_ammo_low"] = sum(bool(p.get("is_in_reload")) or (
                    gun_class(p.get("active_weapon_name")) is not None and (p.get("active_weapon_ammo") or 0) <= 5) for p in mine)
                f[f"{s}_scoped"] = sum(bool(p.get("is_scoped")) for p in mine)
            # utility on the way: for a path to the site that runs through it
            for k, _, c, d in area_dist:
                for x in "AB":
                    if x in d and first[s, x]:
                        here, i = first[s, x]
                        if d[x] < here and math.dist(pos[s][i], c) + d[x] < here + 350:
                            f[f"{s}_route_{k}_{x.lower()}"] += 1
            # positioning
            f[f"{s}_can_see"] = int(sees.any(1).sum())
            f[f"{s}_watching"] = int(looking.any(1).sum())
            f[f"{s}_free_looks"] = int((looking & (looked < 0.3)).any(1).sum())
            f[f"{s}_unwatched"] = int((sees.any(0) & ~looking.any(0)).sum())
            f[f"{s}_behind"] = int((sees & (looked < -0.2) & (far < 1500)).any(1).sum())
            unit = -faces[s][4]  # from each enemy towards each of ours
            for j in range(len(other)):
                v = unit[sees[:, j], j]
                f[f"{s}_crossfires"] += len(v) > 1 and bool((v @ v.T).min() < 0.7)  # over 45 degrees apart
            if n > 1 and len(other):
                v = pos[s][:, :2] - pos[o][:, :2].mean(0)
                v = v[np.hypot(*v.T) < 2500]
                v = v / np.maximum(np.hypot(*v.T), 1e-6)[:, None]
                if len(v) > 1:
                    f[f"{s}_pinch"] = float(np.degrees(np.arccos(np.clip((v @ v.T).min(), -1, 1))))
            if bomb_pos is not None and n:
                v = np.array(bomb_pos)[:2] - pos[s][:, :2]
                d = np.maximum(np.hypot(*v.T), 1e-6)
                c = np.nan_to_num((view[s] * v / d[:, None]).sum(1), nan=-1.0)
                f[f"{s}_watch_bomb"] = int(((c > 0.8) & (d < 1500) & ~blinded).sum())
            # spread
            hp = np.array([p["hp"] for p in mine], float)
            good = guns[s] >= 3
            f[f"{s}_hp_low"], f[f"{s}_hp_min"] = int((hp <= 40).sum()), float(hp.min()) if n else NAN
            f[f"{s}_fit_guns"] = int((good & (hp >= 50) & np.array([p["armor"] > 0 for p in mine], bool)).sum()) if n else 0
            f[f"{s}_armed"] = int((guns[s] >= 1).sum())
            f[f"{s}_best_guns_hp"] = float(hp[good].mean()) if good.any() else 0.0
            # what this side knows about the other
            ages = []
            for p in other:
                t, where = self.known.get(p["player_id"], (None, None))
                age = 60.0 if t is None else min(60.0, (tick - t) / rate)
                ages.append(age)
                f[f"{s}_located"] += age <= 5
                f[f"{s}_unseen"] += age > 20
                if where and age <= 15:
                    d = self._sites(where)
                    for x in "AB":
                        f[f"{s}_located_{x.lower()}"] += d.get(x, 1e9) < 1200
            f[f"{s}_info_age"] = float(np.mean(ages)) if ages else 0.0
            # money
            everyone = [i for i, p in players.items() if p["side"].lower() == s]
            cash = {i: self.cash.get(i, (0, 0)) for i in everyone}
            f[f"{s}_money"], f[f"{s}_spent"] = (sum(c[j] for c in cash.values()) for j in (0, 1))
            streak = int(self.streak.get(s, 1))
            f[f"{s}_loss_streak"] = streak
            alive = {p["player_id"]: p for p in mine}
            lost = LOSS_MONEY[min(streak, 4)] + (PLANT_BONUS if planted and s == "t" else 0)
            for result, income in (("win", WIN_MONEY), ("lose", lost)):
                # What the team can bring into the next round, in thousands of dollars.
                keep = KEPT[s, result == "win", planted]
                f[f"{s}_power_{result}"] = sum(
                    keep * min(FULL_KIT, max(alive[i]["equip"] or 0, cash[i][0] + income) if i in alive else 0)
                    + (1 - keep if i in alive else 1) * min(FULL_KIT, cash[i][0] + income) for i in everyone) / 1000
                # Survivors keep their guns, so they need less money.
                f[f"{s}_next_buys_{result}"] = sum(
                    cash[i][0] + income >= (FULL_BUY - min(alive[i]["equip"] or 0, 3500) if i in alive else FULL_BUY)
                    for i in everyone)
        f["ct_bomb_age"] = 60.0 if planted or self.bomb_seen is None else min(60.0, (tick - self.bomb_seen) / rate)
        for s, v in self.types(players).items():
            f[f"{s}_round_type"] = v
        for n in PAIRED:
            t, ct = f[f"t_{n}"], f[f"ct_{n}"]
            f[f"{n}_lead"] = (0.0 if t != t else t) - (0.0 if ct != ct else ct)  # x != x: missing
        return f
