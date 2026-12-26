"""Replay a round from the canonical tables, giving the game state before and after
every event. The dataset and the WPA code both use this, so they cannot drift apart."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator

import polars as pl

from .tables import Match

# map -> site -> (x, y, z)
Sites = dict[str, dict[str, tuple[float, float, float]]]

FEATURES = [
    "map_name", "secs_since_freeze", "secs_since_plant", "bomb_planted", "bomb_site",
    "t_alive", "ct_alive", "t_hp", "ct_hp", "t_armor", "ct_armor", "t_equip", "ct_equip",
    "t_helmets", "ct_helmets", "ct_defusers", "score_diff",
    "t_dist_a", "t_dist_b", "ct_dist_a", "ct_dist_b",
]
BOMB_WEAPONS = {"c4", "planted_c4"}
SAMPLE_SECONDS = 5
NAN = float("nan")


@dataclass
class Step:
    kind: str                # start | time | damage | kill | plant | defuse
    tick: int
    after: dict              # features just after
    before: dict | None = None   # features just before (events only)
    event: dict | None = None
    # Rules-based result once the round is decided: 1.0 T won, 0.0 CT won, else None.
    decided_before: float | None = None
    decided_after: float | None = None
    # kill events: HP damage dealt to the victim, by attacker id, including the last hit
    damage_by: dict | None = None


def site_centroids(matches: list[Match]) -> Sites:
    """Mean planter position per map and site."""
    plants = pl.concat([
        m.bomb.filter((pl.col("action") == "plant") & pl.col("site").is_not_null()
                      & pl.col("x").is_not_null())
        .with_columns(map_name=pl.lit(m.meta["map_name"])) for m in matches])
    out: Sites = {}
    agg = plants.group_by("map_name", "site").agg(pl.col("x", "y", "z").median()).sort("map_name", "site")
    for r in agg.iter_rows(named=True):
        out.setdefault(r["map_name"], {})[r["site"]] = (r["x"], r["y"], r["z"])
    return out


def sites_for(match: Match, known: Sites) -> dict:
    """Known sites for the map; for a map not in training, use this match's own plants."""
    name = match.meta["map_name"]
    return known.get(name) or site_centroids([match]).get(name, {})


class _Round:
    def __init__(self, r: dict, map_name: str, tick_rate: float, sites: dict):
        self.r, self.map_name, self.rate, self.sites = r, map_name, tick_rate, sites
        self.players: dict[str, dict] = {}
        self.plant_tick: int | None = None
        self.site: str | None = None
        self.defused = False
        self.damage: dict[str, dict[str, int]] = defaultdict(lambda: defaultdict(int))

    def snapshot(self, rows: list[dict]) -> None:
        for p in rows:
            old = self.players.get(p["player_id"])
            new = dict(p)
            if old:  # HP never rises within a round and nobody comes back to life
                new["hp"] = min(old["hp"], p["hp"]) if p["alive"] else old["hp"]
                # A death is applied by its kill event, not by a snapshot.
                new["alive"] = old["alive"]
                if not p["alive"]:
                    new = old
            self.players[p["player_id"]] = new

    def features(self, tick: int) -> dict:
        f = dict.fromkeys(FEATURES, 0)
        f["map_name"] = self.map_name
        f["secs_since_freeze"] = max(0.0, (tick - self.r["freeze_end_tick"]) / self.rate)
        planted = self.plant_tick is not None
        f["secs_since_plant"] = max(0.0, (tick - self.plant_tick) / self.rate) if planted else -1.0
        f["bomb_planted"] = int(planted)
        f["bomb_site"] = self.site or "none"
        f["score_diff"] = (self.r["t_score"] or 0) - (self.r["ct_score"] or 0)
        for s in "ab":
            f[f"t_dist_{s}"] = f[f"ct_dist_{s}"] = NAN
        for p in self.players.values():
            if not p["alive"]:
                continue
            s = "t" if p["side"] == "T" else "ct"
            f[f"{s}_alive"] += 1
            f[f"{s}_hp"] += p["hp"]
            f[f"{s}_armor"] += p["armor"]
            f[f"{s}_equip"] += p["equip"]
            f[f"{s}_helmets"] += p["helmet"]
            if s == "ct":
                f["ct_defusers"] += p["defuser"]
            for site, xyz in self.sites.items():
                d = math.dist((p["x"], p["y"], p["z"]), xyz)
                key = f"{s}_dist_{site.lower()}"
                if not f[key] <= d:  # also true when f[key] is NaN
                    f[key] = d
        return f

    def decided(self) -> float | None:
        if self.defused:
            return 0.0
        t = sum(p["alive"] for p in self.players.values() if p["side"] == "T")
        ct = sum(p["alive"] for p in self.players.values() if p["side"] == "CT")
        if ct == 0 and (t > 0 or self.plant_tick is not None):
            return 1.0
        if t == 0 and ct > 0 and self.plant_tick is None:
            return 0.0
        return None

    def apply(self, kind: str, e: dict) -> None:
        if kind == "damage":
            v = self.players.get(e["victim_id"])
            if v and v["alive"]:
                # Only a kill event may take a player to 0.
                hp = min(e["hp"], v["hp"] - 1)
                self.damage[e["victim_id"]][e["attacker_id"]] += hp
                self.players[e["victim_id"]] = {**v, "hp": v["hp"] - hp,
                                                "armor": max(0, v["armor"] - e["armor"])}
        elif kind == "kill":
            v = self.players.get(e["victim_id"])
            if v and v["alive"]:
                self.damage[e["victim_id"]][e["attacker_id"]] += v["hp"]
                self.players[e["victim_id"]] = {**v, "hp": 0, "alive": False}
        elif kind == "plant":
            self.plant_tick, self.site = e["tick"], e["site"]
        elif kind == "defuse":
            self.defused = True


def replay_round(match: Match, r: dict, tables: dict, sites: dict) -> Iterator[Step]:
    """Yield the start state, each event with its before/after states, and a state every 5 s."""
    rate = match.meta["tick_rate"]
    st = _Round(r, match.meta["map_name"], rate, sites)
    start, end = r["freeze_end_tick"], r["end_tick"]
    snaps = defaultdict(list)
    for p in tables["players"]:
        snaps[p["tick"]].append(p)
    first = min(snaps)
    st.snapshot(snaps.pop(first))
    yield Step("start", start, st.features(start), decided_after=st.decided())

    kills = [k for k in tables["kills"] if (k["weapon"] or "").lower() not in BOMB_WEAPONS]
    lethal = {(k["victim_id"], k["attacker_id"], k["tick"]) for k in kills}
    # At one tick: damage, kill, bomb, then the snapshot (which already shows their effect).
    items = [(k["tick"], 1, "kill", k) for k in kills]
    items += [(d["tick"], 0, "damage", d) for d in tables["damages"]
              if (d["weapon"] or "").lower() not in BOMB_WEAPONS and d["hp"] + d["armor"] > 0
              # The final hit is part of its kill, not a separate event.
              and (d["victim_id"], d["attacker_id"], d["tick"]) not in lethal]
    items += [(b["tick"], 2, b["action"], b) for b in tables["bomb"]]
    items += [(t, 3, "snapshot", rows) for t, rows in snaps.items()]
    gap = SAMPLE_SECONDS * rate
    items += [(int(start + i * gap), 4, "time", None)
              for i in range(1, int((end - start) / gap) + 1)]
    items.sort(key=lambda x: (x[0], x[1]))

    for tick, _, kind, e in items:
        if tick > end:
            break
        if kind == "snapshot":
            st.snapshot(e)
        elif kind == "time":
            yield Step("time", tick, st.features(tick), decided_after=st.decided())
        else:
            if kind in ("kill", "damage"):
                v = st.players.get(e["victim_id"])
                if v is None or not v["alive"]:
                    continue
            before, dec = st.features(tick), st.decided()
            st.apply(kind, e)
            yield Step(kind, tick, st.features(tick), before, e, dec, st.decided(),
                       dict(st.damage[e["victim_id"]]) if kind == "kill" else None)


def replay(match: Match, known_sites: Sites) -> Iterator[tuple[dict, list[Step]]]:
    sites = sites_for(match, known_sites)
    by_round = {}
    for name in ("kills", "damages", "bomb", "players"):
        groups = defaultdict(list)
        for row in getattr(match, name).iter_rows(named=True):
            groups[row["round_num"]].append(row)
        by_round[name] = groups
    for r in match.rounds.iter_rows(named=True):
        rn = r["round_num"]
        yield r, list(replay_round(match, r, {n: g[rn] for n, g in by_round.items()}, sites))
