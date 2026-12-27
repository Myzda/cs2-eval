"""Replay a round from the canonical tables, giving the game state before and after
every event. The dataset and the WPA code both use this, so they cannot drift apart."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator

from .context import CONTEXT, GROUPS, Context, round_feeds, with_looks
from .geometry import Geometry
from .players import describe
from .tables import Match

SIDES = ("t", "ct")
LOADOUT = ("smokes", "flashes", "hes", "fires", "awps", "rifles")
BASE = [
    "map_name", "secs_since_freeze", "secs_since_plant", "bomb_planted", "bomb_site",
    # a defuse in progress: time it still needs, and bomb time left over once it is done
    "defusing", "defuse_secs_left", "defuse_secs_spare", "score_diff",
    *[f"{s}_{f}" for f in ("alive", "hp", "armor", "equip", "helmets") for s in SIDES], "ct_defusers",
    # walking distance of the closest player to each site, and players close to it
    *[f"{s}_{f}_{x}" for f in ("dist", "near") for s in SIDES for x in "ab"],
    # where the bomb is before the plant, and whether it is lying on the ground
    "bomb_down", "bomb_dist_a", "bomb_dist_b",
    *[f"{s}_{f}" for f in LOADOUT for s in SIDES],
]
KEPT = ("trading", "positioning")  # the groups in context.py that earned their place, see reports/features.md
FEATURES = BASE + [f for g in KEPT for f in GROUPS[g]]
ALL_FEATURES = BASE + CONTEXT
PLAYERS = "players"  # next to the features: the ten players one by one, see players.py
NEAR = 1200.0  # game units of walking, about 5 seconds
BOMB_WEAPONS = {"c4", "planted_c4"}
BOMB_SECONDS = 40
DEFUSE_SECONDS, KIT_SECONDS = 10, 5
BOMB_KINDS = ("plant", "defuse_start", "defuse_stop", "defuse")
SAMPLE_SECONDS = 5
NAN = float("nan")


@dataclass
class Step:
    kind: str                # start | time | damage | kill | one of BOMB_KINDS
    tick: int
    after: dict              # features just after
    before: dict | None = None   # features just before (events only)
    event: dict | None = None
    # Rules-based result once the round is decided: 1.0 T won, 0.0 CT won, else None.
    decided_before: float | None = None
    decided_after: float | None = None
    # kill events: HP damage dealt to the victim, by attacker id, including the last hit
    damage_by: dict | None = None
    traders: list[str] | None = None  # kill events: teammates of the victim in place to trade


class _Round:
    def __init__(self, r: dict, map_name: str, tick_rate: float, geo: Geometry, context: Context):
        self.r, self.map_name, self.rate, self.geo = r, map_name, tick_rate, geo
        self.context = context
        self.players: dict[str, dict] = {}
        self.plant_tick: int | None = None
        self.site: str | None = None
        self.defused = False
        self.defuse: tuple[str, float] | None = None  # player, tick when it will be done
        self.bomb_pos: tuple | None = None
        self.speed: dict[str, float] = {}  # distance covered since the last snapshot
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
            if old:
                self.speed[p["player_id"]] = min(400.0, math.dist(*((q["x"], q["y"], q["z"]) for q in (old, new)))) / 125
            if new["alive"] and new["has_bomb"] and self.plant_tick is None:
                self.bomb_pos = (new["x"], new["y"], new["z"])
        self.context.snapshot(rows[0]["tick"], self.players)

    def features(self, tick: int) -> dict:
        f = dict.fromkeys(BASE, 0)
        f["map_name"] = self.map_name
        f["secs_since_freeze"] = max(0.0, (tick - self.r["freeze_end_tick"]) / self.rate)
        planted = self.plant_tick is not None
        f["secs_since_plant"] = max(0.0, (tick - self.plant_tick) / self.rate) if planted else -1.0
        f["bomb_planted"] = int(planted)
        f["bomb_site"] = self.site or "none"
        f["defuse_secs_left"], f["defuse_secs_spare"] = -1.0, NAN
        if self.defuse:
            left = max(0.0, (self.defuse[1] - tick) / self.rate)
            f["defusing"], f["defuse_secs_left"] = 1, left
            f["defuse_secs_spare"] = BOMB_SECONDS - f["secs_since_plant"] - left
        f["score_diff"] = (self.r["t_score"] or 0) - (self.r["ct_score"] or 0)
        for k in ("t_dist_a", "t_dist_b", "ct_dist_a", "ct_dist_b", "bomb_dist_a", "bomb_dist_b"):
            f[k] = NAN
        carried = False
        for p in self.players.values():
            if not p["alive"]:
                continue
            s = "t" if p["side"] == "T" else "ct"
            pos = (p["x"], p["y"], p["z"])
            f[f"{s}_alive"] += 1
            f[f"{s}_hp"] += p["hp"]
            f[f"{s}_armor"] += p["armor"]
            f[f"{s}_equip"] += p["equip"]
            f[f"{s}_helmets"] += p["helmet"]
            for g in ("smokes", "flashes", "hes", "fires"):
                f[f"{s}_{g}"] += p[g] or 0
            f[f"{s}_awps"] += p["primary"] == "awp"
            f[f"{s}_rifles"] += p["primary"] == "rifle"
            if s == "ct":
                f["ct_defusers"] += p["defuser"]
            if p["has_bomb"]:
                carried = True
            for site, d in self.geo.distances(self.map_name, *pos).items():
                key = f"{s}_dist_{site.lower()}"
                if not f[key] <= d:  # also true when f[key] is NaN
                    f[key] = d
                f[f"{s}_near_{site.lower()}"] += d < NEAR
        if not planted and self.bomb_pos:
            f["bomb_down"] = int(not carried)
            for site, d in self.geo.distances(self.map_name, *self.bomb_pos).items():
                f[f"bomb_dist_{site.lower()}"] = d
        f |= self.context.features(tick, self.players, self.bomb_pos, planted)
        return f | {"t_score": self.r["t_score"] or 0, "ct_score": self.r["ct_score"] or 0,
                    PLAYERS: describe(self, tick)}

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
                if self.defuse and self.defuse[0] == e["victim_id"]:
                    self.defuse = None
                self.context.killed(e, e["tick"], self.players)
        elif kind == "plant":
            self.plant_tick, self.site = e["tick"], e["site"]
            if e["x"] is not None:
                self.bomb_pos = (e["x"], e["y"], e["z"])
            if self.site is None and e["x"] is not None:  # no callout at that spot: closest site
                d = self.geo.distances(self.map_name, e["x"], e["y"], e["z"])
                self.site = min(d, key=d.get) if d else None
        elif kind == "defuse_start":
            kit = self.players.get(e["player_id"], {}).get("defuser")
            self.defuse = (e["player_id"], e["tick"] + (KIT_SECONDS if kit else DEFUSE_SECONDS) * self.rate)
        elif kind == "defuse_stop":
            self.defuse = None
        elif kind == "defuse":
            self.defused, self.defuse = True, None


def is_blast(e: dict, plant_tick: int | None, rate: float) -> bool:
    """Killed or hurt by the bomb. CS2 gives blast damage an empty weapon name."""
    return (e["weapon"] or "").lower() in BOMB_WEAPONS or bool(
        not e["weapon"] and e["attacker_id"] is None and plant_tick
        and e["tick"] >= plant_tick + BOMB_SECONDS * rate)


def replay_round(match: Match, r: dict, tables: dict, geo: Geometry, every: float, context: Context,
                 befores: bool = True) -> Iterator[Step]:
    """Yield the start state, each event with its before/after states, and a state every few seconds."""
    rate = match.meta["tick_rate"]
    st = _Round(r, match.meta["map_name"], rate, geo, context)
    start, end = r["freeze_end_tick"], r["end_tick"]
    snaps = defaultdict(list)
    for p in tables["players"]:
        snaps[p["tick"]].append(p)
    first = min(snaps)
    st.snapshot(snaps.pop(first))
    yield Step("start", start, st.features(start), decided_after=st.decided())

    kills = [k for k in tables["kills"] if not is_blast(k, r["plant_tick"], rate)]
    lethal = {(k["victim_id"], k["attacker_id"], k["tick"]) for k in kills}
    # At one tick: damage, kill, bomb, then the snapshot (which already shows their effect).
    items = [(k["tick"], 1, "kill", k) for k in kills]
    items += [(d["tick"], 0, "damage", d) for d in tables["damages"]
              if not is_blast(d, r["plant_tick"], rate) and d["hp"] + d["armor"] > 0
              # The final hit is part of its kill, not a separate event.
              and (d["victim_id"], d["attacker_id"], d["tick"]) not in lethal]
    items += [(b["tick"], 2, b["action"], b) for b in tables["bomb"]]
    items += [(t, 3, "snapshot", rows) for t, rows in snaps.items()]
    gap = every * rate
    items += [(int(start + i * gap), 4, "time", None)
              for i in range(1, int((end - start) / gap) + 1)]
    # A defuse lasts 5 or 10 seconds, so look every second while one is going on.
    begun = None
    for b in sorted(tables["bomb"], key=lambda b: b["tick"]):
        if b["action"] == "defuse_start":
            begun = b["tick"]
        elif begun is not None and b["action"] in ("defuse_stop", "defuse"):
            items += [(t, 4, "time", None) for t in range(int(begun + rate), b["tick"], int(rate))]
            begun = None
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
            if kind == "defuse_stop" and (not st.defuse or st.defuse[0] != e["player_id"]):
                continue  # the defuser was killed
            st.context.advance(tick, st.players)  # what was seen and heard before this event
            before, dec = st.features(tick) if befores else None, st.decided()
            traders = st.context.traders(e, tick, st.players) if kind == "kill" and befores else None
            st.apply(kind, e)
            yield Step(kind, tick, st.features(tick), before, e, dec, st.decided(),
                       dict(st.damage[e["victim_id"]]) if kind == "kill" else None, traders)


def replay(match: Match, geo: Geometry, every: float = SAMPLE_SECONDS,
           befores: bool = True) -> Iterator[tuple[dict, list[Step]]]:
    """befores=False skips the states just before events, which only WPA needs."""
    geo = geo.covering(match)
    sight, feeds, looks = geo.sight.covering(match), round_feeds(match), with_looks(match)
    by_round = {}
    for name in ("kills", "damages", "bomb", "players"):
        groups = defaultdict(list)
        for row in (looks if name == "players" else getattr(match, name)).iter_rows(named=True):
            groups[row["round_num"]].append(row)
        by_round[name] = groups
    for r in match.rounds.iter_rows(named=True):
        rn = r["round_num"]
        yield r, list(replay_round(match, r, {n: g[rn] for n, g in by_round.items()}, geo, every,
                                   Context(r, match.meta["map_name"], match.meta["tick_rate"], geo, sight, geo.duels, feeds[rn]), befores))
