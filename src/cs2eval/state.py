"""Replay a round from the canonical tables, giving the game state before and after
every event. The dataset and the WPA code both use this, so they cannot drift apart."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
from typing import Iterator

from .geometry import Geometry
from .tables import Match

SIDES = ("t", "ct")
LOADOUT = ("smokes", "flashes", "hes", "fires", "awps", "rifles")
FEATURES = [
    "map_name", "secs_since_freeze", "secs_since_plant", "bomb_planted", "bomb_site", "score_diff",
    *[f"{s}_{f}" for f in ("alive", "hp", "armor", "equip", "helmets") for s in SIDES], "ct_defusers",
    # walking distance of the closest player to each site, and players close to it
    *[f"{s}_{f}_{x}" for f in ("dist", "near") for s in SIDES for x in "ab"],
    # where the bomb is before the plant, and whether it is lying on the ground
    "bomb_down", "bomb_dist_a", "bomb_dist_b",
    *[f"{s}_{f}" for f in LOADOUT for s in SIDES],
]
NEAR = 1200.0  # game units of walking, about 5 seconds
BOMB_WEAPONS = {"c4", "planted_c4"}
BOMB_SECONDS = 40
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


class _Round:
    def __init__(self, r: dict, map_name: str, tick_rate: float, geo: Geometry):
        self.r, self.map_name, self.rate, self.geo = r, map_name, tick_rate, geo
        self.players: dict[str, dict] = {}
        self.plant_tick: int | None = None
        self.site: str | None = None
        self.defused = False
        self.bomb_pos: tuple | None = None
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
                carried, self.bomb_pos = True, pos
            for site, d in self.geo.distances(self.map_name, *pos).items():
                key = f"{s}_dist_{site.lower()}"
                if not f[key] <= d:  # also true when f[key] is NaN
                    f[key] = d
                f[f"{s}_near_{site.lower()}"] += d < NEAR
        if not planted and self.bomb_pos:
            f["bomb_down"] = int(not carried)
            for site, d in self.geo.distances(self.map_name, *self.bomb_pos).items():
                f[f"bomb_dist_{site.lower()}"] = d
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
            if self.site is None and e["x"] is not None:  # no callout at that spot: closest site
                d = self.geo.distances(self.map_name, e["x"], e["y"], e["z"])
                self.site = min(d, key=d.get) if d else None
        elif kind == "defuse":
            self.defused = True


def is_blast(e: dict, plant_tick: int | None, rate: float) -> bool:
    """Killed or hurt by the bomb. CS2 gives blast damage an empty weapon name."""
    return (e["weapon"] or "").lower() in BOMB_WEAPONS or bool(
        not e["weapon"] and e["attacker_id"] is None and plant_tick
        and e["tick"] >= plant_tick + BOMB_SECONDS * rate)


def replay_round(match: Match, r: dict, tables: dict, geo: Geometry) -> Iterator[Step]:
    """Yield the start state, each event with its before/after states, and a state every 5 s."""
    rate = match.meta["tick_rate"]
    st = _Round(r, match.meta["map_name"], rate, geo)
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


def replay(match: Match, geo: Geometry) -> Iterator[tuple[dict, list[Step]]]:
    geo = geo.covering(match)
    by_round = {}
    for name in ("kills", "damages", "bomb", "players"):
        groups = defaultdict(list)
        for row in getattr(match, name).iter_rows(named=True):
            groups[row["round_num"]].append(row)
        by_round[name] = groups
    for r in match.rounds.iter_rows(named=True):
        rn = r["round_num"]
        yield r, list(replay_round(match, r, {n: g[rn] for n, g in by_round.items()}, geo))
