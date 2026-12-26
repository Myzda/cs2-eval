"""A small hand-made match, and a stand-in for demoparser2.DemoParser that serves it."""

import math

import pandas as pd

from cs2eval.context import Sight
from cs2eval.geometry import Geometry
from cs2eval.tables import Match

T_IDS = [f"7656119800000000{i}" for i in range(5)]
CT_IDS = [f"7656119800000001{i}" for i in range(5)]


class Open(Sight):
    """No walls."""

    def covering(self, match):
        return self


class FlatMap:
    """An open map with straight-line distances: site A at (0, 0), site B at (3000, 0)."""

    sight, duels = Open({}, {}), Geometry({}).duels

    def covering(self, match):
        return self

    def distances(self, map_name, x, y, z):
        return {"A": math.dist((x, y), (0, 0)), "B": math.dist((x, y), (3000, 0))}


GEO = FlatMap()


def person(prefix, pid):
    side = None if pid is None else "T" if pid in T_IDS else "CT"
    return {f"{prefix}_id": pid, f"{prefix}_name": pid and f"p{pid[-2:]}", f"{prefix}_side": side}


def snapshot(rn, tick, dead=(), hp=None):
    return [{"round_num": rn, "tick": tick, "player_id": p, "name": f"p{p[-2:]}", "side": s,
             "alive": p not in dead, "hp": 0 if p in dead else (hp or {}).get(p, 100), "armor": 100,
             "helmet": True, "defuser": s == "CT" and i == 0, "equip": 4000,
             "x": 100.0 * i, "y": 300.0 if s == "T" else 400.0, "z": 0.0, "smokes": 1, "flashes": 2,
             "hes": 0, "fires": 1, "primary": "awp" if i == 0 else "rifle",
             "has_bomb": s == "T" and i == 1 and p not in dead, "place": "Middle"}
            for s, ids in (("T", T_IDS), ("CT", CT_IDS)) for i, p in enumerate(ids)]


def kill(rn, tick, attacker, victim, flasher=None, weapon="ak47"):
    return {"round_num": rn, "tick": tick, **person("attacker", attacker), **person("victim", victim),
            **person("flasher", flasher), "weapon": weapon, "headshot": False}


def damage(rn, tick, attacker, victim, hp, weapon="ak47"):
    return {"round_num": rn, "tick": tick, **person("attacker", attacker), **person("victim", victim),
            "hp": hp, "armor": 0, "weapon": weapon}


def tiny_match(kills=(), damages=(), bomb=(), winner="T", reason="time", end=6400, snaps=None):
    plant = next((b["tick"] for b in bomb if b["action"] == "plant"), None)
    r = {"round_num": 1, "start_tick": 0, "freeze_end_tick": 0, "end_tick": end, "winner": winner,
         "reason": reason, "plant_tick": plant, "site": "A" if plant else None, "t_score": 0,
         "ct_score": 0, "t_team": "Reds", "ct_team": "Blues"}
    meta = {"match_id": "m", "map_id": "m", "map_name": "de_test",
            "date": "2024-01-01", "tick_rate": 64.0, "match_name": "m"}
    return Match.from_rows(meta, {"rounds": [r], "kills": list(kills), "damages": list(damages),
                                  "bomb": list(bomb), "players": snaps or snapshot(1, 0)})


def bomb(tick, action, pid, site="A"):
    return {"round_num": 1, "tick": tick, "action": action, "site": site, **person("player", pid),
            "x": 0.0, "y": 0.0, "z": 0.0}


class FakeDemoParser:
    """Two rounds in demoparser2's documented output shape. Round 1: T kills all five CTs.
    Round 2: plant and defuse. A warmup kill and a post-round kill must both be ignored."""

    def parse_header(self):
        return {"map_name": "de_mirage", "server_name": "Fake Cup"}

    @staticmethod
    def _who(prefix, pid):
        return {f"{prefix}_steamid": pid, f"{prefix}_name": pid and f"p{pid[-2:]}",
                f"{prefix}_team_num": None if pid is None else 2 if pid in T_IDS else 3,
                f"{prefix}_X": 1.0, f"{prefix}_Y": 2.0, f"{prefix}_Z": 3.0}

    def parse_events(self, names, *, player=None, other=None):
        # Like the real parser: events that never happened are left out of the result.
        return [(n, self._event(n)) for n in names if n in self._rows()]

    def _event(self, name):
        return pd.DataFrame(self._rows()[name])

    def _rows(self):
        w, dead = {"is_warmup_period": False}, []
        for i, victim in enumerate(CT_IDS):
            dead.append({"tick": 1100 + 100 * i, "weapon": "ak47", "headshot": True,
                         "assistedflash": i == 0, **self._who("attacker", T_IDS[0]),
                         **self._who("user", victim),
                         **self._who("assister", T_IDS[1] if i == 0 else None), **w})
        dead.append({**dead[0], "tick": 50, "is_warmup_period": True})
        dead.append({**dead[1], "tick": 1600})
        shot = {"tick": 1090, "weapon": "weapon_ak47", **self._who("user", T_IDS[0]), **w}
        smoke = {"tick": 1050, "entityid": 7, "x": 5.0, "y": 0.0, "z": 0.0, **self._who("user", T_IDS[1]), **w}
        return {
            "weapon_fire": [shot], "smokegrenade_detonate": [smoke],
            "round_freeze_end": [{"tick": 1000, **w}, {"tick": 3000, **w}],
            "round_end": [{"tick": 1500, "winner": "T", "reason": "ct_killed", **w},
                          {"tick": 6000, "winner": "CT", "reason": "bomb_defused", **w}],
            "player_death": dead,
            "player_hurt": [{"tick": d["tick"], "dmg_health": 130, "dmg_armor": 5, "weapon": "ak47",
                             **{k: v for k, v in d.items() if k.startswith(("attacker", "user", "is_"))}}
                            for d in dead],
            "bomb_planted": [{"tick": 4000, "site": 401, "user_last_place_name": "BombsiteB",
                              **self._who("user", T_IDS[2]), **w}],
            "bomb_defused": [{"tick": 6000, "site": 401, "user_last_place_name": "BombsiteB",
                              **self._who("user", CT_IDS[3]), **w}],
        }

    def parse_ticks(self, props, *, players=None, ticks=None, prop_states=None):
        rows = []
        for t in ticks:
            for team, ids in ((2, T_IDS), (3, CT_IDS)):
                for i, p in enumerate(ids):
                    alive = not (team == 3 and 1100 + 100 * i <= t < 3000)
                    rows.append({"tick": t, "steamid": int(p), "name": f"p{p[-2:]}", "X": 10.0 * i,
                                 "Y": 0.0, "Z": 0.0, "health": 100 if alive else 0, "armor_value": 100,
                                 "has_helmet": True, "has_defuser": team == 3, "current_equip_value": 4500,
                                 "is_alive": alive, "team_num": team,
                                 "team_rounds_total": int(team == 2 and t >= 3000),
                                 "team_clan_name": "Reds" if team == 2 else "Blues",
                                 "yaw": 90.0, "pitch": 0.0, "flash_duration": 0.0, "active_weapon_name": "AK-47",
                                 "active_weapon_ammo": 30.0, "is_in_reload": False, "is_scoped": False,
                                 "is_walking": False, "ducking": False, "balance": 1000, "cash_spent_this_round": 3000,
                                 "approximate_spotted_by": [int(T_IDS[0])] if team == 3 and t < 1200 else [],
                                 "ct_losing_streak": 1, "t_losing_streak": 1,
                                 "is_defusing": p == CT_IDS[3] and 5680 <= t < 6000,
                                 "last_place_name": "BombsiteB", "inventory": ["Knife", "AK-47", "Smoke Grenade", "Flashbang", "Flashbang"]
                                 + (["C4 Explosive"] if p == T_IDS[2] else [])})
        return pd.DataFrame(rows)
