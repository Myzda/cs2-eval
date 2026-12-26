"""Matches from the CounterStrike-25K dataset -> match tables, without needing the demo.

The dataset (Anirudhh Ramesh, CC BY-NC 4.0) holds the player states and events of professional
matches at every tick. Two things are missing there and are worked out here: the worth of the
gear, from what each player carries, and defuse attempts, from the "use" key next to the bomb."""

from __future__ import annotations

from collections import Counter

import polars as pl

from .demo import DEFUSE_EVERY, GRENADES, MIN_DEFUSE, PRIMARY_CLASS, REASONS, SNAPSHOT_EVERY, TICK_RATE
from .extras import PISTOLS, UTILITY
from .tables import SCHEMAS, Match, drop_reason

# The game's item number -> name in demos, name in events, price.
ITEMS = {
    1: ("Desert Eagle", "deagle", 700), 2: ("Dual Berettas", "elite", 300), 3: ("Five-SeveN", "fiveseven", 500),
    4: ("Glock-18", "glock", 200), 7: ("AK-47", "ak47", 2700), 8: ("AUG", "aug", 3300), 9: ("AWP", "awp", 4750),
    10: ("FAMAS", "famas", 1950), 11: ("G3SG1", "g3sg1", 5000), 13: ("Galil AR", "galilar", 1800),
    14: ("M249", "m249", 5200), 16: ("M4A4", "m4a1", 2900), 17: ("MAC-10", "mac10", 1050), 19: ("P90", "p90", 2350),
    23: ("MP5-SD", "mp5sd", 1400), 24: ("UMP-45", "ump45", 1200), 25: ("XM1014", "xm1014", 2000),
    26: ("PP-Bizon", "bizon", 1300), 27: ("MAG-7", "mag7", 1300), 28: ("Negev", "negev", 1700),
    29: ("Sawed-Off", "sawedoff", 1100), 30: ("Tec-9", "tec9", 500), 31: ("Zeus x27", "taser", 200),
    32: ("P2000", "hkp2000", 200), 33: ("MP7", "mp7", 1400), 34: ("MP9", "mp9", 1250), 35: ("Nova", "nova", 1050),
    36: ("P250", "p250", 300), 38: ("SCAR-20", "scar20", 5000), 39: ("SG 553", "sg556", 3000),
    40: ("SSG 08", "ssg08", 1700), 43: ("Flashbang", "flashbang", 200),
    44: ("High Explosive Grenade", "hegrenade", 300), 45: ("Smoke Grenade", "smokegrenade", 300),
    46: ("Molotov", "inferno", 400), 47: ("Decoy Grenade", "decoy", 50),
    48: ("Incendiary Grenade", "inferno", 500), 49: ("C4 Explosive", "c4", 0),
    60: ("M4A1-S", "m4a1_silencer", 2900), 61: ("USP-S", "usp_silencer", 200), 63: ("CZ75-Auto", "cz75a", 500),
    64: ("R8 Revolver", "revolver", 600),
}
SIDES = {2: "T", 3: "CT"}
DEFUSE_REACH = 110.0  # units from the bomb
STATE_COLUMNS = ["tick", "player_id", "round_idx", "yaw", "pitch", "pos_x", "pos_y", "pos_z", "last_place_name",
                 "vel_x", "vel_y", "active_weapon_id", "inventory_ids", "is_scoped", "is_reloading", "ammo_clip",
                 "player_alive", "health", "armor_value", "has_helmet", "has_defuser", "has_bomb", "balance",
                 "flash_duration", "team_num", "t_score", "ct_score"]


def _name(i) -> str:
    return ITEMS[i][0] if i in ITEMS else "Knife"


def _loadout(items) -> dict:
    """Same as demo._loadout, from item numbers."""
    out = {"smokes": 0, "flashes": 0, "hes": 0, "fires": 0, "primary": "none"}
    for name in map(_name, items or []):
        if name in GRENADES:
            out[GRENADES[name]] += 1
        elif name in PRIMARY_CLASS:
            out["primary"] = PRIMARY_CLASS[name]
    return out


def _worth(g: pl.DataFrame) -> pl.DataFrame:
    """The worth of the gear at every change, as the game counts it: worked out anew when a player
    gains something, and left alone when they use, drop or lose something. A second flashbang on
    its own also changes nothing. Checked against demos of the same matches."""
    keys = ["inventory_ids", "has_helmet", "has_defuser"]
    g = g.sort("player_id", "tick")
    changed = pl.any_horizontal(pl.col(k).ne_missing(pl.col(k).shift().over("player_id")) for k in keys)
    armour = pl.col("armor_value") > pl.col("armor_value").shift().over("player_id")
    new = pl.col("player_id").ne_missing(pl.col("player_id").shift())
    out, last = [], {}
    for p in g.filter(changed | armour.fill_null(False) | new).iter_rows(named=True):
        i = p["player_id"]
        have = Counter(x for x in p["inventory_ids"] or [] if x in ITEMS)
        extra = (bool(p["has_helmet"]), bool(p["has_defuser"]), p["armor_value"] or 0)
        if i in last:
            had, was = last[i]
            got = have - had
            last[i] = have, extra
            if not any(a > b for a, b in zip(extra, was)) and (not got or (got == {43: 1} and had[43])):
                continue
        last[i] = have, extra
        worth = sum(ITEMS[x][2] * n for x, n in have.items())
        worth += (650 + 350 * extra[0] if extra[2] else 0) + 400 * extra[1]
        out.append((p["tick"], i, worth))
    return pl.DataFrame(out, schema={"tick": pl.Int64, "player_id": g.schema["player_id"], "equip": pl.Int64},
                        orient="row").sort("tick")


class LossStreaks:
    """The game's loss counter, which sets the money for losing. The rule was read off 5,000 rounds
    of demos, where it always held: a loss adds 1, the first win takes off 2 (from at most 5) and
    every further win in a row 1, and each half starts at 1."""

    def __init__(self):
        self.now, self.last = {"T": 1, "CT": 1}, None

    def start(self, played: int) -> dict:
        if played in (0, 12) or (played >= 24 and (played - 24) % 3 == 0):
            self.__init__()
        return dict(self.now)

    def end(self, winner: str) -> None:
        for s in self.now:
            if s != winner:
                self.now[s] += 1
            elif self.last == s:
                self.now[s] = max(0, self.now[s] - 1)
            else:
                self.now[s] = max(0, min(5, self.now[s]) - 2)
        self.last = winner


def _defuses(states: pl.DataFrame, use: pl.DataFrame, plant: dict, end: int) -> list[dict]:
    """Every attempt, finished or not: a CT next to the bomb, standing still and holding "use"."""
    near = states.filter(
        pl.col("tick").is_between(plant["tick"], end) & pl.col("player_alive") & (pl.col("team_num") == 3)
        & ((pl.col("pos_x") - plant["player_x"]) ** 2 + (pl.col("pos_y") - plant["player_y"]) ** 2
           + (pl.col("pos_z") - plant["player_z"]) ** 2 < DEFUSE_REACH ** 2)
        & (pl.col("vel_x") ** 2 + pl.col("vel_y") ** 2 < 100)
    ).join(use, on=["tick", "player_id"], how="semi").sort("player_id", "tick")
    out = []
    for p in near.select("player_id", "tick", "pos_x", "pos_y", "pos_z").iter_rows(named=True):
        if out and out[-1]["player_id"] == p["player_id"] and p["tick"] - out[-1]["stop"] <= DEFUSE_EVERY:
            out[-1]["stop"] = p["tick"]
        else:
            out.append({"player_id": p["player_id"], "start": p["tick"], "stop": p["tick"],
                        "x": p["pos_x"], "y": p["pos_y"], "z": p["pos_z"]})
    return [d for d in out if d["stop"] - d["start"] >= MIN_DEFUSE]


def convert(states: pl.DataFrame, events: pl.DataFrame, actions: pl.DataFrame, meta: dict) -> Match:
    states = states.select(STATE_COLUMNS).filter(pl.col("team_num").is_in([2, 3]))
    ev = {k: g.sort("tick").to_dicts() for (k,), g in events.group_by("event")}
    use = actions.filter("use").select("tick", "player_id")
    walk = actions.select("tick", "player_id", "walk")
    who = lambda i: None if i is None else f"p{i}"
    weapon = lambda i: ITEMS[i][1] if i in ITEMS else "world" if i is None else "knife"
    rows = {k: [] for k in SCHEMAS}
    looks, eco, ends, dropped, rn, streaks, after = [], [], [], {}, 0, LossStreaks(), {"T": 0, "CT": 0}
    freeze = [e["tick"] for e in ev.get("round_freeze_end", [])]
    by_round = {k[0]: g for k, g in states.group_by("round_idx")}
    prev = -1
    for e in ev.get("round_end", []):
        end, before = e["tick"], prev
        f = max((t for t in freeze if before < t < end), default=None)
        prev = end
        g = by_round.get(e["round_idx"])
        ends.append({"tick": end, "winner": e["winner"], "reason": e["reason"], "warmup": False})
        if e["winner"] not in ("T", "CT"):
            continue
        score = after if g is None else {"T": g["t_score"][0], "CT": g["ct_score"][0]}
        # Rounds that failed the dataset's checks are gone from it; the score shows who won them.
        missed = {k: score[k] - after[k] for k in score}
        if sum(score.values()) - sum(after.values()) > 0:
            dropped["not_recorded"] = dropped.get("not_recorded", 0) + sum(score.values()) - sum(after.values())
            if min(missed.values()) >= 0:  # otherwise the teams changed sides, which resets the streaks
                for k, n in missed.items():
                    for _ in range(n):
                        streaks.end(k)
        streak = streaks.start(sum(score.values()))
        after = {k: v + (e["winner"] == k) for k, v in score.items()}
        streaks.end(e["winner"])
        if f is None or g is None or g["tick"].min() > f + SNAPSHOT_EVERY or g["tick"].max() < end:
            dropped["not_recorded"] = dropped.get("not_recorded", 0) + 1
            continue
        first = max(f, g["tick"].min())
        wanted = [*range(f, end, SNAPSHOT_EVERY), end]
        snap = g.filter(pl.col("tick").is_in([first, *wanted])).join(walk, on=["tick", "player_id"], how="left",
                                                                     maintain_order="left")
        snap = snap.sort("tick").join_asof(_worth(g), on="tick", by="player_id", check_sortedness=False)
        begin = snap.filter(pl.col("tick") == first).to_dicts()
        side = {p["player_id"]: SIDES[p["team_num"]] for p in begin}
        inside = lambda k: [x for x in ev.get(k, []) if f <= x["tick"] <= end]
        kills, plants, defused = inside("player_death"), inside("bomb_planted"), inside("bomb_defused")
        plant = plants[0] if plants else None
        site = (plant["site"] or "")[-1:] if plant else None
        r = {"round_num": rn + 1, "start_tick": f, "freeze_end_tick": f, "end_tick": end, "winner": e["winner"],
             "reason": REASONS.get(e["reason"], str(e["reason"])), "plant_tick": plant and plant["tick"],
             "site": site if site in ("A", "B") else None,
             "t_score": begin[0]["t_score"] if begin else 0, "ct_score": begin[0]["ct_score"] if begin else 0,
             "t_team": None, "ct_team": None}
        for tick, now in ((f, score), (end, after)):
            eco += [{"tick": tick, "steamid": who(i), "team_num": 2 if w == "T" else 3, "team_rounds_total": now[w],
                     "t_losing_streak": streak["T"], "ct_losing_streak": streak["CT"]} for i, w in side.items()]
        alive = lambda s: sum(side[p["player_id"]] == s and p["player_alive"] for p in begin)
        why = drop_reason(r, alive("T"), alive("CT"), bool(defused), len(kills),
                          sum(weapon(k["weapon_id"]) == "knife" for k in kills))
        if why:
            dropped[why] = dropped.get(why, 0) + 1
            continue
        rn += 1
        rows["rounds"].append(r)
        person = lambda i, k: {f"{k}_id": who(i), f"{k}_name": who(i), f"{k}_side": side.get(i)}
        for k in kills:
            rows["kills"].append({"round_num": rn, "tick": k["tick"], **person(k["attacker_id"], "attacker"),
                                  **person(k["player_id"], "victim"), "weapon": weapon(k["weapon_id"]),
                                  "headshot": bool(k["headshot"]),
                                  **{f"{a}_{c}": k[f"{b}_{c}"] for a, b in (("attacker", "attacker"), ("victim", "player"))
                                     for c in "xyz"}})
        for d in inside("player_hurt"):
            rows["damages"].append({"round_num": rn, "tick": d["tick"], **person(d["attacker_id"], "attacker"),
                                    **person(d["player_id"], "victim"), "hp": d["dmg_health"] or 0,
                                    "armor": d["dmg_armor"] or 0, "weapon": weapon(d["weapon_id"])})
        for action, b in (("plant", plant), ("defuse", defused[0] if defused else None)):
            if b:
                rows["bomb"].append({"round_num": rn, "tick": b["tick"], "action": action, "site": r["site"],
                                     **person(b["player_id"], "player"), **{c: b[f"player_{c}"] for c in "xyz"}})
        for a in _defuses(g, use, plant, end) if plant else []:
            base = {"round_num": rn, "site": r["site"], **person(a["player_id"], "player"),
                    **{c: a[c] for c in "xyz"}}
            rows["bomb"].append({**base, "tick": a["start"], "action": "defuse_start"})
            if not defused or a["stop"] < defused[0]["tick"] - 2 * DEFUSE_EVERY:
                rows["bomb"].append({**base, "tick": a["stop"] + DEFUSE_EVERY, "action": "defuse_stop"})
        for p in snap.iter_rows(named=True):
            t = f if p["tick"] == first else p["tick"]
            if t == f and p["tick"] != first:
                continue
            hp = p["health"] or 0
            guns = ",".join(n for n in map(_name, p["inventory_ids"] or []) if n in PRIMARY_CLASS or n in PISTOLS)
            up = bool(p["player_alive"]) and hp > 0
            rows["players"].append({"round_num": rn, "tick": t, "player_id": who(p["player_id"]),
                                    "name": who(p["player_id"]), "side": SIDES[p["team_num"]], "alive": up, "hp": hp,
                                    "armor": p["armor_value"] or 0, "helmet": bool(p["has_helmet"]),
                                    "defuser": bool(p["has_defuser"]), "x": p["pos_x"], "y": p["pos_y"], "z": p["pos_z"],
                                    "has_bomb": bool(p["has_bomb"]), "place": p["last_place_name"],
                                    "equip": p["equip"] or 0, **_loadout(p["inventory_ids"])})
            if up:
                looks.append({"tick": t, "steamid": who(p["player_id"]), "yaw": p["yaw"], "pitch": p["pitch"],
                              "flash_duration": p["flash_duration"], "active_weapon_name": _name(p["active_weapon_id"]),
                              "active_weapon_ammo": float(p["ammo_clip"] or 0), "is_in_reload": bool(p["is_reloading"]),
                              "is_scoped": bool(p["is_scoped"]), "is_walking": bool(p["walk"]), "balance": p["balance"],
                              "cash_spent_this_round": 0, "guns": guns})
    if not rows["rounds"]:
        raise ValueError("no complete 5v5 rounds")
    m = Match.from_rows({"tick_rate": float(TICK_RATE), "date": None, "event": None, "patch": None, **meta}, rows, dropped)
    m = m.without_uncounted_rounds()
    m.extras = {
        "looks": pl.DataFrame(looks, infer_schema_length=None),
        "utility": pl.DataFrame(
            [{"event": n, "tick": x["tick"], "entity": x["entity_id"], "player_id": who(x["player_id"]),
              "x": x["event_x"], "y": x["event_y"], "z": x["event_z"]} for n in UTILITY for x in ev.get(n, [])],
            schema={"event": pl.String, "tick": pl.Int64, "entity": pl.Int64, "player_id": pl.String,
                    "x": pl.Float64, "y": pl.Float64, "z": pl.Float64}).sort("tick"),
        "ends": pl.DataFrame(ends),
        "eco": pl.DataFrame(eco, infer_schema_length=None)}
    return m
