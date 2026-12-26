"""Details the match tables leave out: view, weapon in hand, money, utility and sightings.

looks      twice a second: view, blindness, weapon in hand, ammo, reload, money, guns
sightings  eight times a second: living players an enemy has spotted, and by whom. The game's flag
           is short: most victims are only marked in the last half second before they die.
utility    every smoke, fire, flash and HE
shots      every shot
ends       every round end
eco        money, loss streaks and gear at every freeze end and round end, also of dropped rounds"""

from __future__ import annotations

from pathlib import Path

import polars as pl

from .demo import PRIMARY_CLASS

PISTOLS = {"Glock-18", "USP-S", "P2000", "P250", "Desert Eagle", "Dual Berettas", "Five-SeveN", "Tec-9",
           "CZ75-Auto", "R8 Revolver"}
LOOKS = ["yaw", "pitch", "flash_duration", "active_weapon_name", "active_weapon_ammo", "is_in_reload",
         "is_scoped", "is_walking", "ducking", "balance", "cash_spent_this_round", "inventory", "is_alive"]
MONEY = ["balance", "cash_spent_this_round", "current_equip_value", "team_num", "team_rounds_total",
         "team_clan_name", "ct_losing_streak", "t_losing_streak", "is_alive", "inventory"]
UTILITY = ["smokegrenade_detonate", "smokegrenade_expired", "inferno_startburn", "inferno_expire",
           "flashbang_detonate", "hegrenade_detonate"]
SIGHT_EVERY = 8  # ticks


def _list(v):
    return v if isinstance(v, (list, tuple)) or hasattr(v, "tolist") else []


def read_extras(dem: str | Path, players: pl.DataFrame) -> dict[str, pl.DataFrame]:
    from demoparser2 import DemoParser
    parser = DemoParser(str(dem))

    def table(props, ticks):
        df = parser.parse_ticks(props, ticks=ticks)
        if "inventory" in df:
            df["guns"] = df.pop("inventory").map(
                lambda v: ",".join(w for w in _list(v) if w in PRIMARY_CLASS or w in PISTOLS))
        if "approximate_spotted_by" in df:
            df = df[df["is_alive"].fillna(False).astype(bool)]
            df["spotted_by"] = df.pop("approximate_spotted_by").map(lambda v: ",".join(str(int(x)) for x in _list(v)))
        out = pl.from_pandas(df.reset_index(drop=True)).drop("name").with_columns(pl.col("steamid").cast(pl.String))
        return out.with_columns(pl.col(pl.Float64).cast(pl.Float32))

    out = {}
    ticks = players["tick"].unique().sort().to_list()
    out["looks"] = table(LOOKS, ticks).filter("is_alive").drop("is_alive")
    spans = players.group_by("round_num").agg(a=pl.col("tick").min(), b=pl.col("tick").max())
    dense = sorted({t for _, a, b in spans.iter_rows() for t in range(a, b + 1, SIGHT_EVERY)})
    out["sightings"] = table(["approximate_spotted_by", "is_alive"], dense).filter(pl.col("spotted_by") != "").drop("is_alive")
    ev = {n: df.to_dict("records") for n, df in parser.parse_events(
        [*UTILITY, "weapon_fire", "round_freeze_end", "round_end"], other=["is_warmup_period"])}
    out["utility"] = pl.DataFrame(
        [{"event": n, "tick": e["tick"], "entity": e["entityid"], "player_id": str(e.get("user_steamid")),
          "x": e["x"], "y": e["y"], "z": e["z"]} for n in UTILITY for e in ev.get(n, [])],
        schema={"event": pl.String, "tick": pl.Int64, "entity": pl.Int64, "player_id": pl.String,
                "x": pl.Float64, "y": pl.Float64, "z": pl.Float64}).sort("tick")
    out["shots"] = pl.DataFrame(
        [{"tick": e["tick"], "player_id": str(e.get("user_steamid")), "weapon": e["weapon"]}
         for e in ev.get("weapon_fire", [])],
        schema={"tick": pl.Int64, "player_id": pl.String, "weapon": pl.String})
    ends = [{"tick": e["tick"], "winner": str(e.get("winner")), "reason": str(e.get("reason")),
             "warmup": bool(e.get("is_warmup_period"))} for e in ev["round_end"]]
    out["ends"] = pl.DataFrame(ends)
    stops = {e["tick"] for e in ev["round_freeze_end"]} | {e["tick"] for e in ends}
    out["eco"] = table(MONEY, sorted(stops))
    return out
