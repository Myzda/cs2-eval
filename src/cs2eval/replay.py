"""Everything the 2D viewer needs for one match, as one JSON document.

Positions come from the demo eight times a second. The win chance comes from the same
analysis as the report, sampled twice a second."""

from __future__ import annotations

import base64
import gzip
import json
from bisect import bisect_right
from pathlib import Path

import numpy as np
import polars as pl

from .context import PISTOLS, ROUND_TYPES, buys, with_looks
from .demo import FEWEST, PRIMARY_CLASS, TICK_RATE, parse_dem
from .mapdraw import map_for
from .model import WinProbModel
from .report import REASONS, describe, final_score, left_out, weapon_name
from .plays import LABELS
from .reach import reach_for
from .tables import Match
from .valvemaps import improve
from .wpa import Analysis, analyze

STEP = 8              # ticks between frames
FPS = TICK_RATE // STEP
CURVE_EVERY = 0.5     # seconds
WEB = Path(__file__).parent / "web"
PROPS = ["X", "Y", "Z", "yaw", "health", "armor_value", "is_alive", "team_num", "active_weapon_name",
         "flash_duration", "inventory", "has_helmet", "has_defuser"]
# What a player carries besides guns, in the order it is shown. Knives are left out.
ITEMS = {"Zeus x27": "Zeus", "Smoke Grenade": "Smoke", "Flashbang": "Flashbang", "High Explosive Grenade": "HE grenade",
         "Molotov": "Molotov", "Incendiary Grenade": "Incendiary", "Decoy Grenade": "Decoy", "C4 Explosive": "C4"}
AFTER = 5  # seconds shown after a round is decided
# event, its end event, seconds it lasts if the end is missing
AREAS = {"smoke": ("smokegrenade_detonate", "smokegrenade_expired", 22.0),
         "fire": ("inferno_startburn", "inferno_expire", 7.0)}
BURSTS = {"flash": "flashbang_detonate", "he": "hegrenade_detonate"}
GRENADE = {"CSmokeGrenadeProjectile": "smoke", "CFlashbangProjectile": "flash", "CHEGrenadeProjectile": "he",
           "CMolotovProjectile": "fire", "CIncendiaryGrenadeProjectile": "fire", "CDecoyProjectile": "decoy"}
SILENT = ("knife", "bayonet", "grenade", "flashbang", "molotov", "decoy", "c4")


def _pack(a: np.ndarray) -> str:
    """Frame-to-frame differences as base64 int16: small once gzipped."""
    d = np.diff(np.round(a).astype(np.int64), axis=-1, prepend=0)
    return base64.b64encode(d.astype("<i2").tobytes()).decode()


def _changes(values: list) -> list:
    """[[frame, value], ...] at each change."""
    out = []
    for i, v in enumerate(values):
        if not out or out[-1][1] != v:
            out.append([i, v])
    return out


def _gear(items, helmet, kit) -> str:
    """The rifle or SMG first, then the pistol, then the rest: "AK-47|Glock-18|Smoke|Helmet"."""
    items = list(items) if isinstance(items, (list, tuple, np.ndarray)) else []
    out = [w for w in items if w in PRIMARY_CLASS] + [w for w in items if w in PISTOLS]
    out += [ITEMS[w] for w in sorted((w for w in items if w in ITEMS), key=list(ITEMS).index)]
    # Not everybody who has left has a value here, so compare with True.
    return "|".join(out + ["Helmet"] * (helmet is True or helmet == 1) + ["Defuse kit"] * (kit is True or kit == 1))


def _table(df) -> pl.DataFrame:
    return pl.from_pandas(df) if hasattr(df, "to_dict") and len(df) else pl.DataFrame()


def _stops(parser, match: Match) -> dict[int, int]:
    """Per round: the last tick to show. The game goes on for five seconds before everybody respawns."""
    over = _table(dict(parser.parse_events(["round_officially_ended"])).get("round_officially_ended"))
    over = sorted(over["tick"].to_list()) if over.height else []
    out = {}
    for rn, end in match.rounds.select("round_num", "end_tick").iter_rows():
        respawn = next((t for t in over if t > end), None)
        out[rn] = min(end + AFTER * TICK_RATE, end + AFTER * TICK_RATE if respawn is None else respawn - 1)
    return out


def _frames(parser, match: Match, index: dict[str, int], stops: dict[int, int]) -> dict[int, dict]:
    """Per round: number of frames, and per player position, view, health, armor and weapon."""
    spans = {r["round_num"]: (r["freeze_end_tick"], stops[r["round_num"]]) for r in match.rounds.iter_rows(named=True)}
    ticks = {rn: list(range(a, b + 1, STEP)) for rn, (a, b) in spans.items()}
    df = parser.parse_ticks(PROPS, ticks=sorted(t for ts in ticks.values() for t in ts))
    if "inventory" in df:
        df["gear"] = [_gear(*x) for x in zip(df["inventory"], df["has_helmet"], df["has_defuser"])]
        df = df.drop(columns=["inventory", "has_helmet", "has_defuser"])
    df = _table(df)
    # Whole numbers come as floats once somebody has left the match.
    df = df.with_columns(pl.col("steamid").cast(pl.String), pl.col("team_num", "health", "armor_value").cast(pl.Int64)).filter(
        pl.col("team_num").is_in([2, 3]))
    out = {}
    by_tick = df.sort("tick")
    all_ticks = by_tick["tick"]
    for rn, ts in ticks.items():
        ts = [t for t in ts if t <= all_ticks[-1]]  # the file can stop right after the last round
        lo, hi = all_ticks.search_sorted(ts[0], "left"), all_ticks.search_sorted(ts[-1], "right")
        players = []
        for (pid,), g in by_tick[lo:hi].group_by("steamid", maintain_order=True):
            if pid not in index or not g["is_alive"][0]:
                continue
            # Demos skip a tick now and then: hold the last known values. A player who is
            # missing until the end of the round has left.
            seen = int(g["tick"][-1])
            g = pl.DataFrame({"tick": ts}, schema={"tick": g.schema["tick"]}).join(g, on="tick", how="left").fill_null(
                strategy="forward").with_columns(is_alive=pl.col("is_alive") & (pl.col("tick") <= seen)).fill_null(strategy="backward")
            alive = g["is_alive"].to_numpy() & (g["health"].to_numpy() > 0)
            n = len(ts) if alive.all() else int(np.argmin(alive))
            g = g.head(max(n, 1))
            yaw = np.degrees(np.unwrap(np.radians(g["yaw"].to_numpy())))
            flash = g["flash_duration"].fill_null(0).to_numpy()
            # flash_duration stays set after a flash wears off, so take the moment it rises.
            hits = [i for i in range(len(flash)) if flash[i] > 0.7 and (i == 0 or flash[i] != flash[i - 1])]
            players.append({
                "i": index[pid], "side": "T" if g["team_num"][0] == 2 else "CT", "n": n,
                "pos": _pack(np.stack([g["X"].to_numpy(), g["Y"].to_numpy(), g["Z"].to_numpy(), yaw])),
                "hp": _changes(g["health"].to_list()), "armor": _changes(g["armor_value"].to_list()),
                "weapon": _changes([w or "" for w in g["active_weapon_name"].to_list()]),
                "gear": [[i, g.split("|") if g else []] for i, g in _changes(g["gear"].to_list())] if "gear" in g else [],
                "blind": [[i, round(float(flash[i]), 1)] for i in hits]})
        players.sort(key=lambda p: (p["side"], p["i"]))
        out[rn] = {"frames": len(ts), "players": players}
    return out


def _shots(parser, match: Match, index: dict[str, int], stops: dict[int, int]) -> dict[int, list]:
    """Per round: [[seconds, player, x, y], ...], with the place where the bullet ended. That is the
    player it hit, or else the wall or ground in its way."""
    out: dict[int, list] = {rn: [] for rn in stops}
    ev = {n: _table(df) for n, df in parser.parse_events(["weapon_fire", "fire_bullets", "player_hurt"])}
    fired = ev.get("weapon_fire", pl.DataFrame())
    if not fired.height:
        return out
    fired = fired.filter(~pl.col("weapon").str.contains("|".join(SILENT))).select("tick", pid=pl.col("user_steamid").cast(pl.String))
    spans = match.rounds.select("round_num", t0="freeze_end_tick").with_columns(
        stop=pl.col("round_num").replace_strict(stops, return_dtype=pl.Int64)).sort("t0")
    fired = fired.with_columns(pl.col("tick").cast(pl.Int64)).unique(["tick", "pid"], maintain_order=True).sort("tick").join_asof(
        spans.with_columns(pl.col("t0").cast(pl.Int64)), left_on="tick", right_on="t0", strategy="backward", coalesce=False).filter(
        pl.col("tick") <= pl.col("stop"), pl.col("pid").is_in(list(index)))
    if not fired.height:
        return out
    where = _table(parser.parse_ticks(["X", "Y", "Z", "pitch", "yaw"], ticks=fired["tick"].unique().sort().to_list())).select(
        pl.col("tick").cast(pl.Int64), pl.col("steamid").cast(pl.String).alias("pid"), "X", "Y", pl.col("Z") + 60, "pitch", "yaw")
    fired = fired.join(where, on=["tick", "pid"], how="left")
    exact = ev.get("fire_bullets", pl.DataFrame())
    if exact.height:  # with recoil and spread; without it the way the player looks has to do
        exact = exact.select(pl.col("tick").cast(pl.Int64), pl.col("user_steamid").cast(pl.String).alias("pid"), ox="origin_x",
                             oy="origin_y", oz="origin_z", op="angles_x", oa="angles_y").unique(["tick", "pid"])
        fired = fired.join(exact, on=["tick", "pid"], how="left").with_columns(
            X=pl.coalesce("ox", "X"), Y=pl.coalesce("oy", "Y"), Z=pl.coalesce("oz", "Z"), pitch=pl.coalesce("op", "pitch"), yaw=pl.coalesce("oa", "yaw"))
    fired = fired.drop_nulls(["X", "Y", "Z", "pitch", "yaw"]).sort("tick")
    far = reach_for(match).far(fired.select("X", "Y", "Z").to_numpy(), fired["pitch"].to_numpy(), fired["yaw"].to_numpy())
    a = np.radians(fired["yaw"].to_numpy())
    fired = fired.with_columns(ex=pl.col("X") + pl.Series(np.cos(a) * far), ey=pl.col("Y") + pl.Series(np.sin(a) * far))
    hurt = ev.get("player_hurt", pl.DataFrame())
    if hurt.height:
        # If one bullet goes through several players it ended at the last one.
        hurt = hurt.filter(~pl.col("weapon").str.contains("|".join((*SILENT, "inferno")))).select(
            pl.col("tick").cast(pl.Int64), pid=pl.col("attacker_steamid").cast(pl.String), victim=pl.col("user_steamid").cast(pl.String))
        hurt = hurt.join(where.select("tick", victim="pid", vx="X", vy="Y"), on=["tick", "victim"]).join(
            fired.select("tick", "pid", "X", "Y"), on=["tick", "pid"]).with_columns(
            d=(pl.col("vx") - pl.col("X")) ** 2 + (pl.col("vy") - pl.col("Y")) ** 2).sort("d").unique(["tick", "pid"], keep="last")
        fired = fired.join(hurt.select("tick", "pid", "vx", "vy"), on=["tick", "pid"], how="left").with_columns(
            ex=pl.coalesce("vx", "ex"), ey=pl.coalesce("vy", "ey"))
    for rn, tick, t0, pid, x, y in fired.sort("tick").select("round_num", "tick", "t0", "pid", "ex", "ey").iter_rows():
        out[rn].append([round((tick - t0) / TICK_RATE, 2), index[pid], round(x), round(y)])
    return out


def _utility(parser, match: Match, index: dict[str, int], stops: dict[int, int]) -> dict[int, dict]:
    """Per round: smokes and fires with start and end, flash and HE bursts, thrown grenades."""
    starts = match.rounds["freeze_end_tick"].to_list()
    nums = match.rounds["round_num"].to_list()
    ends = [stops[rn] for rn in nums]
    out = {rn: {"areas": [], "bursts": [], "throws": []} for rn in nums}

    def where(tick: int) -> tuple[int, float] | None:
        i = bisect_right(starts, tick) - 1
        return (nums[i], round((tick - starts[i]) / TICK_RATE, 2)) if i >= 0 and tick <= ends[i] else None

    names = [n for a, b, _ in AREAS.values() for n in (a, b)] + [*BURSTS.values()]
    ev = {n: df.to_dict("records") for n, df in parser.parse_events(names)}
    for kind, (begin, finish, lasts) in AREAS.items():
        for e in ev.get(begin, []):
            at = where(e["tick"])
            if at:
                stop = min((x["tick"] for x in ev.get(finish, []) if x["entityid"] == e["entityid"]
                            and x["tick"] > e["tick"]), default=e["tick"] + lasts * TICK_RATE)
                out[at[0]]["areas"].append([kind, at[1], round(at[1] + min((stop - e["tick"]) / TICK_RATE, lasts), 2),
                                            round(e["x"]), round(e["y"]), round(e["z"])])
    for kind, name in BURSTS.items():
        for e in ev.get(name, []):
            at = where(e["tick"])
            if at:
                out[at[0]]["bursts"].append([kind, at[1], round(e["x"]), round(e["y"]), round(e["z"])])

    g = _table(parser.parse_grenades())
    if g.height:
        g = (g.filter(pl.col("grenade_type").is_in(list(GRENADE)) & pl.col("x").is_not_nan() & pl.col("x").is_not_null())
             .sort("grenade_entity_id", "tick"))
        # Entity ids are reused, so a gap in time starts a new grenade.
        g = g.with_columns(new=(pl.col("tick").diff().over("grenade_entity_id").fill_null(999) > 16).cum_sum())
        for _, q in g.group_by("new", maintain_order=True):
            at = where(q["tick"][0])
            if not at:
                continue
            q = q.gather_every(STEP)
            xyz = q.select("x", "y", "z").to_numpy()
            # It keeps lying there after it lands; only the flight is drawn.
            moved = np.flatnonzero(np.abs(np.diff(xyz, axis=0)).sum(axis=1) > 2)
            if len(moved):
                path = xyz[:moved[-1] + 2].round().astype(int).tolist()
                out[at[0]]["throws"].append([GRENADE[q["grenade_type"][0]], at[1], path])
    return out


def _bomb(match: Match, r: dict, index: dict[str, int]) -> list:
    """[[seconds, "carried", player] or [seconds, "down" or "planted", x, y, z], ...]"""
    rn, t0 = r["round_num"], r["freeze_end_tick"]
    sec = lambda tick: round((tick - t0) / TICK_RATE, 2)
    out, last = [], None
    plant = match.bomb.filter((pl.col("round_num") == rn) & (pl.col("action") == "plant")).to_dicts()
    until = plant[0]["tick"] if plant else r["end_tick"]
    snaps = match.players.filter((pl.col("round_num") == rn) & (pl.col("tick") < until))
    for (tick,), g in snaps.sort("tick").group_by("tick", maintain_order=True):
        who = g.filter("has_bomb").to_dicts()
        if who:
            state = [sec(tick), "carried", index.get(who[0]["player_id"])]
            last = who[0]
        elif last:
            state = [sec(tick), "down", round(last["x"]), round(last["y"]), round(last["z"])]
        else:
            continue
        if not out or out[-1][1:] != state[1:]:
            out.append(state)
    if plant and plant[0]["x"] is not None:
        out.append([sec(until), "planted", *(round(plant[0][a]) for a in "xyz")])
    return out


def _money(match: Match, index: dict[str, int]) -> dict[int, dict[int, list]]:
    """Per round and player: [[frame, money], ...] at each change. The money at the very end of
    a round already belongs to the next one."""
    p = with_looks(match).join(match.rounds.select("round_num", "freeze_end_tick", "end_tick"), on="round_num")
    p = p.filter(pl.col("balance").is_not_null() & (pl.col("tick") < pl.col("end_tick"))).sort("tick")
    out: dict[int, dict[int, list]] = {}
    for (rn, pid), g in p.group_by("round_num", "player_id", maintain_order=True):
        spent = []
        for t, v in g.select((pl.col("tick") - pl.col("freeze_end_tick")) // STEP, "balance").iter_rows():
            if not spent or spent[-1][1] != v:
                spent.append([t, v])
        out.setdefault(rn, {})[index.get(pid)] = spent
    return out


def build(a: Analysis, parser) -> dict:
    m = a.match
    table = a.players().to_dicts()
    index = {p["player_id"]: i for i, p in enumerate(table)}
    stops = _stops(parser, m)
    frames, utility = _frames(parser, m, index, stops), _utility(parser, m, index, stops)
    shots = _shots(parser, m, index, stops)
    bought, money = buys(m), _money(m, index)
    for rn, f in frames.items():
        for p in f["players"]:
            p["money"] = money.get(rn, {}).get(p["i"], [])
    plays: dict[int, list] = {}
    for x in a.plays().iter_rows(named=True):
        plays.setdefault(x["round_num"], []).append([round(x["seconds"], 2), index.get(x["player_id"]), x["label"]])
    rounds = []
    won = {r["round_num"]: r for r in a.rounds.iter_rows(named=True)}
    for r in m.rounds.iter_rows(named=True):
        rn = r["round_num"]
        events = [{"t": round(e["seconds"], 2), "kind": e["kind"], "side": e["actor_side"] or e["victim_side"],
                   "who": index.get(e["actor_id"]), "victim": index.get(e["victim_id"]),
                   "weapon": weapon_name(e["weapon"]) if e["weapon"] else None, "headshot": bool(e["headshot"]),
                   "text": describe(e), "from": round(e["wp_before"], 3), "to": round(e["wp_after"], 3)}
                  for e in a.events.filter(pl.col("round_num") == rn).iter_rows(named=True) if e["kind"] != "damage"]
        curve = a.curve.filter(pl.col("round_num") == rn)
        rounds.append({
            "n": rn, "winner": r["winner"], "reason": REASONS.get(r["reason"], r["reason"]),
            "score": [r["t_score"], r["ct_score"]], "teams": [r["t_team"] or "T", r["ct_team"] or "CT"],
            "seconds": round((r["end_tick"] - r["freeze_end_tick"]) / TICK_RATE, 2),
            # seconds, chance that T wins the round, chance that the team on T wins the map
            "curve": [[round(t, 2), round(w, 3), None if mw is None else round(mw, 3)]
                      for t, w, mw in curve.select("seconds", "wp", "map_wp").iter_rows()],
            "buy": {s: [ROUND_TYPES[k], gear, cash] for s, (k, gear, cash) in bought[rn].items()},
            "unattributed": round(won[rn]["unattributed"], 3),
            "plays": plays.get(rn, []), "events": events, "bomb": _bomb(m, r, index), "shots": shots[rn], **frames[rn], **utility[rn]})
    grid = {(x["player_id"], x["round_num"]): x["wpa"] for x in a.player_rounds().iter_rows(named=True)}
    t0, s0, t1, s1 = final_score(a)
    return {
        "version": 2, "labels": {k: list(v) for k, v in LABELS.items()}, "fps": FPS, "name": m.meta["match_name"], "map": m.meta["map_name"], "mode": m.meta.get("mode"),
        "drawing": improve(m.meta["map_name"], map_for(m.meta["map_name"], m.players)), "final": [t0, s0, t1, s1], "left_out": left_out(a),
        "players": [{"name": p["name"], "team": p["team"], "k": p["kills"], "d": p["deaths"], "wpa": round(p["wpa"], 2),
                     "rounds": {rn: round(grid[p["player_id"], rn], 3) for rn in won if (p["player_id"], rn) in grid}}
                    for p in table],
        "swings": [{"round": e["round_num"], "t": round(e["seconds"], 2), "text": describe(e), "type": e["type"],
                    "from": round(e["wp_before"], 3), "to": round(e["wp_after"], 3)} for e in a.swings().iter_rows(named=True)],
        "rounds": rounds}


def from_demo(path: str | Path, model: WinProbModel | None = None, name: str | None = None) -> dict:
    """Read a .dem file and return the replay document."""
    match = parse_dem(path, fewest=FEWEST)
    if name:
        match.meta["match_name"] = name
    from demoparser2 import DemoParser
    return build(analyze(match, model or WinProbModel.load(), every=CURVE_EVERY), DemoParser(str(path)))


def pack(replay: dict) -> bytes:
    return gzip.compress(json.dumps(replay, separators=(",", ":"), allow_nan=False).encode(), 6, mtime=0)


def standalone(packed: bytes) -> str:
    """The viewer and one replay in a single HTML file that works without a server."""
    page = (WEB / "viewer.html").read_text(encoding="utf-8")
    slot = "/*REPLAY*/null"
    if slot not in page:
        raise RuntimeError("viewer.html has no place for the replay")
    return page.replace(slot, json.dumps(base64.b64encode(packed).decode()))
