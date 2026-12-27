"""CS2 .dem -> match tables, through demoparser2."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from pathlib import Path

from .tables import Match, drop_reason

TICK_RATE = 64
SNAPSHOT_EVERY = 32  # ticks, so twice a second
DEFUSE_EVERY = 4     # ticks between looks at who is defusing
MIN_DEFUSE = 32      # shorter attempts are taps on the bomb, not defuses
SIDES = {2: "T", 3: "CT", "2": "T", "3": "CT", "T": "T", "CT": "CT",
         "TERRORIST": "T", "t": "T", "ct": "CT"}
REASONS = {"ct_killed": "t_elimination", "t_killed": "ct_elimination", "bomb_exploded": "exploded",
           "bomb_defused": "defused", "time_ran_out": "time",
           1: "exploded", 7: "defused", 8: "ct_elimination", 9: "t_elimination", 12: "time"}
PLAYER_PROPS = ["X", "Y", "Z", "health", "armor_value", "has_helmet", "has_defuser",
                "current_equip_value", "is_alive", "team_num", "team_rounds_total",
                "team_clan_name", "inventory", "last_place_name", "comp_rank_type"]
FEWEST = 4  # players a team needs for a round to be rated in the app; tested in reports/matchmaking.md
MODES = {11: "Premier", 12: "Competitive"}  # Valve matchmaking; other servers write -1
EVENTS = ["round_freeze_end", "round_end", "player_death", "player_hurt", "bomb_planted",
          "bomb_defused"]
GRENADES = {"Smoke Grenade": "smokes", "Flashbang": "flashes", "High Explosive Grenade": "hes",
            "Molotov": "fires", "Incendiary Grenade": "fires"}
PRIMARY = {
    "awp": ["AWP"],
    "rifle": ["AK-47", "M4A4", "M4A1-S", "Galil AR", "FAMAS", "AUG", "SG 553", "SSG 08", "G3SG1",
              "SCAR-20"],
    "other": ["MAC-10", "MP9", "MP7", "MP5-SD", "UMP-45", "P90", "PP-Bizon", "Nova", "XM1014",
              "Sawed-Off", "MAG-7", "M249", "Negev"],
}
PRIMARY_CLASS = {w: c for c, ws in PRIMARY.items() for w in ws}


def _none(v):
    """demoparser2 marks missing values as None or NaN depending on the column."""
    return None if v is None or (isinstance(v, float) and math.isnan(v)) else v


def _id(v) -> str | None:
    v = _none(v)
    if v is None or str(v) in ("", "0"):
        return None
    return str(int(v)) if isinstance(v, float) else str(v)


def _side(v) -> str | None:
    v = _none(v)
    return SIDES.get(int(v) if isinstance(v, float) else v)


def _rows(df) -> list[dict]:
    # An event that never fired comes back as an empty list, not a DataFrame.
    return df.to_dict("records") if hasattr(df, "to_dict") else []


def _loadout(items) -> dict:
    """Grenade counts, primary weapon class and bomb from an inventory list."""
    out = {"smokes": 0, "flashes": 0, "hes": 0, "fires": 0, "primary": "none", "has_bomb": False}
    for w in items if isinstance(items, (list, tuple)) or hasattr(items, "tolist") else []:
        if w in GRENADES:
            out[GRENADES[w]] += 1
        elif w in PRIMARY_CLASS:
            out["primary"] = PRIMARY_CLASS[w]
        elif w == "C4 Explosive":
            out["has_bomb"] = True
    return out


def _person(e: dict, src: str, dst: str) -> dict:
    return {f"{dst}_id": _id(e.get(f"{src}_steamid")), f"{dst}_name": _none(e.get(f"{src}_name")),
            f"{dst}_side": _side(e.get(f"{src}_team_num"))}


def _mode(snaps: dict) -> str | None:
    """The kind of Valve matchmaking, or None for any other match, such as a professional one."""
    kinds = Counter(MODES.get(_none(p.get("comp_rank_type"))) for rows in snaps.values() for p in rows)
    return kinds.most_common(1)[0][0] if kinds else None


def _site(event: dict) -> str | None:
    """`site` in the event is an entity number, so use the planter's callout."""
    place = str(_none(event.get("user_last_place_name")) or "")
    if place.startswith("Bombsite"):
        return place[-1] if place[-1] in "AB" else None
    raw = _none(event.get("site"))
    return raw if raw in ("A", "B") else None


def _defuse_attempts(parser, windows: list[tuple[int, int]]) -> list[dict]:
    """When each defuse began and ended. Pro demos have no event for this, only a flag on the
    player, so read the flag from the plant to the end of the round."""
    ticks = [t for a, b in windows for t in range(a, b + 1, DEFUSE_EVERY)]
    out, running = [], {}
    if not ticks:
        return out
    df = parser.parse_ticks(["is_defusing", "X", "Y", "Z", "team_num"], ticks=ticks)
    for p in _rows(df[df["is_defusing"].fillna(False).astype(bool)].sort_values("tick")):
        d = running.get(p["steamid"])
        if d and p["tick"] - d["stop"] <= DEFUSE_EVERY:
            d["stop"] = p["tick"]
        else:
            running[p["steamid"]] = d = {
                "start": p["tick"], "stop": p["tick"], "player_id": _id(p["steamid"]),
                "player_name": p["name"], "player_side": _side(p["team_num"]),
                "x": p["X"], "y": p["Y"], "z": p["Z"]}
            out.append(d)
    return [d for d in out if d["stop"] - d["start"] >= MIN_DEFUSE]


def parse_dem(path: str | Path, parser=None, extras: bool = True, fewest: int = 5) -> Match:
    """Parse a CS2 demo. `parser` can be injected for tests. fewest: players a team needs at the
    start of a round; training and tests use full rounds only."""
    path = Path(path)
    if parser is None:
        from demoparser2 import DemoParser
        parser = DemoParser(str(path))
    try:
        header = parser.parse_header()
    except Exception as e:  # demoparser2 raises its own type for broken or non-demo files
        raise ValueError(f"not a readable CS2 demo ({e})") from e
    if str(header.get("map_name", "")).startswith("cs_"):
        raise ValueError("hostage maps are not supported, only bomb maps (de_)")

    # One pass for all events. An event that never fired is simply missing from the result.
    # (round_end is added by demoparser2 and is not in list_game_events, so do not filter by it.)
    xyz = ["X", "Y", "Z"]
    found = {name: _rows(df) for name, df in parser.parse_events(
        EVENTS, player=[*xyz, "team_num", "last_place_name"], other=["is_warmup_period"])}
    live = {name: sorted((r for r in found.get(name, []) if not _none(r.get("is_warmup_period"))),
                         key=lambda r: r["tick"]) for name in EVENTS}
    freeze = [r["tick"] for r in live["round_freeze_end"]]
    ends, deaths, hurts = live["round_end"], live["player_death"], live["player_hurt"]
    plants, defuses = live["bomb_planted"], live["bomb_defused"]

    # A live round is a round end paired with the last freeze end before it. Restarts
    # give extra freeze ends and are skipped by taking the last one.
    spans, prev_end = [], -1
    for e in ends:
        f = [t for t in freeze if prev_end < t < e["tick"]]
        if f:
            spans.append((f[-1], e["tick"], e))
        prev_end = e["tick"]

    wanted = sorted({t for f, end, _ in spans for t in [*range(f, end, SNAPSHOT_EVERY), end]})
    snaps = defaultdict(list)
    if wanted:
        for p in _rows(parser.parse_ticks(PLAYER_PROPS, ticks=wanted)):
            if _side(p.get("team_num")):
                snaps[p["tick"]].append(p)

    attempts = _defuse_attempts(parser, [(p["tick"], end) for f, end, _ in spans
                                         for p in plants if f <= p["tick"] <= end])

    rows: dict[str, list[dict]] = {k: [] for k in ("rounds", "kills", "damages", "bomb", "players")}
    dropped: Counter = Counter()
    rn = 0
    for f, end, e in spans:
        inside = lambda evs: [x for x in evs if f <= x["tick"] <= end]
        start = {s: [p for p in snaps[f] if _side(p["team_num"]) == s and _none(p["is_alive"])]
                 for s in ("T", "CT")}
        score = {s: next((int(p["team_rounds_total"]) for p in start[s]
                          if _none(p.get("team_rounds_total")) is not None), 0) for s in start}
        team = {s: next((p["team_clan_name"] for p in start[s]
                         if _none(p.get("team_clan_name"))), None) for s in start}
        rk, rp, rd = inside(deaths), inside(plants), inside(defuses)
        reason = _none(e.get("reason"))
        r = {"round_num": rn + 1, "start_tick": f, "freeze_end_tick": f, "end_tick": end,
             "winner": _side(e.get("winner")), "reason": REASONS.get(reason, str(reason)),
             "plant_tick": rp[0]["tick"] if rp else None, "site": _site(rp[0]) if rp else None,
             "t_score": score["T"], "ct_score": score["CT"],
             "t_team": team["T"], "ct_team": team["CT"]}
        why = drop_reason(r, len(start["T"]), len(start["CT"]), bool(rd), len(rk),
                          sum("knife" in str(k.get("weapon")) or "bayonet" in str(k.get("weapon"))
                              for k in rk), fewest)
        if why:
            dropped[why] += 1
            continue
        rn += 1
        rows["rounds"].append(r)
        for k in rk:
            flash = bool(_none(k.get("assistedflash")))
            rows["kills"].append({
                "round_num": rn, "tick": k["tick"], **_person(k, "attacker", "attacker"),
                **_person(k, "user", "victim"),
                **(_person(k, "assister", "flasher") if flash else {}),
                **{f"{d}_{a.lower()}": _none(k.get(f"{s}_{a}"))
                   for s, d in (("attacker", "attacker"), ("user", "victim")) for a in xyz},
                "weapon": k.get("weapon"), "headshot": bool(_none(k.get("headshot")))})
        for d in inside(hurts):
            rows["damages"].append({
                "round_num": rn, "tick": d["tick"], **_person(d, "attacker", "attacker"),
                **_person(d, "user", "victim"), "hp": int(_none(d.get("dmg_health")) or 0),
                "armor": int(_none(d.get("dmg_armor")) or 0), "weapon": d.get("weapon")})
        for action, evs in (("plant", rp[:1]), ("defuse", rd[:1])):
            for b in evs:
                rows["bomb"].append({
                    "round_num": rn, "tick": b["tick"], "action": action, "site": r["site"],
                    **_person(b, "user", "player"),
                    **{a.lower(): _none(b.get(f"user_{a}")) for a in xyz}})
        for a in (a for a in attempts if f <= a["start"] <= end):
            who = {k: a[k] for k in ("player_id", "player_name", "player_side", "x", "y", "z")}
            rows["bomb"].append({"round_num": rn, "tick": a["start"], "action": "defuse_start",
                                 "site": r["site"], **who})
            if not rd or a["stop"] < rd[0]["tick"] - 2 * DEFUSE_EVERY:
                rows["bomb"].append({"round_num": rn, "tick": a["stop"] + DEFUSE_EVERY, "action": "defuse_stop",
                                     "site": r["site"], **who})
        for t in [*range(f, end, SNAPSHOT_EVERY), end]:
            for p in snaps[t]:
                hp = int(_none(p["health"]) or 0)
                rows["players"].append({
                    "round_num": rn, "tick": t, "player_id": _id(p["steamid"]), "name": p["name"],
                    "side": _side(p["team_num"]), "alive": bool(_none(p["is_alive"])) and hp > 0,
                    "hp": hp, "armor": int(_none(p["armor_value"]) or 0),
                    "helmet": bool(_none(p["has_helmet"])), "defuser": bool(_none(p["has_defuser"])),
                    "equip": int(_none(p["current_equip_value"]) or 0),
                    "x": p["X"], "y": p["Y"], "z": p["Z"], **_loadout(p.get("inventory")),
                    "place": _none(p.get("last_place_name"))})
    meta = {"match_id": path.stem, "map_id": path.stem,
            "map_name": header.get("map_name", "unknown"), "date": None,
            "tick_rate": float(TICK_RATE), "event": None, "patch": header.get("patch_version"), "mode": _mode(snaps),
            "match_name": path.stem}
    if not rows["rounds"]:
        raise ValueError("no complete rounds found with at least four players in each team. Only normal 5v5 matches work, and the file must be complete")
    match = Match.from_rows(meta, rows, dropped).without_uncounted_rounds()
    if extras:
        from .extras import read_extras
        match.extras = read_extras(parser, match.players)
    return match


def load_match(path: str | Path) -> Match:
    """Open a CS2 .dem, or a folder of already parsed tables."""
    path = Path(path)
    if path.is_dir():
        return Match.load(path)
    if path.suffix == ".dem":
        return parse_dem(path, fewest=FEWEST)
    raise ValueError(f"Unsupported file type: {path.name} (expected a CS2 .dem file)")
