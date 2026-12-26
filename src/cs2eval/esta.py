"""ESTA adapter: awpy 1.x JSON (CS:GO pro matches) -> canonical tables."""

from __future__ import annotations

import json
import lzma
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

from .tables import Match, drop_reason

REASONS = {
    "TerroristsWin": "t_elimination", "CTWin": "ct_elimination", "TargetBombed": "exploded",
    "BombDefused": "defused", "TargetSaved": "time",
}

BOMB_SECONDS = 40


def _id(v) -> str | None:
    return str(v) if v else None


def _side(v) -> str | None:
    return v if v in ("T", "CT") else None


def _person(e: dict, src: str, dst: str) -> dict:
    return {f"{dst}_id": _id(e.get(f"{src}SteamID")), f"{dst}_name": e.get(f"{src}Name"),
            f"{dst}_side": _side(e.get(f"{src}Side"))}


def true_end_tick(g: dict, rate: float) -> int | None:
    """When the round was really decided.

    ESTA's endTick is often one tick before the deciding kill, and in the last round of a
    half it is about 3 seconds early, so cutting there loses the round-winning event."""
    end, official = g.get("endTick"), g.get("endOfficialTick") or 0
    if not end:
        return end
    reason = g.get("roundEndReason")
    if reason in ("TerroristsWin", "CTWin"):
        loser = "CT" if reason == "TerroristsWin" else "T"
        deaths = sorted(k["tick"] for k in g.get("kills") or [] if k.get("victimSide") == loser)
        if len(deaths) >= 5 and end < deaths[4] <= official:
            return deaths[4]
    if reason == "BombDefused":
        defuse = [b["tick"] for b in g.get("bombEvents") or [] if b["bombAction"] == "defuse"]
        if defuse and end < defuse[0] <= official:
            return defuse[0]
    if reason == "TargetBombed":
        plant = [b["tick"] for b in g.get("bombEvents") or [] if b["bombAction"] == "plant"]
        if plant and end < plant[0] + BOMB_SECONDS * rate <= official:
            return int(plant[0] + BOMB_SECONDS * rate)
    return end


def parse_esta(path: str | Path) -> Match:
    path = Path(path)
    opener = lzma.open if path.suffix == ".xz" else open
    with opener(path, "rt", encoding="utf-8") as fh:
        raw = json.load(fh)
    return convert_esta(raw)


def convert_esta(raw: dict) -> Match:
    date = None
    if raw.get("matchDate"):
        date = datetime.fromtimestamp(raw["matchDate"] / 1000, tz=timezone.utc).date().isoformat()
    meta = {
        "source": "esta", "game": "CS:GO",
        "match_id": raw.get("matchId") or raw.get("demoId"), "map_id": raw.get("demoId"),
        "map_name": raw["mapName"], "date": date, "tick_rate": float(raw.get("tickRate") or 128),
        "event": raw.get("competitionName"), "match_name": raw.get("matchName"),
    }
    rows: dict[str, list[dict]] = {k: [] for k in ("rounds", "kills", "damages", "bomb", "players")}
    dropped: Counter = Counter()
    seen = set()
    for g in raw.get("gameRounds") or []:
        rn = g["roundNum"]
        if g.get("isWarmup"):
            dropped["warmup"] += 1
            continue
        frz, end = g.get("freezeTimeEndTick"), true_end_tick(g, meta["tick_rate"])
        bomb = [b for b in g.get("bombEvents") or []
                if b["bombAction"] in ("plant", "defuse") and end and b["tick"] <= end]
        plant = next((b for b in bomb if b["bombAction"] == "plant"), None)
        r = {
            "round_num": rn, "start_tick": g.get("startTick"), "freeze_end_tick": frz,
            "end_tick": end, "winner": _side(g.get("winningSide")),
            "reason": REASONS.get(g.get("roundEndReason"), g.get("roundEndReason")),
            "plant_tick": plant["tick"] if plant else None,
            "site": plant["bombSite"] if plant and plant["bombSite"] in ("A", "B") else None,
            "t_score": g.get("tScore"), "ct_score": g.get("ctScore"),
            "t_team": g.get("tTeam"), "ct_team": g.get("ctTeam"),
        }
        kills = [k for k in g.get("kills") or [] if end and k["tick"] <= end]
        frames = [f for f in g.get("frames") or [] if frz and end and f["tick"] <= end]
        # The last frame at or before freeze end is the starting position.
        before = [f for f in frames if f["tick"] <= frz]
        frames = before[-1:] + [f for f in frames if f["tick"] > frz]
        sides = {s: (frames[0][s.lower()].get("players") or []) if frames else []
                 for s in ("T", "CT")}
        why = drop_reason(r, len(sides["T"]), len(sides["CT"]),
                          any(b["bombAction"] == "defuse" for b in bomb), len(kills),
                          sum("Knife" in (k.get("weapon") or "") for k in kills))
        if why is None and ((g.get("endTScore") or 0) + (g.get("endCTScore") or 0)
                            != (r["t_score"] or 0) + (r["ct_score"] or 0) + 1):
            why = "score_mismatch"
        if why is None and rn in seen:
            why = "duplicate"
        if why:
            dropped[why] += 1
            continue
        seen.add(rn)
        rows["rounds"].append(r)
        for k in kills:
            rows["kills"].append({
                "round_num": rn, "tick": k["tick"], **_person(k, "attacker", "attacker"),
                **_person(k, "victim", "victim"), **_person(k, "flashThrower", "flasher"),
                **{f"{w}_{a}": k.get(f"{w}{a.upper()}") for w in ("attacker", "victim")
                   for a in "xyz"},
                "weapon": k.get("weapon"), "headshot": bool(k.get("isHeadshot"))})
        for d in g.get("damages") or []:
            if d["tick"] <= end:
                rows["damages"].append({
                    "round_num": rn, "tick": d["tick"], **_person(d, "attacker", "attacker"),
                    **_person(d, "victim", "victim"), "hp": d.get("hpDamageTaken") or 0,
                    "armor": d.get("armorDamageTaken") or 0, "weapon": d.get("weapon")})
        for b in bomb:
            rows["bomb"].append({
                "round_num": rn, "tick": b["tick"], "action": b["bombAction"],
                "site": b["bombSite"] if b["bombSite"] in ("A", "B") else None,
                **_person(b, "player", "player"),
                "x": b.get("playerX"), "y": b.get("playerY"), "z": b.get("playerZ")})
        for f in frames:
            for s in ("t", "ct"):
                for p in f[s].get("players") or []:
                    rows["players"].append({
                        "round_num": rn, "tick": f["tick"], "player_id": _id(p["steamID"]),
                        "name": p["name"], "side": s.upper(),
                        "alive": bool(p["isAlive"]) and p["hp"] > 0, "hp": p["hp"],
                        "armor": p["armor"], "helmet": bool(p["hasHelmet"]),
                        "defuser": bool(p["hasDefuse"]), "equip": p["equipmentValue"],
                        "x": p["x"], "y": p["y"], "z": p["z"]})
    return Match.from_rows(meta, rows, dropped)
