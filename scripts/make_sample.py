"""Make a small sample file from one ESTA match: same format, only the fields we read.

Usage: python scripts/make_sample.py <ESTA path, e.g. data/lan/xxx.json.xz> <output.json.xz>
The result is a modified copy of ESTA data and stays under CC BY-SA 4.0.
"""

import json
import lzma
import sys
import tempfile
from pathlib import Path

from download_data import RAW, fetch

TOP = ["matchId", "demoId", "mapName", "tickRate", "competitionName", "matchDate", "matchName"]
ROUND = ["roundNum", "isWarmup", "startTick", "freezeTimeEndTick", "endTick", "endOfficialTick",
         "tScore", "ctScore", "endTScore", "endCTScore", "ctTeam", "tTeam", "winningSide",
         "roundEndReason"]
PEOPLE = ["attackerSteamID", "attackerName", "attackerSide", "victimSteamID", "victimName", "victimSide"]
KILL = ["tick", *PEOPLE, "flashThrowerSteamID", "flashThrowerName", "flashThrowerSide", "weapon",
        "isHeadshot", "attackerX", "attackerY", "attackerZ", "victimX", "victimY", "victimZ"]
DAMAGE = ["tick", *PEOPLE, "hpDamageTaken", "armorDamageTaken", "weapon"]
BOMB = ["tick", "bombAction", "bombSite", "playerSteamID", "playerName", "playerX", "playerY", "playerZ"]
PLAYER = ["steamID", "name", "x", "y", "z", "hp", "armor", "isAlive", "hasHelmet", "hasDefuse",
          "equipmentValue"]


def pick(d: dict, keys: list[str]) -> dict:
    return {k: round(d[k], 1) if isinstance(d.get(k), float) else d.get(k) for k in keys}


def slim(raw: dict) -> dict:
    out = {k: raw.get(k) for k in TOP}
    out["gameRounds"] = []
    for g in raw["gameRounds"]:
        r = {k: g.get(k) for k in ROUND}
        r["kills"] = [pick(k, KILL) for k in g["kills"] or []]
        r["damages"] = [pick(d, DAMAGE) for d in g["damages"] or []]
        r["bombEvents"] = [pick(b, BOMB) for b in g["bombEvents"] or []]
        r["frames"] = [{"tick": f["tick"], **{s: {"players": [pick(p, PLAYER) for p in f[s]["players"] or []]}
                                              for s in ("t", "ct")}} for f in g["frames"] or []]
        out["gameRounds"].append(r)
    return out


if __name__ == "__main__":
    src, dest = sys.argv[1], Path(sys.argv[2])
    with tempfile.TemporaryDirectory() as tmp:
        fetch(RAW + src, Path(tmp) / "m.json.xz")
        raw = json.load(lzma.open(Path(tmp) / "m.json.xz", "rt", encoding="utf-8"))
    dest.parent.mkdir(parents=True, exist_ok=True)
    with lzma.open(dest, "wt", encoding="utf-8", preset=9) as fh:
        json.dump(slim(raw), fh, separators=(",", ":"))
    print(dest, f"{dest.stat().st_size / 1e6:.2f} MB")
