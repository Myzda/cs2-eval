"""The canonical match tables. Every data source is converted to these, and
everything downstream (features, model, WPA, report) reads only these."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import polars as pl

ID, STR, INT, FLT, BOOL = pl.String, pl.String, pl.Int64, pl.Float64, pl.Boolean

SCHEMAS: dict[str, dict[str, type]] = {
    "rounds": {
        "round_num": INT, "start_tick": INT, "freeze_end_tick": INT, "end_tick": INT,
        "winner": STR, "reason": STR, "plant_tick": INT, "site": STR,
        "t_score": INT, "ct_score": INT, "t_team": STR, "ct_team": STR,
    },
    "kills": {
        "round_num": INT, "tick": INT,
        "attacker_id": ID, "attacker_name": STR, "attacker_side": STR,
        "attacker_x": FLT, "attacker_y": FLT, "attacker_z": FLT,
        "victim_id": ID, "victim_name": STR, "victim_side": STR,
        "victim_x": FLT, "victim_y": FLT, "victim_z": FLT,
        "flasher_id": ID, "flasher_name": STR, "flasher_side": STR,
        "weapon": STR, "headshot": BOOL,
    },
    "damages": {
        "round_num": INT, "tick": INT,
        "attacker_id": ID, "attacker_name": STR, "attacker_side": STR,
        "victim_id": ID, "victim_name": STR, "victim_side": STR,
        "hp": INT, "armor": INT, "weapon": STR,
    },
    "bomb": {
        "round_num": INT, "tick": INT, "action": STR, "site": STR,
        "player_id": ID, "player_name": STR, "player_side": STR,
        "x": FLT, "y": FLT, "z": FLT,
    },
    "players": {
        "round_num": INT, "tick": INT, "player_id": ID, "name": STR, "side": STR,
        "alive": BOOL, "hp": INT, "armor": INT, "helmet": BOOL, "defuser": BOOL,
        "equip": INT, "x": FLT, "y": FLT, "z": FLT,
    },
}


@dataclass
class Match:
    """One parsed map. `meta` holds match_id, map_id, map_name, date, tick_rate, ..."""

    meta: dict
    rounds: pl.DataFrame
    kills: pl.DataFrame
    damages: pl.DataFrame
    bomb: pl.DataFrame
    players: pl.DataFrame
    dropped_rounds: dict[str, int] = field(default_factory=dict)

    @classmethod
    def from_rows(cls, meta: dict, rows: dict[str, list[dict]], dropped=None) -> "Match":
        frames = {
            name: pl.DataFrame(rows.get(name, []), schema=schema, strict=False)
            for name, schema in SCHEMAS.items()
        }
        for name, df in frames.items():
            frames[name] = df.sort("round_num" if name == "rounds" else ["round_num", "tick"],
                                   maintain_order=True)
        return cls(meta=meta, dropped_rounds=dict(dropped or {}), **frames)

    def save(self, folder: str | Path) -> None:
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        for name in SCHEMAS:
            getattr(self, name).write_parquet(folder / f"{name}.parquet", compression="zstd")
        (folder / "meta.json").write_text(
            json.dumps({**self.meta, "dropped_rounds": self.dropped_rounds}, indent=1))

    @classmethod
    def load(cls, folder: str | Path) -> "Match":
        folder = Path(folder)
        meta = json.loads((folder / "meta.json").read_text())
        dropped = meta.pop("dropped_rounds", {})
        return cls(meta=meta, dropped_rounds=dropped,
                   **{n: pl.read_parquet(folder / f"{n}.parquet") for n in SCHEMAS})


def drop_reason(r: dict, n_t: int, n_ct: int, has_defuse: bool, n_kills: int,
                n_knife_kills: int) -> str | None:
    """Why a round must not be used, or None if it is a normal complete round.

    Shared by both sources so training and analysis agree on what a round is."""
    if r["winner"] not in ("T", "CT"):
        return "no_winner"
    if not r["freeze_end_tick"] or not r["end_tick"] or r["end_tick"] <= r["freeze_end_tick"]:
        return "bad_ticks"
    if n_t != 5 or n_ct != 5:
        return "not_5v5"
    if n_kills >= 3 and n_knife_kills == n_kills:
        return "knife"
    if r["reason"] == "defused" and not has_defuse:
        return "missing_defuse"
    if r["reason"] == "exploded" and r["plant_tick"] is None:
        return "missing_plant"
    return None
