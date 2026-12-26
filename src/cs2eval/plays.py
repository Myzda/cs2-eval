"""Chess-style labels for single plays.

A chess engine knows the best move; this model only sees what happened. So a label needs more
than a big swing: a death only counts against a player if no teammate was in place to trade
it. Losing a fair fight next to a teammate is not a mistake. Labels are given after the match
and may use what happened next."""

from __future__ import annotations

from typing import TYPE_CHECKING

import polars as pl

from .context import TRADE_SECONDS

if TYPE_CHECKING:
    from .wpa import Analysis

# label -> (sign, name, how it is earned)
LABELS = {
    "brilliant": ("!!", "Brilliant", "gained 35 points or more when the side had at most a 35% chance"),
    "great": ("!", "Great", "gained 20 points or more"),
    "good": ("\u2713", "Good", "gained 10 to 20 points"),
    "inaccuracy": ("?!", "Inaccuracy", "died with nobody in place to trade, costing 8 to 15 points"),
    "mistake": ("?", "Mistake", "died with nobody in place to trade, costing 15 points or more"),
    "blunder": ("??", "Blunder", "the same, costing 20 points or more when the side had at least a 60% chance; "
                                 "or killed a teammate"),
    "miss": ("\u00d7", "Missed trade", "saw the enemy who had just killed a teammate and was close enough, "
                                       "but nobody killed them within 5 seconds"),
}
BRILLIANT, GREAT, GOOD, UNDERDOG = 0.35, 0.20, 0.10, 0.35
BLUNDER, MISTAKE, INACCURACY, FAVOURITE = 0.20, 0.15, 0.08, 0.60
MISS = 0.10  # the death has to matter
SCHEMA = {"event_id": pl.Int64, "round_num": pl.Int64, "seconds": pl.Float64, "player_id": pl.String,
          "name": pl.String, "side": pl.String, "label": pl.String}


def gain_label(gain: float, before: float) -> str | None:
    """before: the acting side's win chance just before the play."""
    if gain >= BRILLIANT and before <= UNDERDOG:
        return "brilliant"
    return "great" if gain >= GREAT else "good" if gain >= GOOD else None


def loss_label(loss: float, before: float) -> str | None:
    if loss >= BLUNDER and before >= FAVOURITE:
        return "blunder"
    return "mistake" if loss >= MISTAKE else "inaccuracy" if loss >= INACCURACY else None


def plays(a: "Analysis") -> pl.DataFrame:
    rows = []
    names = {i: n for i, n in a.match.players.select("player_id", "name").unique("player_id").iter_rows()}
    for _, g in a.events.filter(pl.col("kind") != "damage").group_by("round_num", maintain_order=True):
        events = g.to_dicts()
        kills = [e for e in events if e["kind"] == "kill"]

        def add(e, player, side, label):
            if player and label:
                rows.append((e["event_id"], e["round_num"], e["seconds"], player, names.get(player), side, label))

        begun = None  # win chance of the CTs when the last defuse began
        for e in events:
            side = e["actor_side"]
            if e["kind"] == "kill" and (e["actor_id"] in (None, e["victim_id"]) or side is None):
                continue  # fell, or died to an own grenade
            gain = e["delta_t"] if side == "T" else -e["delta_t"]
            before = e["wp_before"] if side == "T" else 1 - e["wp_before"]
            if e["kind"] == "defuse_start":
                begun = before
                continue
            if e["kind"] == "defuse_stop":
                continue
            if e["kind"] == "defuse":  # worth what it added since it began; an abandoned one earns nothing
                gain, before = gain + before - (before if begun is None else begun), before if begun is None else begun
            if e["kind"] != "kill":
                add(e, e["actor_id"], side, gain_label(gain, before))
                continue
            if side == e["victim_side"]:
                add(e, e["actor_id"], side, "blunder" if gain <= -INACCURACY else "inaccuracy")
                continue
            add(e, e["actor_id"], side, gain_label(gain, before))
            traders = e["traders"] or []
            mates = e["ct_alive"] if e["victim_side"] == "CT" else e["t_alive"]  # after the death
            if not traders and mates:  # the last player alive has nobody to be traded by
                add(e, e["victim_id"], e["victim_side"], loss_label(gain, 1 - before))
            soon = [k for k in kills if 0 <= k["seconds"] - e["seconds"] <= TRADE_SECONDS and k is not e]
            over = e["seconds"] + TRADE_SECONDS > a.round_seconds(e["round_num"])
            if gain >= MISS and not over and not any(k["victim_id"] == e["actor_id"] for k in soon):
                fell = {k["victim_id"] for k in soon}
                for p in traders:
                    if p not in fell:
                        add(e, p, e["victim_side"], "miss")
    return pl.DataFrame(rows, schema=SCHEMA, orient="row")
