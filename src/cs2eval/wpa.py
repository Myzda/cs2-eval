"""Win probability added: score every kill, damage event, plant and defuse."""

from __future__ import annotations

from dataclasses import dataclass

import polars as pl

from .model import WinProbModel
from .state import BOMB_KINDS, FEATURES, SAMPLE_SECONDS, replay
from .tables import Match

MATCH_COLUMNS = ["map_name", "t_score", "ct_score", "t_power_win", "t_power_lose", "ct_power_win", "ct_power_lose"]
BLUNDER_WP = 0.6  # a side this likely to win that then loses a big swing has blundered
FLASH_SHARE = 0.15  # of a kill's value, when a teammate's flash blinded the victim

EVENTS = {"round_num": pl.Int64, "event_id": pl.Int64, "tick": pl.Int64, "seconds": pl.Float64,
          "kind": pl.String, "actor_id": pl.String, "actor": pl.String, "actor_side": pl.String,
          "victim_id": pl.String, "victim": pl.String, "victim_side": pl.String,
          "weapon": pl.String, "headshot": pl.Boolean, "site": pl.String, "hp": pl.Int64,
          "wp_before": pl.Float64, "wp_after": pl.Float64, "delta_t": pl.Float64,
          "map_before": pl.Float64, "map_after": pl.Float64,  # chance that the team on T wins the map
          "t_alive": pl.Int64, "ct_alive": pl.Int64}
LEDGER = {"round_num": pl.Int64, "event_id": pl.Int64, "player_id": pl.String, "name": pl.String,
          "side": pl.String, "role": pl.String, "acting": pl.Boolean, "value": pl.Float64}
CURVE = {"round_num": pl.Int64, "seconds": pl.Float64, "wp": pl.Float64, "map_wp": pl.Float64}
ROUNDS = {"round_num": pl.Int64, "winner": pl.String, "reason": pl.String, "t_team": pl.String,
          "ct_team": pl.String, "t_score": pl.Int64, "ct_score": pl.Int64, "start_wp": pl.Float64,
          "outcome": pl.Float64, "attributed": pl.Float64, "unattributed": pl.Float64}


@dataclass
class Analysis:
    match: Match
    rounds: pl.DataFrame   # start WP, outcome, attributed and unattributed totals (T view)
    events: pl.DataFrame   # WP before and after each event
    ledger: pl.DataFrame   # who gets how much; value is from the player's own side
    curve: pl.DataFrame    # WP over time

    def team_names(self) -> tuple[str, str]:
        """(team that started T, team that started CT)"""
        first = self.match.rounds.sort("round_num").row(0, named=True)
        return first["t_team"] or "Started T", first["ct_team"] or "Started CT"

    def player_rounds(self) -> pl.DataFrame:
        return (self.ledger.group_by("round_num", "player_id")
                .agg(pl.col("value").sum().alias("wpa")).sort("round_num", "player_id"))

    def players(self) -> pl.DataFrame:
        """One row per player for the match, best WPA first."""
        role = lambda *r: pl.col("value").filter(pl.col("role").is_in(r)).sum()
        base = (self.match.players.sort("round_num", "tick")
                .group_by("player_id", maintain_order=True)
                .agg(pl.col("name").last(), pl.col("round_num").n_unique().alias("rounds"),
                     pl.col("side").first().alias("first_side")))
        t_name, ct_name = self.team_names()
        k = self.match.kills
        kills = (k.filter(pl.col("attacker_side") != pl.col("victim_side"))
                 .group_by(player_id="attacker_id").agg(pl.len().alias("kills")))
        deaths = k.group_by(player_id="victim_id").agg(pl.len().alias("deaths"))
        led = self.ledger.group_by("player_id").agg(
            pl.col("value").sum().alias("wpa"),
            role("kill").alias("from_kills"),
            role("damage", "damage_assist", "flash_assist").alias("from_damage_assists"),
            role("plant", "defuse").alias("from_bomb"),
            role("death", "damaged").alias("from_dying"),
            role("teamkill", "team_damage", "self").alias("from_own_goals"))
        out = base
        for t in (kills, deaths, led):
            out = out.join(t, on="player_id", how="left")
        return (out.with_columns(pl.col(pl.Float64).fill_null(0.0), pl.col("kills", "deaths").fill_null(0))
                .with_columns(team=pl.when(pl.col("first_side") == "T").then(pl.lit(t_name))
                              .otherwise(pl.lit(ct_name)),
                              wpa_per_round=pl.col("wpa") / pl.col("rounds"))
                .drop("first_side").sort("wpa", descending=True))

    def swings(self, n: int = 10) -> pl.DataFrame:
        """The biggest single changes in WP. A swing is a blunder by the losing side when that
        side was the clear favourite just before it; otherwise it is a key play."""
        behind = pl.when(pl.col("delta_t") > 0).then(1 - pl.col("wp_before")).otherwise(pl.col("wp_before"))
        return (self.events.with_columns(size=pl.col("delta_t").abs(), loser_wp=behind)
                .with_columns(label=pl.when(pl.col("loser_wp") >= BLUNDER_WP).then(pl.lit("blunder"))
                              .otherwise(pl.lit("key play")))
                .with_columns(blundered=pl.when(pl.col("label") == "key play").then(None)
                              .when((pl.col("actor_side") == pl.col("victim_side"))
                                    & pl.col("actor").is_not_null()).then(pl.col("actor"))
                              .when(pl.col("victim").is_not_null()).then(pl.col("victim"))
                              .otherwise(pl.when(pl.col("delta_t") > 0).then(pl.lit("CT"))
                                         .otherwise(pl.lit("T"))))
                .sort("size", "round_num", "tick", descending=[True, False, False]).head(n))


def _credits(kind: str, e: dict, delta_t: float, damage_by: dict | None, info: dict) -> list[tuple]:
    """(player_id, role, acting, value) rows. Acting values, turned to the T view, sum to delta_t."""
    own = lambda side: delta_t if side == "T" else -delta_t
    if kind in BOMB_KINDS:
        side = e["player_side"] or ("T" if kind == "plant" else "CT")
        # Starting, giving up and finishing a defuse all count towards the defuse.
        return [(e["player_id"], "plant" if kind == "plant" else "defuse", True, own(side))]
    a, v, vs = e["attacker_id"], e["victim_id"], e["victim_side"]
    if a is None or a == v or e["attacker_side"] is None:  # fall damage, own grenade
        return [(v, "self", True, own(vs))]
    if e["attacker_side"] == vs:  # team damage: the attacker alone is responsible
        return [(a, "teamkill" if kind == "kill" else "team_damage", True, own(vs))]
    gain = own(e["attacker_side"])
    if kind == "damage":
        return [(a, "damage", True, gain), (v, "damaged", False, -gain)]
    rows = [(v, "death", False, -gain)]
    f = e["flasher_id"]
    if f and f != a and e["flasher_side"] == e["attacker_side"]:
        rows.append((f, "flash_assist", True, gain * FLASH_SHARE))
        gain *= 1 - FLASH_SHARE
    mates = {p: hp for p, hp in (damage_by or {}).items()
             if hp > 0 and p and (p == a or info.get(p, (None, None))[1] == e["attacker_side"])}
    total = sum(mates.values())
    share = {p: hp / total for p, hp in mates.items()} if total and a in mates else {a: 1.0}
    return rows + [(p, "kill" if p == a else "damage_assist", True, gain * s) for p, s in share.items()]


def analyze(match: Match, model: WinProbModel, every: float = SAMPLE_SECONDS) -> Analysis:
    """`every`: seconds between points of the WP curve when nothing happens."""
    replayed = list(replay(match, model.geo, every))
    # Predict every state in one batch, then fill in the ones decided by the rules.
    states, fixed = [], []
    for _, steps in replayed:
        for s in steps:
            if s.before is not None:
                states.append(s.before)
                fixed.append(s.decided_before)
            states.append(s.after)
            fixed.append(s.decided_after)
    columns = [*FEATURES, *(c for c in MATCH_COLUMNS if c not in FEATURES)]
    schema = {f: pl.String if f in ("map_name", "bomb_site") else pl.Float64 for f in columns}
    # At the end of a round its last state is looked at once more, now with the result known.
    ends, at = [], 0
    for r, steps in replayed:
        at += sum(1 + (s.before is not None) for s in steps)
        ends.append((at - 1, 1.0 if r["winner"] == "T" else 0.0))
    df = pl.DataFrame(states, schema=schema, strict=False)
    wp = [p if d is None else d for p, d in zip(model.predict(df).tolist(), fixed)]
    if model.match is not None and df.height:
        map_wp = model.match.predict(df, wp).tolist()
        map_end = iter(model.match.predict(df[[i for i, _ in ends]], [o for _, o in ends]).tolist())
    else:
        map_wp, map_end = [None] * len(wp), iter([None] * len(ends))
    wp = iter(zip(wp, map_wp))

    rate = match.meta["tick_rate"]
    rounds, events, ledger, curve = [], [], [], []
    eid = 0
    for r, steps in replayed:
        rn, t0 = r["round_num"], r["freeze_end_tick"]
        first = match.players.filter(pl.col("round_num") == rn)
        info = {i: (n, s) for i, n, s in first.select("player_id", "name", "side").iter_rows()}
        outcome = 1.0 if r["winner"] == "T" else 0.0
        attributed, start_wp = 0.0, None
        for s in steps:
            sec = (s.tick - t0) / rate
            if s.before is None:
                w, mw = next(wp)
                start_wp = w if s.kind == "start" else start_wp
                curve.append((rn, sec, w, mw))
                continue
            (before, map_before), (after, map_after), e = next(wp), next(wp), s.event
            delta = after - before
            curve += [(rn, sec, before, map_before), (rn, sec, after, map_after)]
            bomb = s.kind in BOMB_KINDS
            who = "player" if bomb else "attacker"
            events.append({
                "round_num": rn, "event_id": eid, "tick": s.tick, "seconds": sec, "kind": s.kind,
                "actor_id": e[f"{who}_id"], "actor": e[f"{who}_name"], "actor_side": e[f"{who}_side"] or info.get(e[f"{who}_id"], (None, None))[1],
                "victim_id": e.get("victim_id"), "victim": e.get("victim_name"),
                "victim_side": e.get("victim_side"), "weapon": e.get("weapon"),
                "headshot": e.get("headshot"), "site": e.get("site"), "hp": e.get("hp"),
                "wp_before": before, "wp_after": after, "delta_t": delta,
                "map_before": map_before, "map_after": map_after,
                "t_alive": s.after["t_alive"], "ct_alive": s.after["ct_alive"]})
            for pid, role, acting, value in _credits(s.kind, e, delta, s.damage_by, info):
                name, side = info.get(pid, (None, None))
                ledger.append((rn, eid, pid, name, side, role, acting, value))
            attributed += delta
            eid += 1
        end = (r["end_tick"] - t0) / rate
        curve.append((rn, end, outcome, next(map_end)))
        rounds.append({**{k: r[k] for k in ("round_num", "winner", "reason", "t_team", "ct_team",
                                            "t_score", "ct_score")},
                       "start_wp": start_wp, "outcome": outcome, "attributed": attributed,
                       "unattributed": unattributed(curve, events, rn)})
    return Analysis(match, pl.DataFrame(rounds, schema=ROUNDS), pl.DataFrame(events, schema=EVENTS),
                    pl.DataFrame(ledger, schema=LEDGER, orient="row"),
                    pl.DataFrame(curve, schema=CURVE, orient="row"))


def unattributed(curve: list[tuple], events: list[dict], rn: int) -> float:
    """WP change between events: added up from the gaps, not taken as the remainder, so that
    the accounting check is a real check."""
    pts = [w for r, _, w, _ in curve if r == rn]
    ev = [(e["wp_before"], e["wp_after"]) for e in events if e["round_num"] == rn]
    total, prev = 0.0, pts[0]
    for before, after in ev:
        total += before - prev
        prev = after
    return total + pts[-1] - prev


def accounting_error(a: Analysis) -> float:
    """Largest gap, over rounds, between ledger credit + unattributed and outcome - start WP."""
    t_view = pl.when(pl.col("side") == "T").then(pl.col("value")).otherwise(-pl.col("value"))
    credit = (a.ledger.filter(pl.col("acting")).group_by("round_num")
              .agg(t_view.sum().alias("credit")))
    err = a.rounds.join(credit, on="round_num", how="left").select(
        (pl.col("credit").fill_null(0) + pl.col("unattributed")
         - (pl.col("outcome") - pl.col("start_wp"))).abs().max()).item()
    return float(err)
