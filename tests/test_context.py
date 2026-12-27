"""Trades, sight, positioning, information, economy and the match model."""

import dataclasses
import math
import random

import numpy as np
import polars as pl
import pytest

from cs2eval.context import CONTEXT, GROUPS, Duels, Sight, round_type
from cs2eval.geometry import Geometry
from cs2eval.matchwin import MatchModel, after, map_winner, t_team_won, value
from cs2eval.state import ALL_FEATURES, PLAYERS, replay
from fakes import CT_IDS, GEO, T_IDS, kill, snapshot, tiny_match


def same(a, b):
    return a == b or (isinstance(a, float) and isinstance(b, float) and (math.isnan(a) and math.isnan(b)
                                                                          or abs(a - b) < 1e-9))


def place(spots, looks=None, dead=()):
    """A match with one snapshot, players at the given places looking at the given angles."""
    rows = [{**p, **dict(zip("xyz", (*spots[p["player_id"]], 0.0)))} for p in snapshot(1, 0, dead)
            if p["player_id"] in spots]
    m = tiny_match(snaps=rows)
    m.extras["looks"] = pl.DataFrame([{
        "tick": 0, "steamid": i, "yaw": float((looks or {}).get(i, 0)), "flash_duration": 0.0,
        "active_weapon_name": "AK-47", "active_weapon_ammo": 30.0, "is_in_reload": False, "is_scoped": False,
        "is_walking": False, "balance": 1000, "cash_spent_this_round": 0, "guns": "AK-47"} for i in spots])
    return m


def first(match):
    return next(iter(replay(match, GEO)))[1][0].after


def test_every_group_is_computed(match, model):
    f = next(iter(replay(match, model.geo)))[1][0].after
    assert set(sum(GROUPS.values(), [])) <= set(CONTEXT) <= set(f) and len(CONTEXT) == len(set(CONTEXT))


def test_nothing_from_the_future(match, model):
    """Cutting the match off at a moment must not change any feature at that moment."""
    geo = Geometry(model.geo.maps, model.geo.sight.covering(match), model.geo.duels)
    full = {}
    for r, steps in replay(match, geo):
        for s in steps:
            full.setdefault((r["round_num"], s.tick, s.kind), []).append((s.before, s.after))
    for rn, t, kind in random.Random(5).sample(sorted(full), 6):
        cut = lambda d: d.filter(pl.col("tick") <= t)
        m = dataclasses.replace(
            match, rounds=match.rounds.filter(pl.col("round_num") == rn), extras={k: cut(v) for k, v in match.extras.items()},
            **{n: cut(getattr(match, n)).filter(pl.col("round_num") == rn) for n in ("kills", "damages", "bomb", "players")})
        got = [(s.before, s.after) for _, st in replay(m, geo) for s in st if (s.tick, s.kind) == (t, kind)]
        for a, b in zip(full[rn, t, kind], got, strict=True):
            for x, y in zip(a, b):
                assert x is None or not [f for f in [*ALL_FEATURES, PLAYERS] if not same(x[f], y[f])]


def test_training_and_analysis_see_the_same_states(match, model):
    one = dataclasses.replace(match, rounds=match.rounds.filter(pl.col("round_num") == 8))
    a, b = ([s.after for _, st in replay(one, model.geo, befores=x) for s in st] for x in (True, False))
    assert len(a) == len(b) and all(same(x[f], y[f]) for x, y in zip(a, b) for f in [*ALL_FEATURES, PLAYERS])


def test_crossfire_flank_and_view():
    # One CT in the middle, looking east at a T; a second T stands north of the CT.
    spots = {T_IDS[0]: (600.0, 0.0), T_IDS[1]: (0.0, 600.0), CT_IDS[0]: (0.0, 0.0)}
    f = first(place(spots, {T_IDS[0]: 180, T_IDS[1]: -90, CT_IDS[0]: 0}))
    assert f["t_crossfires"] == 1 and f["t_watching"] == 2 and f["t_pinch"] == pytest.approx(90)
    assert f["t_free_looks"] == 1 and f["ct_watching"] == 1  # the northern T is not being watched
    f = first(place({**spots, T_IDS[1]: (-600.0, 0.0)}, {T_IDS[0]: 180, T_IDS[1]: 0, CT_IDS[0]: 0}))
    assert f["t_behind"] == 1 and f["ct_unwatched"] == 1
    # Both Ts from the same direction: no crossfire.
    assert first(place({**spots, T_IDS[1]: (600.0, 50.0)}))["t_crossfires"] == 0


def test_isolated_and_trade():
    f = first(place({T_IDS[0]: (0.0, 0.0), T_IDS[1]: (3000.0, 0.0), CT_IDS[0]: (500.0, 0.0), CT_IDS[1]: (600.0, 0.0)}))
    assert (f["t_isolated"], f["ct_isolated"]) == (2, 0)
    m = tiny_match(kills=[kill(1, 100, T_IDS[0], CT_IDS[0]), kill(1, 200, CT_IDS[1], T_IDS[0])])
    steps = [s for s in next(iter(replay(m, GEO)))[1] if s.kind == "kill"]
    assert steps[0].after["ct_trade_open"] == 1 and steps[0].before["ct_trade_open"] == 0
    assert steps[1].after["ct_trade_open"] == 0 and steps[1].after["t_trade_open"] == 1  # traded


def test_walls_block_sight():
    cells = [(x, y, 0) for x in range(20) for y in range(20) if x != 10]  # a wall without a door
    v = pl.DataFrame(cells, schema=["x", "y", "z"], orient="row").with_columns(n=pl.lit(5), map_name=pl.lit("m"))
    for y in range(20):  # make the wall wide enough to notice
        v = v.filter(~((pl.col("x").is_in([9, 11])) & (pl.col("y") == y)))
    s = Sight.from_visits(v)
    a, b, c = (np.array([[x * 64.0 + 32, 640.0, 10.0]]) for x in (2, 7, 17))
    assert s.open("m", a, b)[0, 0] and not s.open("m", a, c)[0, 0]


def test_duels_are_symmetric():
    n = np.zeros((5, 5, 4))
    n[3, 0, 1] = 80  # rifles beat pistols
    n[0, 3, 1] = 20
    d = Duels(n)
    assert d.edge[3, 0, 1] > 0.5 and np.allclose(d.edge, -d.edge.transpose(1, 0, 2))


def test_round_types():
    assert [round_type(*x) for x in ((4000, 0, True), (3000, 9000, False), (13000, 2000, False),
                                     (13000, 15000, False), (25000, 0, False))] == [0, 1, 3, 2, 4]


def test_score_values():
    assert value(0, 0, 0.5, False) == pytest.approx(0.5)
    assert after(12, 11, 0.5) == (1.0, 0.5) and after(13, 5, 0.5) == 1.0 and after(11, 13, 0.5) == 0.0
    assert value(14, 12, 0.5, False) == pytest.approx(13 / 16)  # overtime, first to 16
    # A side that wins 60% as T: being about to play T for the last 5 rounds of a half helps.
    assert value(5, 6, 0.6, False) + value(6, 5, 0.6, True) == pytest.approx(1)


def test_match_model(match, model):
    assert map_winner(match) in ("T", "CT")
    won = t_team_won(match)
    assert won[1] != won[match.rounds.height] and len(won) == match.rounds.height  # one side change
    f = next(iter(replay(match, model.geo)))[1][0].after
    df = pl.DataFrame([{**f, "t_score": 11, "ct_score": 12}] * 3)
    mm = MatchModel({"de_inferno": 0.5}, 1.2, 0.05)
    p = mm.predict(df, np.array([0.0, 0.5, 1.0]))
    assert p[0] == 0 and p[0] < p[1] < p[2]  # losing this round loses the map
    rich = df.with_columns(t_score=pl.lit(5), t_power_win=pl.lit(25.0), t_power_lose=pl.lit(25.0),
                           ct_power_win=pl.lit(5.0), ct_power_lose=pl.lit(5.0))
    poor = rich.with_columns(t_power_win=pl.lit(5.0), t_power_lose=pl.lit(5.0))
    assert (mm.predict(rich, np.full(3, 0.5)) > mm.predict(poor, np.full(3, 0.5))).all()
