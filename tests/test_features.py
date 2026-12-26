import math

import polars as pl
import pytest

from cs2eval.dataset import match_states
from cs2eval.state import replay
from cs2eval.geometry import Geometry, match_moves
from cs2eval.train import newest_matches
from fakes import CT_IDS, GEO, T_IDS, bomb, damage, kill, snapshot, tiny_match


def steps(m):
    [(_, s)] = replay(m, GEO)
    return s


def test_start_state():
    f = steps(tiny_match())[0].after
    assert (f["t_alive"], f["ct_alive"], f["t_hp"], f["ct_defusers"]) == (5, 5, 500, 1)
    assert f["secs_since_plant"] == -1 and f["bomb_site"] == "none"
    assert (f["t_smokes"], f["t_flashes"], f["ct_awps"], f["ct_rifles"]) == (5, 10, 1, 4)
    assert f["t_near_a"] == 5 and f["t_near_b"] == 0
    assert f["t_dist_a"] == 300 and f["ct_dist_a"] == 400
    assert math.isclose(f["t_dist_b"], math.dist((400, 300), (3000, 0)))


def test_time_samples_every_five_seconds():
    t = [s.after["secs_since_freeze"] for s in steps(tiny_match(end=64 * 21)) if s.kind == "time"]
    assert t == [5, 10, 15, 20]


def test_damage_and_kill_change_state():
    s = [x for x in steps(tiny_match(
        damages=[damage(1, 100, T_IDS[0], CT_IDS[0], 40), damage(1, 200, T_IDS[1], CT_IDS[0], 60)],
        kills=[kill(1, 200, T_IDS[1], CT_IDS[0])])) if x.event]
    assert [x.kind for x in s] == ["damage", "kill"]  # the final hit is part of the kill
    assert s[0].before["ct_hp"] == 500 and s[0].after["ct_hp"] == 460
    assert s[1].before["ct_hp"] == 460 and s[1].after["ct_hp"] == 400
    assert s[1].after["ct_alive"] == 4 and s[1].after["ct_equip"] == 16000
    assert s[1].damage_by == {T_IDS[0]: 40, T_IDS[1]: 60}


def test_snapshots_cannot_revive_or_heal():
    snaps = snapshot(1, 0) + snapshot(1, 150)  # the second one still shows full health
    m = tiny_match(kills=[kill(1, 100, T_IDS[0], CT_IDS[0])],
                   damages=[damage(1, 90, T_IDS[0], CT_IDS[1], 30)], snaps=snaps)
    last = steps(m)[-1].after
    assert last["ct_alive"] == 4 and last["ct_hp"] == 370


def test_plant_and_rules():
    kills = [kill(1, 700 + i, CT_IDS[0], p) for i, p in enumerate(T_IDS)]
    # All Ts dead with the bomb down: the round is still open.
    s = steps(tiny_match(bomb=[bomb(640, "plant", T_IDS[0])], kills=kills))
    after = next(x for x in s if x.kind == "plant").after
    assert after["bomb_planted"] == 1 and after["bomb_site"] == "A"
    assert s[-1].decided_after is None
    # Without a plant it is over.
    assert steps(tiny_match(kills=kills, winner="CT"))[-1].decided_after == 0.0


def test_dataset_rows(match, model):
    df = match_states(match, model.geo)
    assert df["round_num"].n_unique() == match.rounds.height
    assert df.group_by("round_num").agg(pl.col("t_win").n_unique())["t_win"].max() == 1
    assert df["t_alive"].is_between(0, 5).all() and df["ct_alive"].is_between(1, 5).all()
    assert df["t_hp"].is_between(0, 500).all()
    assert df["t_dist_a"].drop_nulls().min() >= 0


def test_bomb_follows_the_carrier_and_drops():
    carrier = T_IDS[1]  # starts at (100, 300)
    s = [x for x in steps(tiny_match(kills=[kill(1, 100, CT_IDS[0], carrier)])) if x.event][0]
    assert s.before["bomb_down"] == 0 and s.after["bomb_down"] == 1
    assert s.after["bomb_dist_a"] == pytest.approx(math.dist((100, 300), (0, 0)))


def test_defuse_in_progress():
    slow, kit = CT_IDS[1], CT_IDS[0]  # only the first CT has a kit
    s = steps(tiny_match(bomb=[bomb(640, "plant", T_IDS[0]), bomb(1280, "defuse_start", slow),
                               bomb(1408, "defuse_stop", slow), bomb(1920, "defuse_start", kit)],
                         kills=[kill(1, 2048, T_IDS[0], kit)]))
    by = {(x.kind, x.tick): x.after for x in s}
    f = by["defuse_start", 1280]  # 10 s after the plant, 10 s needed: 20 s to spare
    assert (f["defusing"], f["defuse_secs_left"], f["defuse_secs_spare"]) == (1, 10, 20)
    assert by["time", 1344]["defuse_secs_left"] == 9 and by["time", 1344]["defuse_secs_spare"] == 20
    assert by["defuse_stop", 1408]["defusing"] == 0
    assert by["defuse_start", 1920]["defuse_secs_left"] == 5
    assert by["kill", 2048]["defusing"] == 0  # a dead defuser stops defusing


def test_plant_without_a_callout_uses_the_closest_site():
    s = steps(tiny_match(bomb=[bomb(640, "plant", T_IDS[0], site=None)]))
    assert next(x for x in s if x.kind == "plant").after["bomb_site"] == "A"


def test_learned_distances_go_around_walls():
    """Players walk a U shape; the ends are close in a straight line but far on foot."""
    path = [(100 * i, 0) for i in range(11)] + [(1000, 100 * i) for i in range(1, 6)]
    path += [(1000 - 100 * i, 500) for i in range(1, 11)]
    rows = [{**snapshot(1, 32 * t)[0], "x": float(x), "y": float(y)} for t, (x, y) in enumerate(path)]
    plant = {**bomb(5000, "plant", T_IDS[0]), "x": 0.0, "y": 500.0}
    geo = Geometry.from_moves([match_moves(tiny_match(bomb=[plant], snaps=rows))])
    d = geo.distances("de_test", 0.0, 0.0, 0.0)["A"]
    assert 2000 < d < 3200  # 500 in a straight line, 2500 on foot
    assert geo.distances("de_test", 9999.0, 0.0, 0.0) == {}


def test_real_map_geometry(model, tmp_path):
    maps = model.geo.maps
    assert len(maps) >= 7
    for cells in maps.values():
        assert len(cells) > 400
        for site in "AB":  # every map has a known A and B site
            assert min(d.get(site, 1e9) for d in cells.values()) == 0
    model.geo.save(tmp_path / "g.parquet")
    assert Geometry.load(tmp_path / "g.parquet").maps == maps


def test_newest_matches_are_held_out_whole():
    df = pl.DataFrame({"match_id": [str(2391000 + i // 3) for i in range(60)]})
    old, new = newest_matches(df, 0.2)
    assert old.height == 48 and new.height == 12
    assert old["match_id"].cast(int).max() < new["match_id"].cast(int).min()
