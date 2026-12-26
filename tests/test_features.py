import math

import polars as pl
import pytest

from cs2eval.dataset import match_states
from cs2eval.state import replay
from cs2eval.train import split_by_date
from fakes import CT_IDS, SITES, T_IDS, bomb, damage, kill, snapshot, tiny_match


def steps(m):
    [(_, s)] = replay(m, SITES)
    return s


def test_start_state():
    f = steps(tiny_match())[0].after
    assert (f["t_alive"], f["ct_alive"], f["t_hp"], f["ct_defusers"]) == (5, 5, 500, 1)
    assert f["secs_since_plant"] == -1 and f["bomb_site"] == "none"
    assert f["t_dist_a"] == 300 and f["ct_dist_a"] == 400
    assert math.isclose(f["t_dist_b"], math.dist((400, 300), (1000, 0)))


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
    df = match_states(match, model.sites)
    assert df["round_num"].n_unique() == match.rounds.height
    assert df.group_by("round_num").agg(pl.col("t_win").n_unique())["t_win"].max() == 1
    assert df["t_alive"].is_between(0, 5).all() and df["ct_alive"].is_between(1, 5).all()
    assert df["t_hp"].is_between(0, 500).all()
    assert df["t_dist_a"].drop_nulls().min() >= 0


@pytest.mark.parametrize("share", [0.5, 0.8])
def test_split_never_shares_a_match_or_date(share):
    df = pl.DataFrame({"match_id": [str(i // 3) for i in range(60)],
                       "date": [f"2022-01-{1 + i // 6:02d}" for i in range(60)]})
    old, new, cut = split_by_date(df, share)
    assert old.height + new.height == 60 and new.height
    assert not set(old["match_id"]) & set(new["match_id"])
    assert old["date"].max() < cut <= new["date"].min()
