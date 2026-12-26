"""The converter for the CounterStrike-25K dataset."""

import polars as pl

from cs2eval.cs25k import STATE_COLUMNS, LossStreaks, _worth, convert


def test_loss_streak_follows_the_game():
    s = LossStreaks()
    assert s.start(0) == {"T": 1, "CT": 1}
    for _ in range(5):
        s.end("T")
    assert s.start(5) == {"T": 0, "CT": 6}
    s.end("CT")
    assert s.start(6) == {"T": 1, "CT": 3}  # the first win takes off 2, counting from at most 5
    s.end("CT")
    assert s.start(7) == {"T": 2, "CT": 2}  # the next one takes off 1
    assert s.start(12) == {"T": 1, "CT": 1}


def test_worth_changes_only_when_something_is_gained():
    rows = [(1, [4, 43]), (2, [4]), (3, [4, 7])]
    g = pl.DataFrame([{"tick": t, "player_id": 0, "inventory_ids": i, "has_helmet": False, "has_defuser": False,
                       "armor_value": 0} for t, i in rows])
    assert _worth(g)["equip"].to_list() == [400, 2900]  # the thrown flash counts until the AK is picked up


def _player(tick, i, rnd, t_score, ct_score, alive=True):
    t = i < 5
    return dict(zip(STATE_COLUMNS, [
        tick, i, rnd, 0.0, 0.0, 100.0 * i, 0.0 if t else 500.0, 0.0, "TSpawn", 0.0, 0.0, 7, [7, 43], False, False, 30,
        alive, 100 if alive else 0, 100, True, False, i == 0, 1000, 0.0, 2 if t else 3, t_score, ct_score]))


def _event(tick, rnd, event, **more):
    cols = ("player_id", "attacker_id", "weapon_id", "headshot", "dmg_health", "dmg_armor", "player_x", "player_y",
            "player_z", "attacker_x", "attacker_y", "attacker_z", "event_x", "event_y", "event_z", "entity_id", "site",
            "winner", "reason")
    return {"tick": tick, "round_idx": rnd, "event": event, **dict.fromkeys(cols), **more}


def test_convert_with_a_missing_round_and_a_defuse():
    # Round 0: T wins. Round 1 is not in the data; the score says CT won it. Round 2: CT defuse.
    states, events, actions = [], [], []
    for rnd, start, score in ((0, 200, (0, 0)), (2, 2000, (1, 1))):
        for tick in range(start, start + 801, 4):
            for i in range(10):
                p = _player(tick, i, rnd, *score)
                if i == 5 and rnd == 2 and tick >= 2400:
                    p |= {"pos_x": 0.0, "pos_y": 0.0}  # on the bomb
                states.append(p)
                use = i == 5 and rnd == 2 and 2480 <= tick <= 2800
                actions.append({"tick": tick, "player_id": i, "use": use, "walk": False})
        events.append(_event(start, rnd, "round_freeze_end"))
    place = {"player_x": 0.0, "player_y": 0.0, "player_z": 0.0}
    events += [
        _event(300, 0, "player_death", player_id=6, attacker_id=1, weapon_id=7, headshot=True, **place),
        _event(1000, 0, "round_end", winner="T", reason="ct_killed"),
        _event(2200, 2, "bomb_planted", player_id=0, site="BombsiteB", **place),
        _event(2800, 2, "bomb_defused", player_id=5, site="BombsiteB", **place),
        _event(2800, 2, "round_end", winner="CT", reason="bomb_defused")]
    m = convert(pl.DataFrame(states), pl.DataFrame(events, infer_schema_length=None), pl.DataFrame(actions),
                {"match_id": "1", "map_id": "m", "map_name": "de_dust2"})
    assert m.rounds.select("winner", "reason", "t_score", "ct_score", "site").rows() == [
        ("T", "t_elimination", 0, 0, None), ("CT", "defused", 1, 1, "B")]
    assert m.dropped_rounds == {"not_recorded": 1}
    assert m.kills.select("weapon", "attacker_side", "victim_side").rows() == [("ak47", "T", "CT")]
    assert m.bomb.select("tick", "action").rows() == [(2200, "plant"), (2480, "defuse_start"), (2800, "defuse")]
    streaks = m.extras["eco"].filter(pl.col("tick") == 2000).select("t_losing_streak", "ct_losing_streak").unique()
    assert streaks.rows() == [(1, 0)]
    assert m.players["equip"].unique().to_list() == [2700 + 200 + 1000]
