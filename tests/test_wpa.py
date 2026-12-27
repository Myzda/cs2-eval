import polars as pl
import pytest

from cs2eval.model import WinProbModel
from cs2eval.report import to_html, to_markdown
from cs2eval.wpa import FLASH_SHARE, accounting_error, analyze
from fakes import CT_IDS, GEO, T_IDS, bomb, damage, kill, tiny_match


class HpModel:
    """A predictable model: T's share of total HP."""
    geo, match = GEO, None

    def predict(self, df, mode=None):
        return (df["t_hp"] / (df["t_hp"] + df["ct_hp"])).fill_nan(0.5).to_numpy()


def ledger(m):
    a = analyze(m, HpModel())
    assert accounting_error(a) < 1e-12
    return a, {(r["player_id"], r["role"]): r["value"] for r in a.ledger.iter_rows(named=True)}


def test_accounting_on_a_real_match(analysis):
    assert accounting_error(analysis) < 1e-9
    r = analysis.rounds
    gap = r["attributed"] + r["unattributed"] - (r["outcome"] - r["start_wp"])
    assert gap.abs().max() < 1e-9


def test_model_is_sane(analysis, model):
    assert analysis.curve["wp"].is_between(0, 1).all()
    # A kill of an opponent never hurts the killer's side (monotone constraints).
    kills = analysis.ledger.filter(pl.col("role") == "kill")
    assert kills["value"].min() > -0.02
    assert isinstance(model, WinProbModel)


def test_players_and_swings(analysis):
    p = analysis.players()
    assert p.height >= 10 and p["team"].n_unique() == 2
    assert p["wpa"].sum() == pytest.approx(analysis.ledger["value"].sum())
    s = analysis.swings()
    assert s.height == 10 and s["size"].is_sorted(descending=True)


def test_kill_split_by_damage_and_flash():
    m = tiny_match(damages=[damage(1, 100, T_IDS[0], CT_IDS[0], 40)],
                   kills=[kill(1, 200, T_IDS[1], CT_IDS[0], flasher=T_IDS[2])])
    a, led = ledger(m)
    v = a.events.filter(pl.col("kind") == "kill")["delta_t"][0]
    assert v > 0
    assert led[T_IDS[2], "flash_assist"] == pytest.approx(v * FLASH_SHARE)
    assert led[T_IDS[1], "kill"] == pytest.approx(v * (1 - FLASH_SHARE) * 0.6)
    assert led[T_IDS[0], "damage_assist"] == pytest.approx(v * (1 - FLASH_SHARE) * 0.4)
    assert led[CT_IDS[0], "death"] == pytest.approx(-v)


def test_enemy_flash_gets_no_credit():
    _, led = ledger(tiny_match(kills=[kill(1, 200, T_IDS[1], CT_IDS[0], flasher=CT_IDS[2])]))
    assert (CT_IDS[2], "flash_assist") not in led


def test_teamkill_and_fall_are_charged_to_the_right_player():
    _, led = ledger(tiny_match(kills=[kill(1, 100, T_IDS[0], T_IDS[1]), kill(1, 200, None, CT_IDS[0])]))
    assert led[T_IDS[0], "teamkill"] < 0 and (T_IDS[1], "death") not in led
    assert led[CT_IDS[0], "self"] < 0


def test_defuse_gets_the_rest_of_the_round():
    m = tiny_match(bomb=[bomb(640, "plant", T_IDS[0]), bomb(1280, "defuse", CT_IDS[0])],
                   winner="CT", reason="defused", end=1280)
    a, led = ledger(m)
    assert a.events["wp_after"][-1] == 0.0
    assert led[CT_IDS[0], "defuse"] == pytest.approx(0.5)


def test_explosion_deaths_are_nobodys_fault():
    m = tiny_match(bomb=[bomb(640, "plant", T_IDS[0])], reason="exploded", end=3200,
                   damages=[damage(1, 3200, None, CT_IDS[1], 30, weapon="")],
                   kills=[kill(1, 3200, None, CT_IDS[0], weapon="planted_c4")])
    a, led = ledger(m)
    assert not led.keys() & {(CT_IDS[0], "self"), (CT_IDS[1], "self")}
    assert a.rounds["unattributed"][0] == pytest.approx(0.5)


def test_reports(analysis):
    page = to_html(analysis)
    assert page.startswith("<!DOCTYPE html>") and "Eval graph" in page
    md = to_markdown(analysis)
    assert "(pass)" in md and "The 10 biggest swings" in md


def test_report_escapes_player_names(match, model):
    import copy
    m = copy.copy(match)
    evil = "<script>alert(1)</script>"
    m.players = m.players.with_columns(name=pl.lit(evil))
    m.kills = m.kills.with_columns(attacker_name=pl.lit(evil), victim_name=pl.lit(evil))
    assert evil not in to_html(analyze(m, model))


def test_weapon_names(analysis):
    from cs2eval.report import WEAPONS, weapon_name
    assert weapon_name("knife_karambit") == "knife" and weapon_name("m4a1_silencer") == "M4A1-S"
    used = {w for w in analysis.events["weapon"].drop_nulls() if w and "knife" not in w and w != "bayonet"}
    assert used <= set(WEAPONS)


def test_play_labels():
    from cs2eval.plays import gain_label, loss_label
    assert [gain_label(*x) for x in ((0.4, 0.2), (0.3, 0.2), (0.12, 0.5), (0.05, 0.5))] == ["brilliant", "great", "good", None]
    assert [loss_label(*x) for x in ((0.3, 0.8), (0.3, 0.5), (0.1, 0.8), (0.02, 0.8))] == ["blunder", "mistake", "inaccuracy", None]


def test_labels_of_a_match(analysis):
    p = analysis.plays().join(analysis.events, on="event_id")
    bad = p.filter(pl.col("label").is_in(["blunder", "mistake", "inaccuracy"]) & (pl.col("actor_side") != pl.col("victim_side")))
    assert bad.height and (bad["player_id"] == bad["victim_id"]).all() and (bad["traders"].list.len() == 0).all()
    miss = p.filter(pl.col("label") == "miss")
    assert all(i in t for i, t in miss.select("player_id", "traders").iter_rows())
    assert p.filter(pl.col("label") == "blunder").height < p.height / 4


def test_only_a_finished_defuse_is_labelled(analysis):
    p = analysis.plays().join(analysis.events.select("event_id", "kind"), on="event_id")
    assert not p.filter(pl.col("kind").is_in(["defuse_start", "defuse_stop", "damage"])).height
    done = analysis.events.filter(pl.col("kind") == "defuse")["event_id"]
    assert set(p.filter(pl.col("kind") == "defuse")["event_id"]) <= set(done)
