import polars as pl
import pytest

from cs2eval.cs2 import load_match, parse_dem
from cs2eval.esta import true_end_tick
from cs2eval.tables import SCHEMAS, Match, drop_reason
from fakes import FakeDemoParser


def test_esta_tables(match):
    assert match.rounds.height >= 16
    for name, schema in SCHEMAS.items():
        assert dict(getattr(match, name).schema) == schema
    first = pl.col("tick") == pl.col("tick").min().over("round_num")
    per_side = (match.players.filter(first)
                .group_by("round_num", "side").agg(pl.col("alive").sum()))
    assert per_side.height == 2 * match.rounds.height
    assert set(per_side["alive"]) == {5}


def test_esta_scores_follow_winners(match):
    r = match.rounds
    total = r["t_score"] + r["ct_score"]
    if not match.dropped_rounds:
        assert total.to_list() == list(range(r.height))


def test_no_event_after_round_end(match):
    for name in ("kills", "damages", "bomb", "players"):
        late = getattr(match, name).join(match.rounds.select("round_num", "end_tick"), on="round_num")
        assert late.filter(pl.col("tick") > pl.col("end_tick")).is_empty()


def test_parquet_round_trip(match, tmp_path):
    match.save(tmp_path)
    again = Match.load(tmp_path)
    assert again.meta == match.meta
    assert all(getattr(again, n).equals(getattr(match, n)) for n in SCHEMAS)


def test_true_end_includes_the_deciding_kill():
    deaths = [{"tick": t, "victimSide": "CT"} for t in (10, 20, 30, 40, 101)]
    g = {"endTick": 100, "endOfficialTick": 700, "roundEndReason": "TerroristsWin", "kills": deaths}
    assert true_end_tick(g, 128) == 101
    assert true_end_tick({**g, "kills": deaths[:4]}, 128) == 100


def test_cs2_adapter():
    m = parse_dem("match.dem", parser=FakeDemoParser())
    assert m.meta["map_name"] == "de_mirage" and m.meta["game"] == "CS2"
    assert m.rounds["winner"].to_list() == ["T", "CT"]
    assert m.rounds["reason"].to_list() == ["t_elimination", "defused"]
    assert m.rounds["site"].to_list() == [None, "B"]
    assert m.rounds["t_score"].to_list() == [0, 1]
    assert m.rounds["t_team"][0] == "Reds"
    assert m.kills.height == 5  # neither the warmup kill nor the one after the round
    assert m.kills["flasher_id"].null_count() == 4
    # Event ids are strings and tick ids are integers in demoparser2; they must match up.
    assert set(m.kills["victim_id"]) <= set(m.players["player_id"])
    assert m.bomb["action"].to_list() == ["plant", "defuse"]


def test_cs2_demo_runs_through_the_whole_pipeline(model):
    from cs2eval.report import to_html, to_markdown
    from cs2eval.wpa import accounting_error, analyze
    a = analyze(parse_dem("match.dem", parser=FakeDemoParser()), model)
    assert accounting_error(a) < 1e-9
    assert "trained on CS:GO" in to_html(a) and "(pass)" in to_markdown(a)


def test_unsupported_file(tmp_path):
    f = tmp_path / "x.txt"
    f.write_text("hi")
    with pytest.raises(ValueError, match="Unsupported"):
        load_match(f)


def test_broken_demo_gives_a_clear_error(tmp_path):
    """Uses the real demoparser2."""
    f = tmp_path / "x.dem"
    f.write_bytes(bytes(range(256)) * 20)
    with pytest.raises(ValueError, match="not a readable CS2 demo"):
        load_match(f)


def test_drop_rules():
    ok = {"winner": "T", "freeze_end_tick": 1, "end_tick": 9, "reason": "time", "plant_tick": None}
    assert drop_reason(ok, 5, 5, False, 7, 0) is None
    assert drop_reason(ok, 5, 4, False, 7, 0) == "not_5v5"
    assert drop_reason(ok, 5, 5, False, 5, 5) == "knife"
    assert drop_reason({**ok, "winner": None}, 5, 5, False, 0, 0) == "no_winner"
    assert drop_reason({**ok, "reason": "exploded"}, 5, 5, False, 0, 0) == "missing_plant"
