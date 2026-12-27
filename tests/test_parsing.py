import polars as pl
import pytest

from cs2eval.demo import load_match, parse_dem
from cs2eval.tables import SCHEMAS, Match, drop_reason
from fakes import CT_IDS, T_IDS, FakeDemoParser, kill


def test_tables(match):
    assert match.rounds.height >= 16
    for name, schema in SCHEMAS.items():
        assert dict(getattr(match, name).schema) == schema
    first = pl.col("tick") == pl.col("tick").min().over("round_num")
    per_side = (match.players.filter(first)
                .group_by("round_num", "side").agg(pl.col("alive").sum()))
    assert per_side.height == 2 * match.rounds.height
    assert set(per_side["alive"]) == {5}


def test_scores_follow_winners(match):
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


def test_cs2_adapter():
    m = parse_dem("match.dem", parser=FakeDemoParser())
    assert m.meta["map_name"] == "de_mirage"
    assert m.rounds["winner"].to_list() == ["T", "CT"]
    assert m.rounds["reason"].to_list() == ["t_elimination", "defused"]
    assert m.rounds["site"].to_list() == [None, "B"]
    assert m.rounds["t_score"].to_list() == [0, 1]
    assert m.rounds["t_team"][0] == "Reds"
    assert m.kills.height == 5  # neither the warmup kill nor the one after the round
    assert m.kills["flasher_id"].null_count() == 4
    # Event ids are strings and tick ids are integers in demoparser2; they must match up.
    assert set(m.kills["victim_id"]) <= set(m.players["player_id"])
    first = m.players.row(0, named=True)
    assert (first["smokes"], first["flashes"], first["fires"], first["primary"]) == (1, 2, 0, "rifle")
    assert m.players.filter("has_bomb")["player_id"].n_unique() == 1
    assert m.bomb["action"].to_list() == ["plant", "defuse_start", "defuse"]
    assert m.bomb["tick"].to_list() == [4000, 5680, 6000]


def test_cs2_demo_runs_through_the_whole_pipeline(model):
    from cs2eval.report import to_html, to_markdown
    from cs2eval.wpa import accounting_error, analyze
    a = analyze(parse_dem("match.dem", parser=FakeDemoParser()), model)
    assert accounting_error(a) < 1e-9
    assert "Eval graph" in to_html(a) and "(pass)" in to_markdown(a)


def test_rounds_that_did_not_count_are_dropped():
    """A knife round leaves the score at 0-0, so the next round starts from the same total."""
    r = {"start_tick": 0, "winner": "T", "reason": "t_elimination", "t_team": "Reds", "ct_team": "Blues"}
    rounds = [{**r, "round_num": i + 1, "freeze_end_tick": 1000 * i, "end_tick": 1000 * i + 500,
               "t_score": t, "ct_score": 0} for i, t in enumerate([0, 0, 1])]
    kills = [kill(i, 1000 * i - 900, T_IDS[0], CT_IDS[0]) for i in (1, 2, 3)]
    m = Match.from_rows({}, {"rounds": rounds, "kills": kills}, {"knife": 1}).without_uncounted_rounds()
    assert m.rounds["round_num"].to_list() == [1, 2]
    assert m.rounds["freeze_end_tick"].to_list() == [1000, 2000]
    assert m.kills["tick"].to_list() == [1100, 2100] and m.kills["round_num"].to_list() == [1, 2]
    assert m.dropped_rounds == {"knife": 1, "not_counted": 1}


def test_hostage_maps_are_refused():
    parser = FakeDemoParser()
    parser.parse_header = lambda: {"map_name": "cs_italy"}
    with pytest.raises(ValueError, match="hostage"):
        parse_dem("match.dem", parser=parser)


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


def test_matchmaking_is_recognised():
    from cs2eval.demo import _mode
    snaps = lambda kind: {1: [{"comp_rank_type": kind}] * 9 + [{}]}
    assert _mode(snaps(11)) == "Premier" and _mode(snaps(12)) == "Competitive"
    assert _mode(snaps(11.0)) == "Premier"
    assert _mode(snaps(-1)) is None and _mode(snaps(float("nan"))) is None and _mode({}) is None


def test_left_out_rounds_keep_their_place_and_the_score_is_the_real_one(model):
    from cs2eval.report import final_score, left_out, to_html
    from cs2eval.wpa import analyze

    class Leaver(FakeDemoParser):
        """The first round starts without some of the CTs."""

        gone = CT_IDS[3:]

        def parse_ticks(self, props, **k):
            df = super().parse_ticks(props, **k)
            return df[~((df["tick"] < 3000) & df["steamid"].isin([int(i) for i in self.gone]))].reset_index(drop=True)

    full = analyze(parse_dem("match.dem", parser=FakeDemoParser()), model)
    assert left_out(full) == "" and full.match.rounds["round_num"].to_list() == [1, 2]
    a = analyze(parse_dem("match.dem", parser=Leaver(), fewest=4), model)
    assert a.match.rounds["round_num"].to_list() == [2]
    assert final_score(a) == final_score(full)
    assert left_out(a) == "1 of 2 rounds is not rated (round 1): a team had fewer than four players."
    assert left_out(a) in to_html(a)

    class One(Leaver):
        gone = CT_IDS[4:]

    assert parse_dem("match.dem", parser=One()).rounds.height == 1  # training uses full rounds only
    a = analyze(parse_dem("match.dem", parser=One(), fewest=4), model)
    assert a.match.rounds["round_num"].to_list() == [1, 2] and left_out(a) == ""
