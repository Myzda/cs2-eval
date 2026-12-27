"""The 2D replay and the upload site, without a real demo file."""

import base64
import bz2
import gzip
import io
import json
import time

import numpy as np
import polars as pl
import pytest
from starlette.testclient import TestClient

from cs2eval import mapdraw, server, valvemaps
from cs2eval.replay import _changes, _pack, standalone


@pytest.fixture(scope="module")
def replay():
    return json.loads(gzip.decompress(server.SAMPLE.read_bytes()))


def unpack(text, rows=4):
    return np.frombuffer(base64.b64decode(text), "<i2").reshape(rows, -1).cumsum(axis=1)


def test_positions_survive_packing():
    a = np.array([[-3200.4, -3100, 5], [1, 2, 3], [11700, 11710, 11690], [350, 361, 370]])
    assert unpack(_pack(a)).tolist() == np.round(a).astype(int).tolist()
    assert _changes([100, 100, 40, 40, 0]) == [[0, 100], [2, 40], [4, 0]]


def test_sample_replay_is_complete(replay, match):
    assert len(replay["rounds"]) == match.rounds.height == 23
    for r in replay["rounds"]:
        assert len(r["players"]) == 10 and r["bomb"]
        t = [p[0] for p in r["curve"]]
        assert t == sorted(t) and t[-1] == pytest.approx(r["seconds"], abs=0.1)
        assert r["curve"][-1][1] == (1 if r["winner"] == "T" else 0)
        assert max(b - a for a, b in zip(t, t[1:])) <= 0.51  # smooth enough for a live bar
        for p in r["players"]:
            assert unpack(p["pos"]).shape[1] == p["n"] <= r["frames"]
        assert 4 < r["frames"] / replay["fps"] - r["seconds"] <= 5.2  # the seconds after the round
        loser = "CT" if r["winner"] == "T" else "T"
        if "eliminated" in r["reason"]:  # the last kill is in the picture too
            assert all(p["n"] < r["frames"] for p in r["players"] if p["side"] == loser)


def test_deaths_match_kills(replay):
    for r in replay["rounds"]:
        dead = {p["i"]: p["n"] / replay["fps"] for p in r["players"] if p["n"] < r["frames"]}
        for e in r["events"]:
            if e["kind"] == "kill" and e["t"] < r["seconds"] - 0.5:
                assert dead[e["victim"]] == pytest.approx(e["t"], abs=0.3)


def test_unknown_map_is_drawn_from_the_match(match):
    d = mapdraw.map_for("de_neverseen", match.players)
    assert d["split"] is None and d["floors"][0]["image"].startswith("data:image/png;base64,")
    f = d["floors"][0]
    p = match.players.filter("alive")
    assert f["x"] < p["x"].min() and f["y"] > p["y"].max() and f["x"] + f["w"] > p["x"].max()
    assert {"A", "B"} <= {q[0] for q in f["labels"]}


def test_floors_are_split():
    v = pl.DataFrame({"px": [i % 30 for i in range(1800)], "py": [i // 60 for i in range(1800)],
                      "pz": [-20 if i % 2 else 0 for i in range(1800)], "place": ["Ramp"] * 1800, "n": [1] * 1800})
    assert len(mapdraw.draw("de_nuke", v)["floors"]) == 2 and len(mapdraw.draw("de_dust2", v)["floors"]) == 1
    assert mapdraw._label("TopofMid") == "Top of Mid" and mapdraw._label("CTSpawn") == "CT Spawn"


def test_valve_images_replace_the_drawing(replay, monkeypatch, tmp_path):
    from PIL import Image
    monkeypatch.setenv(valvemaps.OFF, "0")
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path))
    drawn = replay["drawing"]
    assert valvemaps.improve("de_inferno", drawn) is drawn  # nothing downloaded: keep the drawing
    valvemaps.folder().mkdir(parents=True)
    im = Image.new("RGBA", (1024, 1024))
    im.paste((90, 90, 90, 255), (100, 200, 900, 1000))
    im.save(valvemaps.folder() / "de_inferno-default.png")
    f = valvemaps.improve("de_inferno", drawn)["floors"][0]
    assert f["x"] == round(-2087 + 92 * 4.9) and f["y"] == round(3870 - 192 * 4.9)
    assert f["labels"] == drawn["floors"][0]["labels"]
    monkeypatch.setattr(valvemaps, "SHA512", "wrong")
    monkeypatch.setattr(valvemaps.urllib.request, "urlopen", lambda *a, **k: io.BytesIO(b"tampered"))
    assert valvemaps.fetch() is False


def test_single_file_replay():
    page = standalone(server.SAMPLE.read_bytes())
    assert "/*REPLAY*/null" not in page and len(page) > 100_000


def test_unpack_checks_files(tmp_path):
    f, demo = tmp_path / "a.dem", server.DEMO_MAGIC + b"x" * 5000
    for blob in (demo, gzip.compress(demo), bz2.compress(demo), bz2.compress(demo[:900]) + bz2.compress(demo[900:]), server.zstandard.compress(demo)):
        f.write_bytes(blob)
        server.unpack(f)
        assert f.read_bytes() == demo
    for blob, why in ((b"HL2DEMO\0", "CS:GO"), (b"hello", "not a CS2 demo"),
                      (gzip.compress(demo)[:40], "damaged"), (b"\x1f\x8bjunkjunk", "damaged")):
        f.write_bytes(blob)
        with pytest.raises(server.BadUpload, match=why):
            server.unpack(f)
    f.write_bytes(gzip.compress(server.DEMO_MAGIC + bytes(3_000_000)))  # small file, large content
    with pytest.raises(server.BadUpload, match="too large"):
        server.unpack(f, limit=1_000_000)
    assert [p.name for p in tmp_path.iterdir()] == ["a.dem"]


def test_site():
    with TestClient(server.create_app(max_bytes=20_000)) as web:
        assert "Choose a demo" in web.get("/").text
        assert web.get("/r/sample/").status_code == 200
        assert json.loads(gzip.decompress(web.get("/r/sample/data").content))["map"] == "de_inferno"
        assert "attachment" in web.get("/r/sample/replay.html").headers["content-disposition"]
        assert web.get("/r/nope/data").status_code == web.get("/api/demos/nope").status_code == 404
        assert web.post("/api/demos", content=b"x" * 30_000).status_code == 413
        assert web.post("/api/demos", content=iter([b"x" * 15_000] * 2)).status_code == 413
        assert web.post("/api/demos", content=b"x", headers={"Sec-Fetch-Site": "cross-site"}).status_code == 403
        r = web.post("/api/demos?name=a.dem", content=b"not a demo")
        assert r.status_code == 202
        for _ in range(200):
            job = web.get("/api/demos/" + r.json()["id"]).json()
            if job["status"] != "waiting":
                break
            time.sleep(0.1)
        assert job["status"] == "failed" and "not a CS2 demo" in job["error"]
        assert web.get(f"/r/{r.json()['id']}/data").status_code == 404
        assert [p.name for p in web.app.state.jobs.folder.iterdir()] == ["sample.replay"]  # nothing is left behind


def test_a_player_who_leaves_does_not_break_the_replay():
    """Whole numbers then arrive as floats, with gaps."""
    import pandas as pd

    from cs2eval.replay import _frames
    from cs2eval.tables import Match

    class Parser:
        def parse_ticks(self, props, ticks):
            rows = [{"tick": t, "steamid": i, "name": "p", "X": 0.0, "Y": 0.0, "Z": 0.0, "yaw": 0.0, "flash_duration": 0.0,
                     "active_weapon_name": "AK-47", "is_alive": not gone, "team_num": None if gone else 2 + i % 2,
                     "health": None if gone else 100, "armor_value": None if gone else 50}
                    for t in ticks for i in range(1, 4) for gone in [i == 3 and t > 100]]
            return pd.DataFrame(rows)

    m = Match.from_rows({}, {"rounds": [{"round_num": 1, "freeze_end_tick": 0, "end_tick": 200}]})
    got = _frames(Parser(), m, {"1": 0, "2": 1, "3": 2}, {1: 200})[1]
    left = next(p for p in got["players"] if p["i"] == 2)
    assert left["n"] < got["frames"] and left["hp"] == [[0, 100]] and len(got["players"]) == 3
    json.dumps(got, allow_nan=False)


def _kill(a, b, weapon="ak47"):
    return dict(zip(["attacker_x", "attacker_y", "attacker_z", "victim_x", "victim_y", "victim_z"], (*a, *b))) | {"weapon": weapon}


def test_bullets_stop_at_walls_and_at_the_ground(tmp_path, monkeypatch):
    from cs2eval import reach
    # Two rooms with a wall between them, and a window that people shoot through.
    spots = [(x, y, 0.0) for y in range(0, 400, 8) for x in [*range(0, 400, 8), *range(500, 900, 8)]] * 3
    players = pl.DataFrame({"alive": True, "x": [float(a[0]) for a in spots], "y": [float(a[1]) for a in spots], "z": [a[2] for a in spots]})
    kills = pl.DataFrame([_kill((40., 200., 0.), (850., 200., 0.))] * 4 + [_kill((40., 50., 0.), (850., 50., 0.), "hegrenade")] * 9)
    assert len(reach.lines(kills)) == 4
    made = reach.Reach.make("de_test", reach.visits(players), reach.lines(kills))
    (tmp_path / "maps").mkdir()
    made.save(tmp_path / "maps" / "de_test.npz")
    monkeypatch.setattr(reach, "ASSETS", tmp_path)
    start = np.array([[40., 50., 60.], [40., 200., 60.], [40., 50., 60.]])
    wall, window, ground = reach.Reach.load("de_test").far(start, np.array([0, 0, 45.]), np.zeros(3))
    assert wall == pytest.approx(360, abs=20) and window > 800 and ground == pytest.approx(60, abs=20)
    assert reach.Reach.load("de_neverseen") is None


@pytest.mark.parametrize("exact", [True, False])
def test_shots_end_at_the_player_they_hit(exact):
    import pandas as pd

    from cs2eval.replay import _shots
    from cs2eval.tables import Match

    fire = pd.DataFrame({"tick": [128, 192], "user_steamid": ["1", "1"], "weapon": ["weapon_ak47"] * 2})
    bullets = pd.DataFrame({"tick": [128, 192], "user_steamid": ["1", "1"], "origin_x": [40.] * 2, "origin_y": [50.] * 2,
                            "origin_z": [60.] * 2, "angles_x": [0.] * 2, "angles_y": [0.] * 2})
    hurt = pd.DataFrame({"tick": [192], "attacker_steamid": ["1"], "user_steamid": ["2"], "weapon": ["ak47"]})

    class Parser:
        def parse_events(self, names):
            return [("weapon_fire", fire), ("player_hurt", hurt)] + ([("fire_bullets", bullets)] if exact else [])

        def parse_ticks(self, props, ticks):
            return pd.DataFrame([{"tick": t, "steamid": p, "X": x, "Y": 50., "Z": 0., "pitch": 0., "yaw": 0.}
                                 for t in ticks for p, x in ((1, 40.), (2, 300.))])

    n = 60 * 50
    walked = pl.DataFrame({"alive": [True] * n, "x": [float(i % 60 * 8) for i in range(n)], "y": [float(i // 60 * 8) for i in range(n)], "z": [0.] * n})
    m = Match({"map_name": "de_neverseen"}, pl.DataFrame({"round_num": [1], "freeze_end_tick": [64], "end_tick": [300]}),
              pl.DataFrame([_kill((0., 0., 0.), (9., 9., 0.))]), None, None, walked)
    miss, hit = _shots(Parser(), m, {"1": 0, "2": 1}, {1: 400})[1]
    assert miss[:2] == [1.0, 0] and miss[2] == pytest.approx(480, abs=40) and miss[3] == 50
    assert hit == [2.0, 0, 300, 50]


def test_loadouts(replay):
    from cs2eval.replay import _gear
    assert _gear(["Karambit", "Flashbang", "Glock-18", "C4 Explosive", "Smoke Grenade", "AK-47", "Flashbang"], True, False) == \
        "AK-47|Glock-18|Smoke|Flashbang|Flashbang|C4|Helmet"
    assert _gear(float("nan"), float("nan"), None) == ""
    for r in replay["rounds"]:
        assert all(len(s) == 4 for s in r["shots"])
        assert all(p["gear"][0][0] == 0 and p["gear"][0][1] for p in r["players"])
        gear = {p["i"]: p["gear"] for p in r["players"]}
        for seconds, state, *who in r["bomb"]:  # whoever carries the bomb has it in their loadout
            if state == "carried":
                assert "C4" in [items for frame, items in gear[who[0]] if frame <= seconds * replay["fps"] + 2][-1]


def test_live_demo_is_one_file():
    import runpy
    from pathlib import Path
    page = runpy.run_path(str(Path(__file__).parents[1] / "scripts" / "make_demo.py"))["demo"]()
    assert "/*REPLAY*/null" not in page and "Try it with your own demos" in page
