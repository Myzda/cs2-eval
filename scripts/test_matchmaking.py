"""Test the model on public matchmaking demos (Premier and Competitive). It never trains on them.

    python scripts/test_matchmaking.py          downloads, predicts, deletes each demo; safe to re-run

Each match becomes one table of game states and predictions in data/matchmaking. No names or player
ids are kept, only scrambled ids that change with every run, to count different people."""

import argparse
import bz2
import hashlib
import json
import secrets
import shutil
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from concurrent.futures import ProcessPoolExecutor, as_completed
from multiprocessing import get_context
from pathlib import Path

REPO, REV = "dkmgaming/cs2-demos", "ea5dc4d320d83f0033dbac8527590132e7086ae1"
HUB = "https://huggingface.co"
MODES = {7: "Wingman", 11: "Premier", 12: "Competitive"}
PLAYED_OUT = {"t_elimination", "ct_elimination", "exploded", "defused", "time"}  # not a surrender
_model = None


def get(url: str):
    for attempt in range(6):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "cs2-eval"}), timeout=60)
        except urllib.error.HTTPError as e:
            if e.code != 429 and e.code < 500:
                raise
            time.sleep(min(int(e.headers.get("Retry-After") or 30), 300) + 1)
    raise OSError("refused too often")


def one(file: str, name: str, out: Path, salt: str) -> str:
    """Runs in a worker: one demo from download to predictions."""
    global _model
    import polars as pl
    from demoparser2 import DemoParser

    from cs2eval.dataset import match_states
    from cs2eval.demo import parse_dem
    from cs2eval.model import WinProbModel
    dem, info = out / f"{name}.dem", {"match": name}
    try:
        with get(f"{HUB}/datasets/{REPO}/resolve/{REV}/{urllib.parse.quote(file)}") as r, dem.open("wb") as fh:
            shutil.copyfileobj(bz2.BZ2File(r), fh, 1 << 20)
        parser = DemoParser(str(dem))
        head = parser.parse_header()
        info |= {"map": head["map_name"], "patch": head.get("patch_version")}
        ends = parser.parse_event("round_end")
        last = parser.parse_ticks(["rank", "comp_rank_type"], ticks=[int(ends.tick.iloc[-1])])
        kinds = last.comp_rank_type.dropna().astype(int)
        info["mode"] = MODES.get(int(kinds.mode().iloc[0]), str(kinds.mode().iloc[0])) if len(kinds) else "unknown"
        info["ratings"] = sorted(int(r) for r in last["rank"].dropna() if r > 0)
        info["people"] = sorted(hashlib.sha256((salt + str(i)).encode()).hexdigest()[:12] for i in last.steamid)
        if info["mode"] == "Wingman":
            raise ValueError("wingman (2v2)")
        m = parse_dem(dem, fewest=1)  # the report looks at rounds with missing players separately
        info |= {"rounds": m.rounds.height, "dropped": dict(m.dropped_rounds)}
        _model = _model or WinProbModel.load()
        played = m.rounds.filter(pl.col("reason").is_in(list(PLAYED_OUT)))
        info["not_played_out"] = sorted(set(m.rounds["reason"]) - PLAYED_OUT)
        s = match_states(m, _model.geo).filter(pl.col("round_num").is_in(played["round_num"].to_list()))
        first = m.players.filter(pl.col("tick") == pl.col("tick").min().over("round_num"), pl.col("alive"))
        size = first.group_by("round_num").agg(start_t=(pl.col("side") == "T").sum().cast(pl.Int32),
                                               start_ct=(pl.col("side") == "CT").sum().cast(pl.Int32))
        s = s.with_columns(p=pl.Series(_model.predict(s)), match_id=pl.lit(name), map_id=pl.lit(name)).join(
            size, on="round_num", how="left", maintain_order="left")
        s.write_parquet(out / f"{name}.parquet")
        info["status"] = "ok"
    except Exception as e:  # one bad file must not stop the run; it is recorded
        info["status"] = f"{type(e).__name__}: {e}"[:200]
    finally:
        dem.unlink(missing_ok=True)
    (out / f"{name}.json").write_text(json.dumps(info))
    return f"{name} {info.get('mode')} {info.get('map')} rounds={info.get('rounds')} {info['status']}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data/matchmaking"))
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--limit", type=int, default=9999)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    with get(f"{HUB}/api/datasets/{REPO}/revision/{REV}") as r:
        files = [s["rfilename"] for s in json.load(r)["siblings"] if s["rfilename"].endswith(".dem.bz2")]
    todo = [f for f in sorted(files, key=lambda f: hashlib.md5(f.encode()).hexdigest())  # mixed order
            if not (a.out / f"{Path(f).name[:-8]}.json").exists()][:a.limit]
    du = shutil.disk_usage(a.out)
    if du.used / (du.used + du.free) >= 0.8:
        sys.exit("The disk is 80% full.")
    print(len(files), "demos,", len(todo), "to do", flush=True)
    salt = secrets.token_hex(16)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        for i, j in enumerate(as_completed([ex.submit(one, f, Path(f).name[:-8], a.out, salt) for f in todo]), 1):
            print(i, j.result(), flush=True)


if __name__ == "__main__":
    main()
