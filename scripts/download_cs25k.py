"""Add the matches of the CounterStrike-25K dataset: fetch the player states, events and keys of
each map (no video), convert them with cs2eval.cs25k, save parquet, delete the originals.

Maps already listed in manifest.csv are left out. The result goes to manifest_cs25k.csv, so this can
run next to download_data.py. Safe to stop and re-run. The dataset is CC BY-NC 4.0: no commercial use."""

import argparse
import csv
import os
import re
import shutil
import sys
import urllib.error
from concurrent.futures import ProcessPoolExecutor, as_completed
from io import BytesIO
from multiprocessing import get_context
from pathlib import Path

os.environ.setdefault("POLARS_MAX_THREADS", "1")  # the workers share the processors
import polars as pl

sys.path.insert(0, str(Path(__file__).parent))
from download_data import FIELDS, HUB, QuotaReached, list_demos, open_url, write_manifest

REPO, REV = "ArnieRamesh/CounterStrike-Dataset", "f0f49e53a7abd9e9c9c40482d12a8372c379de6d"
NEWEST_FROM = 2398500  # later than every other match in the project: kept aside as the main test
BASE = f"{HUB}/datasets/{REPO}/resolve/{REV}"


def map_key(map_id: str) -> tuple[str, str]:
    """Match number and map, however the file was named."""
    name = re.sub(r"[-_]", "", map_id[8:].lower())
    known = ("ancient", "anubis", "cache", "dust2", "inferno", "mirage", "nuke", "overpass", "train", "vertigo")
    return map_id[:7], next((k for k in known if name.endswith(k)), name)


def fetch(path: str) -> bytes:
    for attempt in range(3):
        try:
            with open_url(f"{BASE}/{path}") as r:
                return r.read()
        except urllib.error.HTTPError:
            raise
        except OSError:
            if attempt == 2:
                raise


def one_map(row: dict, out: Path) -> dict:
    from cs2eval.cs25k import convert
    try:
        raw = [fetch(f"{row['file']}/{n}.parquet") for n in ("states", "events", "actions")]
        row["bytes"] = sum(map(len, raw))
        m = convert(*(pl.read_parquet(BytesIO(b)) for b in raw), {
            "match_id": row["match_id"], "map_id": row["map_id"], "map_name": row["map_name"],
            "match_name": row["map_id"][8:]})
        row |= {"rounds": m.rounds.height, "dropped": ";".join(f"{k}={v}" for k, v in m.dropped_rounds.items())}
        if m.rounds.height < 10:
            row["status"] = "rejected: fewer than 10 valid rounds"
        else:
            m.save(out / "parsed" / row["map_id"])  # "eco" is written last
            row["status"] = "ok"
    except QuotaReached:
        row["status"] = "stopped"
    except Exception as e:  # one bad file must not stop the run; it is recorded
        row["status"] = f"error: {type(e).__name__}: {e}"[:200]
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, default=Path("data"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=99999)
    a = ap.parse_args()
    manifest = a.out / "manifest_cs25k.csv"
    rows = list(csv.DictReader(manifest.open())) if manifest.exists() else []
    rows = [r for r in rows if r["status"].startswith("rejected")
            or (r["status"] == "ok" and (a.out / "parsed" / r["map_id"] / "eco.parquet").exists())]
    # Also leave out what download_data.py may still add.
    from download_data import SOURCES
    have = {map_key(d["map_id"]) for repo, rev in SOURCES.items() for d in list_demos(repo, rev)}
    have |= {map_key(r["map_id"]) for r in rows}
    todo = []
    for mid, name, url in pl.read_parquet(BytesIO(fetch("metadata/matches.parquet"))).select(
            "match_id", "map", "hltv_url").sort("match_id").iter_rows():
        m = re.search(r"/matches/(\d{7})/([^/?]+)", url)
        d = dict.fromkeys(FIELDS, "") | {
            "repo": REPO, "file": f"labels/map={name}/match={mid}", "split": "newest" if int(m[1]) >= NEWEST_FROM else "train", "match_id": m[1],
            "map_id": f"{m[1]}-{m[2]}-{name[3:]}", "map_name": name}
        if map_key(d["map_id"]) not in have:
            have.add(map_key(d["map_id"]))
            todo.append(d)
    print(f"{len(rows)} done, {len(todo)} to do", flush=True)
    todo = todo[:a.limit]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        for start in range(0, len(todo), 40):
            du = shutil.disk_usage(a.out)
            if du.used / (du.used + du.free) >= 0.8:
                print("Disk is 80% full: stopping.")
                break
            new = [j.result() for j in as_completed([ex.submit(one_map, d, a.out) for d in todo[start:start + 40]])]
            rows += [r for r in new if r["status"] != "stopped"]
            write_manifest(rows, manifest)
            print(f"{len(rows)} maps, {sum(r['status'] == 'ok' for r in rows)} ok", flush=True)
            if any(r["status"] == "stopped" for r in new):
                print("STOPPED by Hugging Face. Run again later.")
                break


if __name__ == "__main__":
    main()
