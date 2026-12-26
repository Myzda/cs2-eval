"""Download professional CS2 demos from Hugging Face: fetch, parse, save parquet, delete.

One download at a time, waiting whenever the server says so. Safe to stop and re-run:
finished files are listed in data/manifest.csv and skipped. Set HF_TOKEN for a higher limit.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

HUB = "https://huggingface.co"
# Pinned so the sample is reproducible. HLTV match ids grow over time, which gives the order
# of matches. The test set is every match from TEST_FROM on (CAC 2026 and the Cologne Major).
SOURCES = {
    "blanchon/cs2_dataset_demo": "912a363098feec3f220e41d68634d2f71676c28b",   # CC BY 4.0
    "skkwowee/chimera-cs2": "94405b3cb7107293555141bce9b02a3f7b988809",        # MIT
    "cs2povarchive/cs2-demos": "fe6882d760d3946fd6a6734c29f9b7e0566b5cc8",     # Apache-2.0
}
TEST_FROM = 2394000
FIELDS = ["repo", "file", "split", "status", "match_id", "map_id", "map_name", "rounds",
          "dropped", "patch", "bytes"]


class QuotaReached(Exception):
    pass


def open_url(url: str, max_wait: int = 330):
    """Open a URL, honouring Retry-After. Gives up if the server asks for a long wait."""
    req = urllib.request.Request(url, headers={"User-Agent": "cs2-eval"})
    if os.environ.get("HF_TOKEN"):
        # Not forwarded when the hub redirects to its storage host.
        req.add_unredirected_header("Authorization", f"Bearer {os.environ['HF_TOKEN']}")
    for attempt in range(8):
        try:
            return urllib.request.urlopen(req, timeout=60)
        except urllib.error.HTTPError as e:
            if e.code in (401, 403):
                raise QuotaReached(f"{e.code} {e.reason}") from e
            if e.code != 429 and e.code < 500:
                raise
            m = re.search(r"t=(\d+)", e.headers.get("RateLimit", ""))
            wait = int(e.headers.get("Retry-After") or (m and m[1]) or 30) + 1
            if wait > max_wait:
                raise QuotaReached(f"asked to wait {wait} s") from e
            print(f"rate limited, waiting {wait} s", flush=True)
            time.sleep(wait)
        except OSError:
            time.sleep(2 ** attempt)
    raise QuotaReached("still refused after 8 tries")


def list_demos(repo: str, rev: str) -> list[dict]:
    """Whole-map demos with an HLTV match id in their path."""
    with open_url(f"{HUB}/api/datasets/{repo}/revision/{rev}") as r:
        names = [s["rfilename"] for s in json.load(r)["siblings"]]
    out = []
    for f in names:
        m = re.search(r"/(\d{7})(?:-[^/]*)?/([^/]+)\.dem$", f)
        if m and not re.search(r"-p\d$", m[2]):  # -p1, -p2: a map split by a server restart
            out.append({"repo": repo, "file": f, "match_id": m[1], "map_id": f"{m[1]}-{m[2]}"})
    return out


def choose(n_train: int, n_test: int, seed: int) -> list[dict]:
    """Seeded sample. Train and test are interleaved, so stopping early keeps both."""
    demos = {}
    for repo, rev in SOURCES.items():
        for d in list_demos(repo, rev):
            demos.setdefault(d["map_id"], d)  # the same map can be in two sources
    rng, picked = random.Random(seed), {}
    for split, n in (("train", n_train), ("test", n_test)):
        pool = [d | {"split": split} for d in demos.values()
                if (int(d["match_id"]) >= TEST_FROM) == (split == "test")]
        pool.sort(key=lambda d: d["map_id"])
        rng.shuffle(pool)
        # Later parts of a map split by a server restart, under a second naming style.
        picked[split] = [d for d in pool[:n] if not re.search(r"-part\d$", d["map_id"])]
    ranked = [((i + 1) / len(p), d) for p in picked.values() for i, d in enumerate(p)]
    return [d for _, d in sorted(ranked, key=lambda x: (x[0], x[1]["map_id"]))]


def save_extras(dem: Path, folder: Path) -> None:
    """What the tables leave out, for later features: view angles, blindness, ammo and
    the weapon in hand twice a second, and every smoke, fire, flash and HE."""
    import polars as pl
    from demoparser2 import DemoParser
    parser = DemoParser(str(dem))
    ticks = pl.read_parquet(folder / "players.parquet", columns=["tick"])["tick"].unique().sort().to_list()
    looks = pl.from_pandas(parser.parse_ticks(
        ["yaw", "pitch", "flash_duration", "active_weapon_name",
         "active_weapon_ammo", "is_scoped", "is_alive"], ticks=ticks))
    (looks.filter("is_alive").drop("is_alive", "name").with_columns(pl.col("steamid").cast(pl.String))
     .with_columns(pl.col(pl.Float64).cast(pl.Float32)).write_parquet(folder / "looks.parquet", compression="zstd"))
    names = ["smokegrenade_detonate", "smokegrenade_expired", "inferno_startburn", "inferno_expire",
             "flashbang_detonate", "hegrenade_detonate"]
    rows = [{"event": n, "tick": e["tick"], "entity": e["entityid"], "player_id": str(e.get("user_steamid")),
             "x": e["x"], "y": e["y"], "z": e["z"]}
            for n, df in parser.parse_events(names) for e in df.to_dict("records")]
    pl.DataFrame(rows, schema={"event": pl.String, "tick": pl.Int64, "entity": pl.Int64, "player_id": pl.String,
                               "x": pl.Float64, "y": pl.Float64, "z": pl.Float64}).sort("tick").write_parquet(
        folder / "utility.parquet", compression="zstd")


def parse_and_save(dem: Path, row: dict, out: Path) -> dict:
    from cs2eval.demo import parse_dem
    try:
        m = parse_dem(dem)
        m.meta |= {"match_id": row["match_id"], "map_id": row["map_id"], "match_name": row["map_id"][8:]}
        row |= {"map_name": m.meta["map_name"], "rounds": m.rounds.height, "patch": m.meta["patch"],
                "dropped": ";".join(f"{k}={v}" for k, v in m.dropped_rounds.items())}
        if m.rounds.height < 10:
            row["status"] = "rejected: fewer than 10 valid rounds"
        else:
            m.save(out / "parsed" / row["map_id"])
            save_extras(dem, out / "parsed" / row["map_id"])
            row["status"] = "ok"
    except Exception as e:  # one bad file must not stop the run; it is recorded
        row["status"] = f"error: {type(e).__name__}: {e}"[:200]
    finally:
        dem.unlink(missing_ok=True)
    return row


def mark_duplicates(rows: list[dict], out: Path) -> None:
    """Some demos were uploaded twice under different names. Keep the first."""
    import polars as pl
    seen = {}
    for r in sorted(rows, key=lambda r: r["map_id"]):
        if r["status"] == "ok":
            kills = pl.read_parquet(out / "parsed" / r["map_id"] / "kills.parquet", columns=["tick", "victim_id"])
            first = seen.setdefault(hashlib.md5(str(kills.rows()).encode()).hexdigest(), r["map_id"])
            if first != r["map_id"]:
                r["status"] = f"rejected: same demo as {first}"


def write_manifest(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
        w.writeheader()
        w.writerows(sorted(rows, key=lambda r: (r["split"], r["map_id"])))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=int, default=900)
    ap.add_argument("--test", type=int, default=220)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--workers", type=int, default=2, help="parsing processes")
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    tmp, manifest = a.out / "tmp", a.out / "manifest.csv"
    tmp.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader(manifest.open())) if manifest.exists() else []
    rows = [r for r in rows if r["status"] != "ok"
            or (a.out / "parsed" / r["map_id"] / "utility.parquet").exists()]
    done = {r["map_id"] for r in rows}
    todo = [d for d in choose(a.train, a.test, a.seed) if d["map_id"] not in done]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)

    def finish(job) -> None:
        rows.append(job.result())
        write_manifest(rows, manifest)
        r = rows[-1]
        print(f"{len(rows)} {r['split']} {r['map_id']} rounds={r['rounds']} {r['status']}", flush=True)

    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        jobs = []
        for d in todo:
            du = shutil.disk_usage(a.out)
            if du.used / (du.used + du.free) >= 0.8:
                print("Disk is 80% full: stopping.")
                break
            dem = tmp / f"{d['map_id']}.dem"
            row = dict.fromkeys(FIELDS, "") | d
            try:
                with open_url(f"{HUB}/datasets/{d['repo']}/resolve/{SOURCES[d['repo']]}/{d['file']}") as r, \
                        open(dem, "wb") as fh:
                    shutil.copyfileobj(r, fh, 1 << 20)
            except QuotaReached as e:
                print(f"STOPPED by Hugging Face: {e}. Set HF_TOKEN or run again later.", flush=True)
                break
            except OSError as e:
                print(f"skipped {d['map_id']}: {e}", flush=True)
                dem.unlink(missing_ok=True)
                continue
            row["bytes"] = dem.stat().st_size
            jobs.append(ex.submit(parse_and_save, dem, row, a.out))
            # Keep at most a few demos on disk.
            while len(jobs) > a.workers + 1 or (jobs and jobs[0].done()):
                finish(jobs.pop(0))
        for j in jobs:
            finish(j)
    if not rows:
        sys.exit("Nothing was downloaded.")
    mark_duplicates(rows, a.out)
    write_manifest(rows, manifest)


if __name__ == "__main__":
    main()
