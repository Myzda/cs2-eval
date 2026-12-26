"""Download a random sample of ESTA maps one at a time: fetch, parse, save parquet, delete.

Safe to stop and re-run: finished files are listed in data/manifest.csv and skipped.
"""

import argparse
import csv
import random
import shutil
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

from cs2eval.esta import parse_esta

REPO = "https://github.com/pnxenopoulos/esta"
REV = "0e81f74d480689a83f6e1e90835c1eb6f7aa0de2"  # pinned so the sample is reproducible
RAW = f"https://raw.githubusercontent.com/pnxenopoulos/esta/{REV}/"
FIELDS = ["file", "status", "match_id", "map_id", "map_name", "date", "event", "rounds",
          "dropped", "bytes"]


def list_files() -> list[str]:
    """File names only: a blobless clone transfers the tree, not the data."""
    with tempfile.TemporaryDirectory() as tmp:
        subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none",
                        "--no-checkout", REPO, tmp], check=True)
        out = subprocess.run(["git", "-C", tmp, "ls-tree", "-r", "--name-only", REV],
                             check=True, capture_output=True, text=True).stdout
    return sorted(f for f in out.splitlines() if f.endswith(".json.xz"))


def fetch(url: str, dest: Path) -> None:
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=60) as r, open(dest, "wb") as f:
                shutil.copyfileobj(r, f)
            return
        except OSError:
            if attempt == 3:
                raise
            time.sleep(2 ** (attempt + 1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--maps", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data"))
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    manifest = a.out / "manifest.csv"
    rows = list(csv.DictReader(manifest.open())) if manifest.exists() else []
    # A manifest row only counts if its parquet is really here (e.g. not on a fresh clone).
    rows = [r for r in rows if r["status"] != "ok"
            or (a.out / "parsed" / r["map_id"] / "meta.json").exists()]
    done = {r["file"] for r in rows}
    n_ok = sum(r["status"] == "ok" for r in rows)
    files = list_files()
    random.Random(a.seed).shuffle(files)
    for f in files:
        if n_ok >= a.maps:
            break
        if f in done:
            continue
        du = shutil.disk_usage(a.out)
        if du.used / (du.used + du.free) >= 0.8:
            print("Disk is 80% full: stopping.")
            break
        tmp = a.out / "tmp" / Path(f).name
        tmp.parent.mkdir(exist_ok=True)
        row = dict.fromkeys(FIELDS, "") | {"file": f}
        try:
            fetch(RAW + f, tmp)
            row["bytes"] = tmp.stat().st_size
            m = parse_esta(tmp)
            row |= {k: m.meta[k] for k in ("match_id", "map_id", "map_name", "date", "event")}
            row |= {"rounds": m.rounds.height,
                    "dropped": ";".join(f"{k}={v}" for k, v in m.dropped_rounds.items())}
            if m.rounds.height < 10 or not m.meta["date"]:
                row["status"] = "rejected: too few valid rounds or no date"
            else:
                m.save(a.out / "parsed" / m.meta["map_id"])
                row["status"] = "ok"
                n_ok += 1
        except Exception as e:  # one bad file must not stop the run; it is recorded
            row["status"] = f"error: {type(e).__name__}: {e}"[:200]
        finally:
            tmp.unlink(missing_ok=True)
        rows.append(row)
        with manifest.open("w", newline="") as fh:
            w = csv.DictWriter(fh, FIELDS, lineterminator="\n")
            w.writeheader()
            w.writerows(rows)
        print(f"{n_ok}/{a.maps} {row['map_name']} {row['date']} {row['rounds']} {row['status']}",
              flush=True)


if __name__ == "__main__":
    main()
