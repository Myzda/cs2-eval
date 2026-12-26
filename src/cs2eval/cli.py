"""Command line: cs2eval analyze match.dem"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .cs2 import load_match
from .model import WinProbModel
from .report import final_score, to_html, to_markdown
from .wpa import analyze


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cs2eval", description="Rate Counter-Strike play after a match.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="write an HTML report for one match")
    an.add_argument("demo", type=Path, help="CS2 .dem, or ESTA .json / .json.xz, or a parsed folder")
    an.add_argument("-o", "--out", type=Path, help="HTML file (default: reports/html/<name>.html)")
    an.add_argument("--markdown", type=Path, help="also write a Markdown version here")
    a = ap.parse_args(argv)
    if not a.demo.exists():
        print(f"File not found: {a.demo}", file=sys.stderr)
        return 2
    try:
        result = analyze(load_match(a.demo), WinProbModel.load())
    except ValueError as e:
        print(f"Could not analyze {a.demo.name}: {e}", file=sys.stderr)
        return 1
    out = a.out or Path("reports/html") / f"{a.demo.name.split('.')[0]}.html"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(to_html(result), encoding="utf-8")
    if a.markdown:
        a.markdown.write_text(to_markdown(result), encoding="utf-8")
    t0, s0, t1, s1 = final_score(result)
    print(f"{t0} {s0}-{s1} {t1} on {result.match.meta['map_name']}, {result.rounds.height} rounds")
    for p in result.players().head(3).iter_rows(named=True):
        print(f"  {p['name']}: WPA {p['wpa']:+.2f}")
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
