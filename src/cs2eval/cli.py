"""Command line: cs2eval serve | replay match.dem | analyze match.dem"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .demo import load_match
from .model import WinProbModel
from .report import final_score, left_out, to_html, to_markdown
from .wpa import analyze


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cs2eval", description="Rate Counter-Strike play after a match.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    an = sub.add_parser("analyze", help="write an HTML report for one match")
    an.add_argument("demo", type=Path, help="CS2 .dem file, or a folder of parsed tables")
    an.add_argument("-o", "--out", type=Path, help="HTML file (default: reports/html/<name>.html)")
    an.add_argument("--markdown", type=Path, help="also write a Markdown version here")
    rp = sub.add_parser("replay", help="write a 2D replay with an eval bar as one HTML file")
    rp.add_argument("demo", type=Path, help="CS2 .dem file")
    rp.add_argument("-o", "--out", type=Path, help="HTML file (default: reports/html/<name>-replay.html)")
    sv = sub.add_parser("serve", help="open the website where you can upload demos")
    sv.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 to let other computers connect")
    sv.add_argument("--port", type=int, default=8000)
    sv.add_argument("--keep-hours", type=float, default=24, help="delete uploaded matches after this long")
    sv.add_argument("--no-browser", action="store_true")
    a = ap.parse_args(argv)
    if a.cmd == "serve":
        from .server import run
        run(a.host, a.port, a.keep_hours, not a.no_browser)
        return 0
    if not a.demo.exists():
        print(f"File not found: {a.demo}", file=sys.stderr)
        return 2
    if a.cmd == "replay":
        from .replay import from_demo, pack, standalone
        from .valvemaps import fetch
        try:
            if a.demo.suffix != ".dem":
                raise ValueError("a replay needs the original .dem file")
            fetch()
            page = standalone(pack(from_demo(a.demo)))
        except ValueError as e:
            print(f"Could not read {a.demo.name}: {e}", file=sys.stderr)
            return 1
        out = a.out or Path("reports/html") / f"{a.demo.stem}-replay.html"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(page, encoding="utf-8")
        print(f"Replay: {out}")
        return 0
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
    print(f"{t0} {s0}-{s1} {t1} on {result.match.meta['map_name']}, {result.rounds.height} rounds rated")
    if left_out(result):
        print(left_out(result))
    for p in result.players().head(3).iter_rows(named=True):
        print(f"  {p['name']}: WPA {p['wpa']:+.2f}")
    print(f"Report: {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
