"""Write the live demo: the replay page with the sample match, as one file that needs no server.

python scripts/make_demo.py site/index.html"""

import base64
import json
import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
CODE = "https://github.com/Myzda/cs2-eval"
ABOUT = "Watch a Counter-Strike 2 match with a live win chance, and every big play rated like a chess move."
LINK = f"""<nav class="acts"><a class="btn" href="{CODE}" title="Get cs2-eval" aria-label="Get cs2-eval"><svg viewBox="0 0 20 20" aria-hidden="true"><path d="M7 6 3 10l4 4M13 6l4 4-4 4"/></svg><span>Try it with your own demos</span></a>"""


def swap(page: str, old: str, new: str) -> str:
    if page.count(old) != 1:
        raise SystemExit(f"viewer.html should contain {old!r} once")
    return page.replace(old, new)


def demo() -> str:
    page = (ROOT / "src/cs2eval/web/viewer.html").read_text(encoding="utf-8")
    sample = (ROOT / "src/cs2eval/assets/sample_replay.json.gz").read_bytes()
    page = swap(page, "/*REPLAY*/null", json.dumps(base64.b64encode(sample).decode()))
    page = swap(page, '<nav class="acts">', LINK)
    return swap(page, "</title>", f'</title>\n<meta name="description" content="{ABOUT}">\n<meta property="og:title" content="cs2-eval live demo">\n'
                                  f'<meta property="og:description" content="{ABOUT}">')


if __name__ == "__main__":
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(demo(), encoding="utf-8")
    print(out, out.stat().st_size // 1024, "KB")
