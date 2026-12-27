"""Turn an Analysis into an HTML report, a Markdown report and plotly figures."""

from __future__ import annotations

import html
import json

import plotly.graph_objects as go
import polars as pl
from plotly.offline import get_plotlyjs

from .plays import LABELS
from .wpa import Analysis, accounting_error

CT, T, INK, MUTED = "#257de0", "#f47230", "#191919", "#666666"
COLORS = {"T": T, "CT": CT}
REASONS = {"t_elimination": "all CTs eliminated", "ct_elimination": "all Ts eliminated",
           "exploded": "bomb exploded", "defused": "bomb defused", "time": "time ran out"}

# Damage events name the base weapon only, so an M4A1-S hit says "m4a1" and a USP-S hit "hkp2000".
WEAPONS = {
    "ak47": "AK-47", "m4a1": "M4", "m4a1_silencer": "M4A1-S", "m4a1_silencer_off": "M4A1-S",
    "m4a4": "M4A4", "awp": "AWP", "galilar": "Galil AR", "famas": "FAMAS", "aug": "AUG",
    "sg556": "SG 553", "ssg08": "SSG 08", "g3sg1": "G3SG1", "scar20": "SCAR-20",
    "glock": "Glock-18", "usp_silencer": "USP-S", "usp_silencer_off": "USP-S",
    "hkp2000": "USP-S or P2000", "p250": "P250", "deagle": "Desert Eagle", "elite": "Dual Berettas",
    "fiveseven": "Five-SeveN", "tec9": "Tec-9", "cz75a": "CZ75-Auto", "revolver": "R8 Revolver",
    "mac10": "MAC-10", "mp9": "MP9", "mp7": "MP7", "mp5sd": "MP5-SD", "ump45": "UMP-45", "p90": "P90",
    "bizon": "PP-Bizon", "nova": "Nova", "xm1014": "XM1014", "mag7": "MAG-7", "sawedoff": "Sawed-Off",
    "m249": "M249", "negev": "Negev", "hegrenade": "HE grenade", "inferno": "fire",
    "molotov": "molotov", "incgrenade": "incendiary grenade", "flashbang": "flashbang",
    "smokegrenade": "smoke grenade", "decoy": "decoy", "taser": "Zeus", "world": "fall damage",
    "worldent": "fall damage",
}


def weapon_name(raw: str) -> str:
    return "knife" if "knife" in raw or raw == "bayonet" else WEAPONS.get(raw, raw)


def clock(seconds: float) -> str:
    return f"{int(seconds) // 60}:{int(seconds) % 60:02d}"


def describe(e: dict) -> str:
    who = e["actor"] or "World"
    if e["kind"] == "plant":
        return f"{who} plants the bomb" + (f" at {e['site']}" if e["site"] else "")
    if e["kind"] in ("defuse_start", "defuse_stop"):
        return f"{who} {'starts' if e['kind'] == 'defuse_start' else 'stops'} defusing"
    if e["kind"] == "defuse":
        return f"{who} defuses the bomb"
    weapon = f" ({weapon_name(e['weapon'])}{', headshot' if e['headshot'] else ''})" if e["weapon"] else ""
    if e["actor_id"] is None or e["actor_id"] == e["victim_id"]:
        return f"{e['victim']} {'dies' if e['kind'] == 'kill' else 'takes damage'} without an attacker{weapon}"
    mate = "teammate " if e["actor_side"] == e["victim_side"] else ""
    if e["kind"] == "kill":
        return f"{who} kills {mate}{e['victim']}{weapon}"
    return f"{who} hits {mate}{e['victim']} for {e['hp']}{weapon}"


def points(x: float) -> str:
    """A change in win chance, in percentage points, without a negative zero."""
    return f"{round(x * 100) + 0:+d}"


def play_counts(a: Analysis) -> tuple[list[str], dict[str, dict[str, int]]]:
    """Column names, and how often each player earned each label: {player_id: {label: n}}"""
    counts: dict[str, dict[str, int]] = {}
    for pid, label, n in a.plays().group_by("player_id", "label").len().iter_rows():
        counts.setdefault(pid, dict.fromkeys(LABELS, 0))[label] = n
    return [name for _, name, _ in LABELS.values()], counts


def swing_size(e: dict) -> str:
    return f"{round(e['size'] * 100)} points to {'T' if e['delta_t'] > 0 else 'CT'}"


LEFT_OUT = {"not_5v5": "a team had fewer than four players", "no_winner": "no winner was recorded",
            "bad_ticks": "the demo has no complete record", "missing_defuse": "the demo has no complete record",
            "missing_plant": "the demo has no complete record", "knife": "only knives were used"}


def round_title(r: dict) -> str:
    side = f"{r['t_team'] or 'T'} (T) {r['t_score']}\u2013{r['ct_score']} {r['ct_team'] or 'CT'} (CT)"
    return f"Round {r['round_num']}: {side}. {r['winner']} wins, {REASONS.get(r['reason'], r['reason'])}"


def round_figure(a: Analysis, rn: int) -> go.Figure:
    """WP over time for one round. Up is good for T, down is good for CT."""
    c = a.curve.filter(pl.col("round_num") == rn)
    ev = a.events.filter(pl.col("round_num") == rn)
    end = c["seconds"].max()
    fig = go.Figure()
    fig.add_hrect(y0=0.5, y1=1, fillcolor=T, opacity=0.06, line_width=0)
    fig.add_hrect(y0=0, y1=0.5, fillcolor=CT, opacity=0.06, line_width=0)
    fig.add_hline(y=0.5, line=dict(color="#b5b5b5", width=1))
    fig.add_scatter(x=c["seconds"], y=c["wp"], mode="lines", name="T win chance",
                    line=dict(color=INK, width=2), showlegend=False,
                    hovertemplate="%{x:.0f} s: T %{y:.0%}<extra></extra>")
    for kind, symbol, size, label in (("kill", "circle", 11, "kill"), ("damage", "circle-open", 6, "damage"),
                                      ("plant", "diamond", 13, "plant"),
                                      ("defuse_start", "square-open", 10, "starts defuse"), ("defuse", "square", 12, "defuse")):
        for side in ("T", "CT"):
            s = [e for e in ev.iter_rows(named=True) if e["kind"] == kind
                 and (e["actor_side"] or e["victim_side"]) == side]
            if s:
                fig.add_scatter(
                    x=[e["seconds"] for e in s], y=[e["wp_after"] for e in s], mode="markers",
                    name=f"{side} {label}",
                    marker=dict(symbol=symbol, size=size, color=COLORS[side],
                                line=dict(width=1.5, color=COLORS[side] if "open" in symbol else "white")),
                    text=[f"<b>{html.escape(describe(e))}</b><br>T win chance {e['wp_before']:.0%} \u2192 "
                          f"{e['wp_after']:.0%}<br>alive: T {e['t_alive']}, CT {e['ct_alive']}" for e in s],
                    hovertemplate="%{text}<extra></extra>")
    fig.update_layout(template="simple_white", height=430, margin=dict(l=60, r=20, t=20, b=50),
                      font=dict(family="system-ui, sans-serif", color=INK, size=13),
                      legend=dict(orientation="h", y=1.02, yanchor="bottom", x=0), hovermode="closest")
    fig.update_yaxes(range=[-0.03, 1.03], tickformat=".0%", title="chance T wins the round",
                     tickvals=[0, 0.25, 0.5, 0.75, 1])
    fig.update_xaxes(range=[-1, end + 1], title="seconds since freeze time ended")
    return fig


def _wide(a: Analysis) -> tuple[list[dict], dict]:
    """Players in table order, and WPA by (player, round)."""
    grid = {(r["player_id"], r["round_num"]): r["wpa"] for r in a.player_rounds().iter_rows(named=True)}
    return a.players().to_dicts(), grid


def final_score(a: Analysis) -> tuple[str, int, str, int]:
    t0, ct0 = a.team_names()
    rounds, people = a.match.rounds.sort("round_num"), a.match.players
    last = rounds.row(-1, named=True)
    t = (last["t_score"] or 0) + (last["winner"] == "T")
    ct = (last["ct_score"] or 0) + (last["winner"] == "CT")
    now_t = set(people.filter((pl.col("round_num") == last["round_num"]) & (pl.col("side") == "T"))["player_id"])
    if "eco" in a.match.extras and a.match.extras["ends"].height:  # the scoreboard, which also has rounds left out here
        board = a.match.extras["eco"].filter(pl.col("tick") == a.match.extras["ends"]["tick"].max())
        score = dict(board.group_by("team_num").agg(pl.col("team_rounds_total").max()).iter_rows())
        if None not in (score.get(2), score.get(3)) and score[2] + score[3] >= t + ct:
            t, ct = int(score[2]), int(score[3])
            now_t = set(board.filter(pl.col("team_num") == 2)["steamid"])
    # At the end the team that started T may be playing CT.
    began = set(people.filter((pl.col("round_num") == rounds["round_num"][0]) & (pl.col("side") == "T"))["player_id"])
    swapped = len(began & now_t) * 2 < len(began)
    return (t0, ct, ct0, t) if swapped else (t0, t, ct0, ct)


def left_out(a: Analysis) -> str:
    """A sentence about the rounds that count for the score but are not rated, or nothing."""
    _, s0, _, s1 = final_score(a)
    gone = sorted(set(range(1, s0 + s1 + 1)) - set(a.match.rounds["round_num"]))
    if not gone:
        return ""
    spans = []
    for n in gone:
        if spans and spans[-1][1] == n - 1:
            spans[-1][1] = n
        else:
            spans.append([n, n])
    which = ", ".join(str(x) if x == y else f"{x}\u2013{y}" for x, y in spans)
    why = [t for k, t in LEFT_OUT.items() if a.match.dropped_rounds.get(k)] or ["the demo has no complete record of them"]
    return (f"{len(gone)} of {s0 + s1} rounds {'is' if len(gone) == 1 else 'are'} not rated (round{'s' * (len(gone) > 1)} {which}): "
            + "; ".join(dict.fromkeys(why)) + ".")


def to_markdown(a: Analysis) -> str:
    m = a.match.meta
    t0, s0, t1, s1 = final_score(a)
    players, grid = _wide(a)
    out = [f"# Example match: {t0} {s0}\u2013{s1} {t1} on {m['map_name']}", "",
           f"Map id `{m['map_id']}`", "",
           "WPA is in rounds: +1.00 means the player's actions added one full round win. "
           "Each kill is worth the same to the attacker as it costs the victim.", "",
           "## Players", "",
           "| Player | Team | K | D | WPA | Per round | Kills | Damage and assists | Bomb | Dying | Own goals |",
           "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    md = lambda s: str(s).replace("|", "\\|")
    out += [f"| {md(p['name'])} | {md(p['team'])} | {p['kills']} | {p['deaths']} | {p['wpa']:+.2f} | "
            f"{p['wpa_per_round']:+.3f} | {p['from_kills']:+.2f} | {p['from_damage_assists']:+.2f} | "
            f"{p['from_bomb']:+.2f} | {p['from_dying']:+.2f} | {p['from_own_goals']:+.2f} |" for p in players]
    names, counts = play_counts(a)
    out += ["", "## Plays", "", "| Player | " + " | ".join(names) + " |", "|---|" + "---:|" * len(names)]
    out += [f"| {md(p['name'])} | " + " | ".join(str(counts.get(p["player_id"], {}).get(k, 0)) for k in LABELS) + " |"
            for p in players]
    out += ["", *(f"- **{n}** ({sign}): {how}" for sign, n, how in LABELS.values())]
    out += ["", "## The 10 biggest swings", "", "| # | Round | Time | What happened | T win chance | Swing | Type |",
            "|---:|---:|---:|---|---|---|---|"]
    out += [f"| {i} | {e['round_num']} | {clock(e['seconds'])} | {md(describe(e))} | "
            f"{e['wp_before']:.0%} \u2192 {e['wp_after']:.0%} | {swing_size(e)} | "
            f"{md(e['type'])} |" for i, e in enumerate(a.swings().iter_rows(named=True), 1)]
    rns = a.rounds["round_num"].to_list()
    out += ["", "## WPA per player per round", "",
            "| Round | " + " | ".join(md(p["name"]) for p in players) + " |",
            "|---:|" + "---:|" * len(players)]
    out += [f"| {rn} | " + " | ".join(f"{grid.get((p['player_id'], rn), 0):+.2f}" for p in players) + " |"
            for rn in rns]
    out += ["", "## Accounting check", "",
            "From the T side's view, attributed WPA plus the unattributed bucket must equal the outcome "
            "minus the starting win probability. The unattributed bucket is added up from the gaps "
            "between events, so this is a real check.", "",
            "| Round | Winner | Start | Outcome | Attributed | Unattributed | Sum | Outcome \u2212 start |",
            "|---:|---|---:|---:|---:|---:|---:|---:|"]
    out += [f"| {r['round_num']} | {r['winner']} | {r['start_wp']:.3f} | {r['outcome']:.0f} | {r['attributed']:+.3f} | "
            f"{r['unattributed']:+.3f} | {r['attributed'] + r['unattributed']:+.3f} | "
            f"{r['outcome'] - r['start_wp']:+.3f} |" for r in a.rounds.iter_rows(named=True)]
    err = accounting_error(a)
    out += ["", f"Largest difference in any round: {err:.1e} ({'pass' if err < 1e-6 else 'FAIL'})."]
    return "\n".join(out) + "\n"


CSS = """
:root{color-scheme:light}*{box-sizing:border-box}
body{margin:0;background:#f7f7f7;color:#191919;font:15px/1.5 system-ui,sans-serif}
main{max-width:1120px;margin:0 auto;padding:28px 20px 60px}
h1{font-size:28px;line-height:1.2;margin:0 0 4px}h2{font-size:19px;margin:36px 0 6px}
p{margin:4px 0 12px;max-width:75ch}.muted{color:#666}
.card{background:#fff;border:1px solid #e3e3e3;border-radius:8px;padding:14px;overflow-x:auto}
table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{padding:6px 9px;text-align:right;border-bottom:1px solid #eee;white-space:nowrap}
th{color:#666;font-weight:500;font-size:13px}.l{text-align:left}tr:last-child td{border-bottom:0}
.rounds{display:flex;flex-wrap:wrap;gap:4px;margin:10px 0}
.rounds button{font:inherit;min-width:36px;height:34px;border:1px solid #d5d5d5;border-bottom:4px solid var(--c);
background:#fff;border-radius:5px;cursor:pointer}.rounds button[aria-pressed=true]{background:#191919;color:#fff}
.rounds button:focus-visible,.link:focus-visible{outline:2px solid #257de0;outline-offset:2px}
.link{font:inherit;color:#1c5fae;background:none;border:0;padding:0;cursor:pointer;text-decoration:underline}
.key{display:inline-block;width:10px;height:10px;border-radius:2px;margin:0 4px 0 10px}
.heat td{padding:4px 6px;font-size:12.5px;text-align:center}.heat .l{text-align:left}
"""

JS = """
const DATA=JSON.parse(document.getElementById('data').textContent);
function show(rn,scroll){const r=DATA[rn];
document.querySelectorAll('.rounds button').forEach(b=>b.setAttribute('aria-pressed',b.dataset.r==rn));
document.getElementById('round-title').textContent=r.title;
Plotly.react('chart',r.fig.data,r.fig.layout,{responsive:true,displayModeBar:false});
document.getElementById('events').innerHTML=r.events;
if(scroll)document.getElementById('graphs').scrollIntoView({behavior:'smooth'});}
document.addEventListener('click',e=>{const b=e.target.closest('[data-r]');if(b)show(b.dataset.r,b.classList.contains('link'));});
show(Object.keys(DATA)[0],false);
"""


def _tint(v: float) -> str:
    """Diverging tint: blue for gain, red for loss, neutral at zero."""
    rgb = "37,125,224" if v > 0 else "236,70,71"
    return f"background:rgba({rgb},{min(abs(v), 0.8) * 0.75:.2f})"


def to_html(a: Analysis) -> str:
    esc = lambda s: html.escape(str(s))
    m = a.match.meta
    t0, s0, t1, s1 = final_score(a)
    players, grid = _wide(a)
    rounds = a.rounds.to_dicts()
    data = {}
    for r in rounds:
        rn = r["round_num"]
        ev = a.events.filter((pl.col("round_num") == rn) & (pl.col("delta_t").abs() >= 0.01))
        rows = "".join(
            f"<tr><td>{clock(e['seconds'])}</td><td class=l>{esc(describe(e))}</td>"
            f"<td>{e['wp_before']:.0%} \u2192 {e['wp_after']:.0%}</td><td>{points(e['delta_t'])}</td></tr>"
            for e in ev.iter_rows(named=True))
        data[rn] = {"title": round_title(r), "fig": json.loads(round_figure(a, rn).to_json()),
                    "events": "<table><tr><th>Time</th><th class=l>Event (changes of 1 point or more)</th>"
                              f"<th>T win chance</th><th>Change</th></tr>{rows}</table>"
                              f"<p class=muted>Not credited to anyone (time passing, movement, bomb timer): "
                              f"{points(r['unattributed'])} points for T.</p>"}
    ptable = "".join(
        f"<tr><td class=l>{esc(p['name'])}</td><td class=l>{esc(p['team'])}</td><td>{p['kills']}</td>"
        f"<td>{p['deaths']}</td><td><b>{p['wpa']:+.2f}</b></td><td>{p['wpa_per_round']:+.3f}</td>"
        f"<td>{p['from_kills']:+.2f}</td><td>{p['from_damage_assists']:+.2f}</td><td>{p['from_bomb']:+.2f}</td>"
        f"<td>{p['from_dying']:+.2f}</td><td>{p['from_own_goals']:+.2f}</td></tr>" for p in players)
    swings = "".join(
        f"<tr><td class=l>{esc(e['type'])}</td>"
        f"<td><button class=link data-r={e['round_num']}>Round {e['round_num']}</button></td>"
        f"<td>{clock(e['seconds'])}</td><td class=l>{esc(describe(e))}</td>"
        f"<td>{e['wp_before']:.0%} \u2192 {e['wp_after']:.0%}</td>"
        f"<td class=l>{swing_size(e)}</td></tr>"
        for e in a.swings().iter_rows(named=True))
    names, counts = play_counts(a)
    play_head = "".join(f"<th>{n}</th>" for n in names)
    play_rows = "".join(f"<tr><td class=l>{esc(p['name'])}</td>" + "".join(
        f"<td>{counts.get(p['player_id'], {}).get(k, 0) or '&middot;'}</td>" for k in LABELS) + "</tr>" for p in players)
    legend = "<br>".join(f"<b>{n}</b>: {how}." for _, n, how in LABELS.values())
    buttons = "".join(
        f"<button data-r={r['round_num']} aria-pressed=false style='--c:{COLORS[r['winner']]}' "
        f"title='{r['winner']} won'>{r['round_num']}</button>" for r in rounds)
    heat = "<tr><th class=l>Player</th>" + "".join(f"<th>{r['round_num']}</th>" for r in rounds) + "</tr>"
    for p in players:
        vals = [grid.get((p["player_id"], r["round_num"]), 0.0) for r in rounds]
        heat += f"<tr><td class=l>{esc(p['name'])}</td>" + "".join(
            f"<td style='{_tint(v)}'>{points(v)}</td>" for v in vals) + "</tr>"
    sub = " \u00b7 ".join(esc(x) for x in (m["map_name"], m.get("mode") and f"{m['mode']}, win chances adjusted for matchmaking", m.get("event"), m.get("date")) if x)
    note = f"<p>{esc(left_out(a))}</p>" if left_out(a) else ""
    blob = json.dumps(data).replace("<", "\\u003c")
    title = f"{esc(t0)} {s0}\u2013{s1} {esc(t1)}"
    return f"""<!DOCTYPE html><html lang=en><head><meta charset=utf-8>
<meta name=viewport content="width=device-width,initial-scale=1"><title>{title} · cs2-eval</title>
<style>{CSS}</style><script>{get_plotlyjs()}</script></head><body><main>
<h1>{title}</h1><p class=muted>{sub}</p>{note}
<h2>Players</h2><p>WPA is in rounds: +1.00 means a player's actions added one full round win.
A kill gives the attacker what it costs the victim.</p>
<div class=card><table><tr><th class=l>Player</th><th class=l>Team</th><th>K</th><th>D</th><th>WPA</th>
<th>Per round</th><th>Kills</th><th>Damage, assists</th><th>Bomb</th><th>Dying</th><th>Own goals</th></tr>{ptable}</table></div>
<h2>Plays</h2><p>Labels like those of a chess engine, from the change in win chance and the situation.</p>
<div class=card><table><tr><th class=l>Player</th>{play_head}</tr>{play_rows}</table>
<p class=muted>{legend}</p></div>
<h2>Biggest swings</h2><p>The 10 biggest single changes in win chance.</p>
<div class=card><table><tr><th class=l>Type</th><th>Round</th><th>Time</th><th class=l>What happened</th>
<th>T win chance</th><th class=l>Swing</th></tr>{swings}</table></div>
<h2 id=graphs>Eval graph</h2><p>Pick a round. The bar under each number shows who won it:
<span class=key style="background:{T}"></span>T <span class=key style="background:{CT}"></span>CT</p>
<div class=rounds>{buttons}</div>
<div class=card><b id=round-title></b><div id=chart style="min-width:560px"></div><div id=events></div></div>
<h2>WPA per round</h2><p>In percentage points of round win chance.</p>
<div class=card><table class=heat>{heat}</table></div>
</main><script type="application/json" id=data>{blob}</script><script>{JS}</script></body></html>"""
