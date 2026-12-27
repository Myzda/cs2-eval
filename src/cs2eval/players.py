"""What each of the ten players is doing at one moment: the input of the network in network.py.

LightGBM sees totals per side. Here every player keeps their own place, view, health and gear,
so the network can work out who is where and facing whom."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import numpy as np

from .context import gun_class

if TYPE_CHECKING:
    from .state import _Round

FAR, FAR_WALK = 4000.0, 9000.0  # longer distances all count the same
PLAYER_FEATURES = [
    "is_t", "alive",  # these two must stay first
    "x", "y", "z", "facing_x", "facing_y",  # thousands of game units; the direction they look in
    "hp", "armor", "helmet", "kit", "equip", "smokes", "flashes", "hes", "fires", "awp", "rifle", "smg", "has_bomb",
    "blind_secs", "dist_a", "dist_b", "dist_bomb",
    "sees", "seen_by",  # enemies in view, and enemies who have them in view
    "speed", "reloading", "no_ammo", "scoped", "no_gun_out", "pistol_out", "poor", "mate_dist", "enemy_dist",
    "located_secs",  # how long ago an enemy last saw or heard them
]
SHAPE = (10, len(PLAYER_FEATURES))
DTYPE = np.float16


def describe(r: "_Round", tick: int) -> bytes:
    """Ten rows of PLAYER_FEATURES as raw numbers, dead players last with everything but the side at 0."""
    everyone = sorted(r.players.values(), key=lambda p: (not p["alive"], p["side"], p["player_id"]))[:SHAPE[0]]
    out = np.zeros(SHAPE)
    out[:len(everyone), 0] = [p["side"] == "T" for p in everyone]
    ps = [p for p in everyone if p["alive"]]
    if not ps:
        return out.astype(DTYPE).tobytes()
    n, ctx = len(ps), r.context
    pos = np.array([(p["x"], p["y"], p["z"]) for p in ps], float)
    yaw = np.radians([p["yaw"] if p.get("yaw") is not None else 0.0 for p in ps])
    face = np.stack([np.cos(yaw), np.sin(yaw)], -1)
    way = pos[None] - pos[:, None]  # [i, j]: from player i to player j
    dist, flat = np.sqrt((way ** 2).sum(-1)), np.hypot(way[..., 0], way[..., 1])
    ahead = np.einsum("ik,ijk->ij", face, way[..., :2]) / np.where(flat > 0, flat, 1)
    side = out[:n, 0]
    enemy = side[:, None] != side[None]
    knows_view = np.array([p.get("yaw") is not None for p in ps])
    looks = ctx.sight.open(r.map_name, pos, pos) & enemy & (ahead > 0.5) & knows_view[:, None]
    mate = ~enemy & ~np.eye(n, dtype=bool)
    closest = lambda who: np.where(who, dist, FAR).min(1).clip(max=FAR) / 1000
    mates, enemies = closest(mate), closest(enemy)
    for i, p in enumerate(ps):
        walk = r.geo.distances(r.map_name, *pos[i])
        gun, known = gun_class(p.get("active_weapon_name")), ctx.known.get(p["player_id"])
        out[i] = [
            side[i], 1, *(pos[i] / 1000), *face[i], p["hp"] / 100, p["armor"] / 100, p["helmet"], p["defuser"],
            p["equip"] / 5000, p["smokes"] or 0, p["flashes"] or 0, p["hes"] or 0, p["fires"] or 0,
            p["primary"] == "awp", p["primary"] == "rifle", p["primary"] not in ("awp", "rifle", "none", None, ""),
            p["has_bomb"] or 0, max(0.0, ctx.flash.get(p["player_id"], (0, 0))[1] - tick) / r.rate,
            *(min(walk.get(s, FAR_WALK), FAR_WALK) / 1000 for s in "AB"),
            min(math.dist(pos[i], r.bomb_pos), FAR_WALK) / 1000 if r.bomb_pos else -1, looks[i].sum(), looks[:, i].sum(),
            r.speed.get(p["player_id"], 0.0), bool(p.get("is_in_reload")), (p.get("active_weapon_ammo") or 0) == 0,
            bool(p.get("is_scoped")), gun is None, gun == "pistol", (p["equip"] or 0) < 2000, mates[i], enemies[i],
            min((tick - known[0]) / r.rate, 30) / 10 if known else 3.0]
    return out.astype(DTYPE).tobytes()


def unpack(rows) -> np.ndarray:
    """[state, player, feature] from the bytes of many states."""
    return np.frombuffer(b"".join(rows), DTYPE).reshape(-1, *SHAPE)
