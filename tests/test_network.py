import numpy as np
import polars as pl
import pytest

from cs2eval import network as nw
from cs2eval.model import WinProbModel, blend, encode, sigmoid
from cs2eval.network import Inputs, Network
from cs2eval.players import PLAYER_FEATURES, SHAPE, unpack
from cs2eval.state import FEATURES, PLAYERS

CATS = {"map_name": ["de_inferno", "de_nuke"], "bomb_site": ["A", "B"]}


@pytest.fixture(scope="module")
def states(sample_path):
    from cs2eval.dataset import match_states
    from cs2eval.demo import load_match
    return match_states(load_match(sample_path), WinProbModel.load().geo)


def weights(n, seed):
    """A network of the right shape with random numbers in it."""
    rng, f, w, h = np.random.default_rng(seed), len(PLAYER_FEATURES), 4, 8
    shapes = {"state": (w, n), "player.0": (2 * w, f + w), "player.1": (w, 2 * w), "looks.0.me": (w, w),
              "looks.0.out": (w, 3 * w), "looks.0.norm": (w,), "head.0": (h, n + 2 * w), "head.1": (h, h), "head.2": (1, h)}
    out = {f"{k}.weight": rng.normal(size=s) for k, s in shapes.items()} | {f"{k}.bias": rng.normal(size=s[0]) for k, s in shapes.items()}
    out |= {"looks.0.them.weight": rng.normal(size=(w, w)), "looks.0.between.weight": rng.normal(size=(w, 7))}
    return {k: (v * 0.3).astype(np.float32) for k, v in out.items()} | {"mean": np.zeros(f, np.float32), "std": np.ones(f, np.float32)}


def small(states):
    i = Inputs.fit(states, CATS)
    n = i(states).shape[1]
    return Network(i, [weights(n, 0), weights(n, 1)])


def test_inputs_have_no_gaps_even_for_an_unknown_map(states):
    i = Inputs.fit(states, CATS)
    odd = states.with_columns(map_name=pl.lit("de_new"), t_dist_a=pl.lit(float("nan")))
    assert np.isfinite(i(states)).all() and np.isfinite(i(odd)).all()


def test_players_agree_with_the_totals_per_side(states):
    p = unpack(states[PLAYERS].to_list()).astype(float)
    assert p.shape == (len(states), *SHAPE) and np.isfinite(p).all()
    at = PLAYER_FEATURES.index
    is_t, alive = p[..., at("is_t")] == 1, p[..., at("alive")] == 1
    for side, who in (("t", alive & is_t), ("ct", alive & ~is_t)):
        assert (who.sum(1) == states[f"{side}_alive"].to_numpy()).all()
        assert np.allclose((p[..., at("hp")] * who).sum(1) * 100, states[f"{side}_hp"], atol=0.3)
        assert np.allclose((p[..., at("smokes")] * who).sum(1), states[f"{side}_smokes"])
    assert (p[~alive][:, 1:] == 0).all()  # nothing about the dead but their side


def test_save_and_load_give_the_same_numbers(states, tmp_path):
    net = small(states)
    net.save(tmp_path / "n.npz")
    assert np.allclose(net.logit(states), Network.load(tmp_path / "n.npz", CATS).logit(states))


def test_the_order_of_the_players_and_the_dead_do_not_matter(states):
    net, p = small(states), unpack(states[PLAYERS].to_list())
    z = net.logit(states)
    assert z.std() > 0.01
    assert np.allclose(z, net.logit(states, p[:, np.random.default_rng(0).permutation(10)]), atol=1e-4)
    dead = p.copy()
    dead[..., 2:][p[..., 1] == 0] = 7
    assert np.allclose(z, net.logit(states, dead), atol=1e-6)


def test_predicting_is_the_same_calculation_as_training(states):
    torch = pytest.importorskip("torch")
    x, p = Inputs.fit(states, CATS)(states), unpack(states[PLAYERS].to_list()).astype(np.float32)
    module = nw._module(x.shape[1], *nw.player_scale(p)).eval()
    with torch.no_grad():
        z = module(torch.from_numpy(x), torch.from_numpy(p)).numpy()
    assert np.allclose(z, Network._logit({k: v.numpy() for k, v in module.state_dict().items()}, x, p), atol=1e-4)


def test_the_model_is_the_average_of_trees_and_networks(states):
    m = WinProbModel.load()
    assert m.network is not None
    trees = m.booster.predict(encode(states, m.categories))
    assert np.allclose(m.predict(states), blend(trees, m.network.logit(states)))
    one = states.head(1)
    lo, hi = sorted((trees[0], sigmoid(m.network.logit(one))[0]))
    assert lo - 1e-9 <= m.predict(one)[0] <= hi + 1e-9
    assert set(m.network.inputs.numeric) <= set(FEATURES)


def test_matchmaking_pulls_the_chance_towards_even(states):
    m = WinProbModel.load()
    pro, casual = m.predict(states), m.predict(states, mode="Premier")
    assert (np.abs(casual - 0.5) <= np.abs(pro - 0.5)).all() and ((casual > 0.5) == (pro > 0.5)).all()
    assert np.allclose(m.predict(states, mode=None), pro)
