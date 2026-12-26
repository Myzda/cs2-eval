import numpy as np
import polars as pl
import pytest

from cs2eval.model import WinProbModel, blend, encode, sigmoid
from cs2eval.network import Inputs, Network
from cs2eval.state import FEATURES


@pytest.fixture(scope="module")
def states(sample_path):
    from cs2eval.dataset import match_states
    from cs2eval.demo import load_match
    return match_states(load_match(sample_path), WinProbModel.load().geo)


def small(states, cats):
    rng = np.random.default_rng(0)
    i = Inputs.fit(states, cats)
    n = i(states).shape[1]
    net = lambda: [rng.normal(size=s).astype(np.float32) * 0.1 for s in ((8, n), (8,), (8, 8), (8,), (1, 8), (1,))]
    return Network(i, [net(), net()])


def test_inputs_have_no_gaps_even_for_an_unknown_map(states):
    cats = {"map_name": ["de_inferno", "de_nuke"], "bomb_site": ["A", "B"]}
    i = Inputs.fit(states, cats)
    odd = states.with_columns(map_name=pl.lit("de_new"), t_dist_a=pl.lit(float("nan")))
    assert np.isfinite(i(states)).all() and np.isfinite(i(odd)).all()


def test_save_and_load_give_the_same_numbers(states, tmp_path):
    cats = {"map_name": ["de_inferno", "de_nuke"], "bomb_site": ["A", "B"]}
    net = small(states, cats)
    net.save(tmp_path / "n.npz")
    assert np.allclose(net.logit(states), Network.load(tmp_path / "n.npz", cats).logit(states))


def test_the_model_is_the_average_of_trees_and_network(states):
    m = WinProbModel.load()
    assert m.network is not None
    trees = m.booster.predict(encode(states, m.categories))
    assert np.allclose(m.predict(states), blend(trees, m.network.logit(states)))
    one = states.head(1)
    lo, hi = sorted((trees[0], sigmoid(m.network.logit(one))[0]))
    assert lo - 1e-9 <= m.predict(one)[0] <= hi + 1e-9
    assert set(m.network.inputs.numeric) <= set(FEATURES)
