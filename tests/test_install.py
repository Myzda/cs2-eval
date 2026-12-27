"""What the app needs to run on a computer without any developer tools."""

import socket
import subprocess
import sys

import lightgbm as lgb
import numpy as np

from cs2eval import server
from cs2eval.model import ASSETS, CATEGORICAL
from cs2eval.state import FEATURES
from cs2eval.trees import Trees


def test_trees_give_the_same_answers_as_lightgbm():
    rng = np.random.default_rng(0)
    real = lgb.Booster(model_file=str(ASSETS / "wp_model.txt"))
    low, high = np.array([(-1, 12) if f in CATEGORICAL else (-5, 5) for f in FEATURES], float).T
    x = rng.uniform(low, high, (4000, len(FEATURES))) * np.where(low == -5, rng.choice([1, 10, 100, 1000], (4000, 1)), 1)
    x[rng.random(x.shape) < 0.05] = np.nan
    x[:, [FEATURES.index(c) for c in CATEGORICAL]] = np.round(x[:, [FEATURES.index(c) for c in CATEGORICAL]])
    assert np.abs(real.predict(x) - Trees.load(ASSETS / "wp_model.txt").predict(x)).max() < 1e-12


def test_the_app_runs_without_the_training_tools():
    code = ("import sys\nfor m in ('lightgbm', 'sklearn', 'torch', 'streamlit', 'kaleido'): sys.modules[m] = None\n"
            "import cs2eval.server, cs2eval.replay, cs2eval.cli\n"
            "from cs2eval.model import WinProbModel\nWinProbModel.load()")
    subprocess.run([sys.executable, "-c", code], check=True)


def test_starting_twice_opens_the_site_that_is_already_running(monkeypatch):
    opened, started = [], []
    monkeypatch.setattr(server.webbrowser, "open", opened.append)
    monkeypatch.setattr(server, "fetch", lambda: None)
    monkeypatch.setattr("uvicorn.run", lambda app, **k: started.append(k["port"]))
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        port = s.getsockname()[1]
        monkeypatch.setattr(server, "_is_ours", lambda url: True)
        server.run("127.0.0.1", port, 24, True)
        assert opened == [f"http://localhost:{port}/"] and not started
        monkeypatch.setattr(server, "_is_ours", lambda url: False)  # another program has the port
        server.run("127.0.0.1", port, 24, False)
        assert started and started[0] != port
