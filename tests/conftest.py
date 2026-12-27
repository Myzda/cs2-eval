from pathlib import Path

import os

import pytest

from cs2eval.demo import load_match
from cs2eval.model import WinProbModel
from cs2eval.wpa import analyze

os.environ["CS2EVAL_DRAWN_MAPS"] = "1"  # tests must not depend on a download
SAMPLE = sorted(p for p in (Path(__file__).parents[1] / "samples").iterdir() if p.is_dir())[0]


@pytest.fixture(scope="session")
def sample_path():
    return SAMPLE


@pytest.fixture(scope="session")
def match():
    return load_match(SAMPLE)


@pytest.fixture(scope="session")
def model():
    return WinProbModel.load()


@pytest.fixture(scope="session")
def analysis(match, model):
    return analyze(match, model)
