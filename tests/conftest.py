from pathlib import Path

import pytest

from cs2eval.demo import load_match
from cs2eval.model import WinProbModel
from cs2eval.wpa import analyze

SAMPLE = sorted((Path(__file__).parents[1] / "samples").iterdir())[0]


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
