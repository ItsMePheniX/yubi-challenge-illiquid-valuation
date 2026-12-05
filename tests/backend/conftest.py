import sys
from pathlib import Path

# Make shared helpers (strategies.py) importable from any test sub-folder.
sys.path.insert(0, str(Path(__file__).parent))

import pytest

from illiquid.data.loaders import load_inputs
from illiquid.data.synthetic.config import SyntheticConfig
from illiquid.data.synthetic.generator import generate


@pytest.fixture(scope="session")
def small_market_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("small_market")
    generate(SyntheticConfig(seed=7, n_issuers=80, n_days=330)).write(d)
    return d


@pytest.fixture(scope="session")
def small_inputs(small_market_dir):
    return load_inputs(small_market_dir)
