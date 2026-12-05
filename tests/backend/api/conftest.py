import pytest

from illiquid.api.store import RunSpec, RunStore
from illiquid.eval.backtest import BacktestConfig

SMALL = {"n_issuers": 40, "n_days": 300}


@pytest.fixture(scope="session")
def store(tmp_path_factory):
    s = RunStore(tmp_path_factory.mktemp("runs"), backtest_config=BacktestConfig(warmup_bd=150))
    yield s
    s.close()


@pytest.fixture(scope="session")
def done_run(store):
    run_id = store.create(RunSpec(seed=7, **SMALL))
    st = store.wait(run_id)
    assert st["state"] == "done", st
    return run_id
