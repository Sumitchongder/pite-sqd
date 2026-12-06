from pathlib import Path

import pytest

from pitesqd.benchmark import expand_grid
from pitesqd.config import load_config

CONFIGS = sorted(Path(__file__).resolve().parents[1].joinpath("configs").glob("*.yaml"))


@pytest.mark.parametrize("path", CONFIGS, ids=lambda p: p.stem)
def test_config_loads(path):
    cfg = load_config(path)
    assert cfg.name == path.stem
    for specs in cfg.bench.families.values():
        for s in specs:
            assert expand_grid(s)
