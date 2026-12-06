import pytest

from pitesqd.systems import SystemConfig, build_system


@pytest.fixture(scope="session")
def hub4():
    return build_system(SystemConfig(kind="hubbard", name="hub4", norb=4, nelec=[2, 2], U=4.0, periodic=False))


@pytest.fixture(scope="session")
def h4chain():
    atom = "H 0 0 0; H 0 0 0.9; H 0 0 1.8; H 0 0 2.7"
    return build_system(SystemConfig(kind="molecule", name="h4", atom=atom, basis="sto-3g", norb=4, nelec=[2, 2]))
