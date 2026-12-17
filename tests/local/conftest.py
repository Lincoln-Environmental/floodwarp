"""Shared parameters for local refinement tests."""

import pytest
from floodwarp import GridBuilder


@pytest.fixture(scope="session")
def full_refinement(pytestconfig):
    return pytestconfig.getoption("--full-refinement")


@pytest.fixture
def builder():
    grid = GridBuilder(extent=(0.0, 0.0, 10.0, 6.0), base_size=1.0)
    return grid.refine_points([(3.1, 3.4)], cell_size=0.25)


@pytest.fixture
def mesh(builder):
    return builder.build(method="blocks", block_size=2)
