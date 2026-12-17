"""Shared parameters for local refinement tests."""
import pytest
import warp as wp

from floodwarp import GridBuilder


@pytest.fixture(params=["cpu", "cuda:0"] if wp.is_cuda_available() else ["cpu"])
def device(request):
    return request.param


@pytest.fixture(params=["blocks", "quadtree"])
def method(request):
    return request.param


@pytest.fixture(scope="session")
def full_refinement(pytestconfig):
    return pytestconfig.getoption("--full-refinement")


@pytest.fixture
def builder():
    grid = GridBuilder(extent=(0., 0., 10., 6.), base_size=1.)
    return grid.refine_points([(3.1, 3.4)], cell_size=.25)


@pytest.fixture
def mesh(builder, method):
    return builder.build(method=method, block_size=2)
