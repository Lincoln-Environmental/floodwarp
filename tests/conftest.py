import pytest
import warp as wp


def pytest_configure(config):
    wp.init()


def pytest_addoption(parser):
    parser.addoption(
        "--full-refinement", action="store_true", help="Include fine-grid analytical checks in tests/local"
    )


@pytest.fixture(scope="session")
def device():
    """Exercise shared Warp cases once, preferring CUDA when it is available."""
    return "cuda:0" if wp.is_cuda_available() else "cpu"
