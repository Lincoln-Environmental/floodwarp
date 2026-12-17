import warp as wp


def pytest_configure(config):
    wp.init()


def pytest_addoption(parser):
    parser.addoption("--full-refinement", action="store_true",
                     help="Include fine-grid analytical checks in tests/local")
