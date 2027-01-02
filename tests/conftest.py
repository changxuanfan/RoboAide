"""Choose the core before any test imports a robot or scene module."""

from robocare import acceleration


def pytest_addoption(parser):
    parser.addoption(
        "--physics-engine",
        choices=acceleration.ENGINES,
        help="Select a core for the suite, including isolated recovery tests",
    )


def pytest_configure(config):
    engine = config.getoption("--physics-engine")
    if engine is None and not acceleration.LOCAL.exists() and acceleration._runtime is None:
        engine = "official"
    acceleration.configure(engine)
