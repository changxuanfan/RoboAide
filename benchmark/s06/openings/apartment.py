from benchmark.home.openings import configure

from .foyer import foyer_opening


def prepare(b, setup):
    configure(b, setup, foyer_opening(b, setup, setup["opening"]))
