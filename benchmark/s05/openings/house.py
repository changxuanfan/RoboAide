from copy import deepcopy

from benchmark.home.openings import configure

from .apartment_starts import OPENINGS
from .cross import OPENING


def prepare(b, setup):
    k = int(setup["service"][-2:])
    spec = deepcopy(OPENING)
    spec["stage"].update(OPENINGS[k]["stage"])
    spec["keep"] = list(OPENINGS[k]["keep"])
    configure(b, setup, spec)
