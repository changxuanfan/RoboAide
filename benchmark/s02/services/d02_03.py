"""Deliver soaking water to the prep area."""
from ._d02_water import Water
from .kitchen import service
from .measured_pot import MeasuredPot

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(3)


class Request(Water, MeasuredPot):
    pass


def begin(backend, setup):
    return Request(3, backend, setup)
