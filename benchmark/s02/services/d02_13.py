"""Set breakfast on the parked cart."""
from ._d02_table import Table
from .kitchen import History, service
from .trolley import CartTrip

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
prepare, _ = service(13)


class Delivery(CartTrip, History):
    pass


class Request(Table, Delivery):
    pass


def begin(backend, setup):
    return Request(13, backend, setup)
