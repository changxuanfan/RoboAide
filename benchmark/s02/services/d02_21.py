"""Replace the dry filter cartridge."""
from ._d02_controls import Controls
from .kitchen import History

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1


def prepare(backend, setup):
    # Both cartridges already exist in the ordinary kitchen.
    pass


class Request(Controls, History):
    pass


def begin(backend, setup):
    return Request(21, backend, setup)
