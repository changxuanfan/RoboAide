"""Finish two guest settings."""
from ._d02_table import Table
from .kitchen import History

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1


def prepare(backend, setup):
    import mujoco

    from .kitchen import place
    from .meals import CUPS, SPOONS

    mujoco.mj_forward(backend.model, backend.data)
    place(backend, CUPS[0], (3.70, 3.17, .823))
    place(backend, SPOONS[2], (4.00, 3.05, .790))
    place(backend, CUPS[1], (4.095, 2.905, .823))
    place(backend, SPOONS[1], (3.810, 2.818, .780))
    mujoco.mj_forward(backend.model, backend.data)


class Request(Table, History):
    pass


def begin(backend, setup):
    return Request(24, backend, setup)
