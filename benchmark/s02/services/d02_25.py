"""Serve only the open-top dumpling."""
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
    from .meals import DUMPLING, RICE, move_contents

    # Keep both packages on the actual drawer as it opens. Leave both upper doors shut.
    mujoco.mj_forward(backend.model, backend.data)
    backend.data.joint('fridge_drawer_1').qpos[0] = .403
    backend.data.joint('fridge_drawer_3').qpos[0] = .12
    move_contents(backend, 6)
    mujoco.mj_forward(backend.model, backend.data)
    # The original rear locations remain under the intermediate drawer even
    # at full extension. Both snacks start forward of the upper front.
    place(backend, DUMPLING, (2.29, .916, .167))
    place(backend, RICE, (2.50, .916, .181))
    mujoco.mj_forward(backend.model, backend.data)


class Request(Table, History):
    pass


def begin(backend, setup):
    return Request(25, backend, setup)
