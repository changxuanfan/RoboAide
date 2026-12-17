"""Return milk and two different frozen portions to their cold compartments."""
import mujoco
import numpy as np

from roboaide.physics import contacts

from ._d02_table import Table
from .kitchen import History, place
from .meals import DUMPLING, MILK, RICE, STAGE, move_contents

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
OPENING = {"fridge_door_l": .81, "fridge_door_r": 1.23,
           "fridge_drawer_1": .404, "fridge_drawer_3": .41}


def prepare(backend, setup):
    data = backend.data
    mujoco.mj_forward(backend.model, data)
    for key, value in OPENING.items():
        data.joint(key).qpos[0] = value
    move_contents(backend, 30)
    mujoco.mj_forward(backend.model, data)
    for item, destination in STAGE[25].items():
        place(backend, item, destination)
    place(backend, MILK, (2.437, 2.221, .969))
    mujoco.mj_forward(backend.model, data)


def _on_lower_shelf(b):
    """Only the floor of door_r_bin0 may bear the carton, not the other two bins on the same body."""
    m = b.model
    table = contacts.table(m, b.data)
    milk = m.body(MILK).id
    floor = m.geom("fridge_door_r_c3j_3").id
    load = 0.
    for i in np.flatnonzero(table.active & (table.geom == floor).any(axis=1)):
        side = int(table.geom[i, 0] == floor)
        if table.body[i, side] == milk:
            up = table.frame[i, 2::3] @ table.force(i)[:3]
            load += up if side else -up
    return load >= .8 * m.body_mass[milk] * -m.opt.gravity[2]


class Groceries(History):
    def check(self, b):
        cupboard = b.sim.behaviors["fridge"].s
        return (cupboard["sealed"] and all(abs(b.data.joint(k).qpos[0]) < .02 for k in OPENING)
                and self.supported(b, RICE, ["fridge_drawer_1"])
                and self.supported(b, DUMPLING, ["fridge_drawer_3"])
                and b.data.body(MILK).xmat[8] > .94 and self.supported(b, MILK, ["fridge_door_r"])
                and _on_lower_shelf(b)), False


class Request(Table, Groceries):
    pass


def begin(backend, setup):
    return Request(30, backend, setup)
