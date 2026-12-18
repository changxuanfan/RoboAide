import mujoco

from .kitchen import place
from .meals import MILK, STAGE, move_contents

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
