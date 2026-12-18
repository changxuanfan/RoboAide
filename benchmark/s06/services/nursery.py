import math

import mujoco

from .. import pacifier


def prepare(b, setup):
    if setup.get("clear_chair"):
        for name, pos in pacifier.COMMON.items():
            pacifier.stage(b.model, b.data, name, pos)
    if setup.get("empty_warmer"):
        b.data.joint("bottle_warmer_dial").qpos[0] = math.pi / 3
    for name, liters in setup.get("water", {}).items():
        b.sim.command(name, "fill", liters=liters, temp_c=20.)
    mujoco.mj_forward(b.model, b.data)
