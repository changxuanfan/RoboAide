"""Apply nursery placements before the passive settling interval."""

import mujoco
import numpy as np

from benchmark.scene import world_pose
from robocare.room_view import forward

from .. import pacifier


def _pose(b, name):
    start = b.objects[name]["qadr"]
    return b.data.qpos[start : start + 7]


def prepare(b, setup):
    m, d = b.model, b.data
    if setup.get("clear_chair"):
        for name, pos in pacifier.COMMON.items():
            pacifier.stage(m, d, name, world_pose(b, pos))
    for host, xy in setup.get("cargo", {}).items():
        # Only move the actual layout contents. Similar names can belong to independent props.
        delta = np.asarray(world_pose(b, xy)) - _pose(b, host)[:2]
        for item in b.cargo[host]:
            _pose(b, item)[:2] += delta
    for name, value in setup.get("items", {}).items():
        j = m.body_jntadr[m.body(name).id]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        d.joint(j).qpos[:] = world_pose(b, value)
        d.joint(j).qvel[:] = 0
    for name, value in setup.get("joints", {}).items():
        d.joint(name).qpos[0] = value
    for name, state in setup.get("switches", {}).items():
        b.set_switch(name, state)
    for name, liters in setup.get("water", {}).items():
        b.sim.behaviors[name].set_initial_liquid(liters, 22.0)
    forward(m, d)
