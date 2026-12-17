"""Bring the spare spoon within reach. No handoff or consent to touch."""

import mujoco

from ._d02_access import MAT, OTHER, SPOON, Access, keep_active
from .kitchen import place

SCENE_STATE = "old_person_table_rx"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1


def prepare(backend, setup):
    mujoco.mj_forward(backend.model, backend.data)
    # The extended-hand room has no default diner setting. Use the room's own tableware.
    place(backend, MAT, (3.771, 2.552, 0.770))
    place(backend, OTHER, (3.819, 2.564, 0.793))
    place(backend, SPOON, (4.167, 2.690, 0.769))
    keep_active(backend, SPOON)
    mujoco.mj_forward(backend.model, backend.data)


def begin(backend, setup):
    return Access(10, backend, setup)
