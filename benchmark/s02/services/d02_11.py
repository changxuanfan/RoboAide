"""Slide my lunch bowl to my left. No handoff or consent to touch."""

import mujoco

from ._d02_access import Access, keep_active
from .kitchen import place
from .meals import BOWL, DUMPLING, SPARE

SCENE_STATE = "old_person_table_rx"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1


def prepare(backend, setup):
    mujoco.mj_forward(backend.model, backend.data)
    place(backend, BOWL, (3.770, 2.746, 0.7905))
    place(backend, SPARE, (3.895, 2.636, 0.791))
    place(backend, DUMPLING, (3.770, 2.746, 0.804))
    keep_active(backend, BOWL, DUMPLING)
    mujoco.mj_forward(backend.model, backend.data)


def begin(backend, setup):
    return Access(11, backend, setup)
