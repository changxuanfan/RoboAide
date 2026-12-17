"""Set out an oat breakfast for a guest."""

from ._d02_table import Table
from .kitchen import History, service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
arrange, _ = service(18)


def prepare(backend, setup):
    import mujoco

    from .kitchen import place
    from .meals import OATS

    arrange(backend, setup)
    # Start the package on its actual base, not tipping on the edge of the mat.
    mujoco.mj_forward(backend.model, backend.data)
    q = backend.data.joint(backend.model.body_jntadr[backend.model.body(OATS).id])
    q.qpos[3:] = [1.0, 0.0, 0.0, 0.0]
    q.qvel[:] = 0.0
    mujoco.mj_forward(backend.model, backend.data)
    place(backend, OATS, (3.853, 2.86, 0.838))
    mujoco.mj_forward(backend.model, backend.data)


class Request(Table, History):
    pass


def begin(backend, setup):
    return Request(18, backend, setup)
