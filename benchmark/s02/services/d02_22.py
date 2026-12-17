"""Return the garlic to the prep board."""

import mujoco

from ._d02_hand import TARGET, Exchange, arrange

SCENE_STATE = "old_person_table_rx"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1


def prepare(backend, setup):
    arrange(22, backend, setup)
    # Limit the wake policy to the transferred item. Reawakening a sleeping
    # contact under a light pinch can create a spurious pressure impulse.
    model = backend.model
    tree = int(model.body_treeid[model.body(TARGET[22]).id])
    if tree < 0:
        raise ValueError("Expected a dynamic transfer item")
    model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)


def begin(backend, setup):
    return Exchange(22, backend, setup)
