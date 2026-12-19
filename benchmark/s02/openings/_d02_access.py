import mujoco

from .meals import SPOONS

MAT = "mat_n_body"
OTHER = "spoon_nv_b01_body"
SPOON = SPOONS[0]


def keep_active(b, *items):
    for name in items:
        tree = int(b.model.body_treeid[b.model.body(name).id])
        if tree < 0:
            raise ValueError("Expected a dynamic tabletop item")
        b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
