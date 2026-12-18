import mujoco

from .storage import CLEAN, JAR, PACK, SPONGE, USED, lay

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}


def prepare(b, setup):
    # Only the two clean supports need uninterrupted reaction measurements
    # throughout handling of both lids. Keep the relevant bodies in the live
    # solve rather than switching to the sleeping contact cache mid-sample.
    for n in (PACK, CLEAN):
        tree = b.model.body_treeid[b.model.body(n).id]
        if tree < 0:
            raise ValueError("Expected two movable clean items")
        b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    lay(b, {CLEAN: (3.302, 1.005, .471), PACK: (3.307, .795, .471), USED: (.225, 1.72, .451),
            JAR: (3.032, 1.13, 0), SPONGE: (3.025, .809, 0)})
