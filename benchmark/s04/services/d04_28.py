import mujoco

from .storage import PACK, lay

SCENE_STATE = "wheelchair"
OPTIONS = {"robot_pose": [3.05, 2.2, 180.]}
SETUP = {"settle_s": .8}


def prepare(b, setup):
    # Micrometres of spring motion are visible on the 720:1 pointer. The
    # ordinary sleep cutoff freezes the rack before an unloaded return.
    # Keep only this calibrated instrument live; do not drive its reading.
    root = b.model.body('f_floor_3_base').id
    tree = int(b.model.body_treeid[root])
    if tree < 0 or b.model.body_treeid[b.model.jnt_bodyid[b.model.joint('f_floor_3_disc').id]] != tree:
        raise ValueError('Expected one physical dial scale')
    b.model.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    lay(b, {PACK: (1.773, .251, .060)})
    b.data.joint("f_floor_3_wheel").qpos[0] = 1.76
    b.data.joint("f_floor_3_zero_ring").qpos[0] = .22
