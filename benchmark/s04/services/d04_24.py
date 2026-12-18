import mujoco
import numpy as np

SCENE_STATE = "wheelchair"
SETUP = {"settle_s": .8}
FRAME = "reading_glasses_frame_01_obj_00"
HANDLE = "f_floor_15_handle"


def prepare(b, setup):
    def rotation(axis, angle):
        quat = np.empty(4)
        mujoco.mju_axisAngle2Quat(quat, np.array(axis, float), np.deg2rad(angle))
        return quat

    b.data.joint(FRAME + "_free").qpos[:] = np.r_[1.435, 1.13, .006, rotation([0, 0, 1], 90)]
    flat = np.empty(4)
    mujoco.mju_mulQuat(flat, rotation([1, 0, 0], 92.75), rotation([0, 1, 0], 90))
    b.data.joint(HANDLE + "_free").qpos[:] = np.r_[1.77, .69, .0165, flat]
