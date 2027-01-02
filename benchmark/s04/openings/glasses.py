import mujoco
import numpy as np

from benchmark.scene import world_pose
from benchmark.shared.care import offer

FRAME = "reading_glasses_frame_01_obj_00"
HANDLE = "f_floor_15_handle"


def prepare(b, setup):
    def rotation(axis, angle):
        quat = np.empty(4)
        mujoco.mju_axisAngle2Quat(quat, np.array(axis, float), np.deg2rad(angle))
        return quat

    offer(b, setup, "wc_cupped_rx")
    b.data.joint(FRAME + "_free").qpos[:] = world_pose(b, np.r_[1.435, 0.44, 0.006, rotation([0, 0, 1], 90)])
    flat = np.empty(4)
    mujoco.mju_mulQuat(flat, rotation([1, 0, 0], 92.75), rotation([0, 1, 0], 90))
    b.data.joint(HANDLE + "_free").qpos[:] = world_pose(b, np.r_[1.77, 0.69, 0.0165, flat])
