import hashlib
import math

import mujoco
import numpy as np

from roboaide.harness.backend import MujocoBackend

TOY = "p3_helicopter_body"
DECOYS = ("p3_diecast_body", "p3_stopwatch_body")


def stage(model, data, seed):
    """Arrange only at opening. The one registered opening retains the original episode-zero realization."""
    selected = int(hashlib.sha256(b"7527:s05-find-helicopter:0").hexdigest()[:12], 16)
    if seed != selected:
        raise ValueError("Unregistered helicopter opening")

    def place(name, xyz, axis=None, relative=False):
        j = model.body(name).jntadr[0]
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(name)
        q = data.joint(j).qpos
        q[:3] = xyz
        if axis is not None:
            quat = np.empty(4)
            mujoco.mju_axisAngle2Quat(quat, np.array(axis, float), math.pi / 2)
            if relative:
                mujoco.mju_mulQuat(q[3:], quat, q[3:].copy())
            else:
                q[3:] = quat
        data.joint(j).qvel[:] = 0

    # Lay these two tall articles flat so the drawer can pass the bed frame.
    place("bed_dr1_zoo_body", [3.16, 1.802, 0.0495], [1, 0, 0])
    place("p3_microphone_body", [3.31, 1.55, 0.0715], [0, 1, 0])
    place(TOY, [2.964, 1.756, 0.0395])
    place(DECOYS[0], [2.964, 0.741, 0.0415], [0, 0, 1], relative=True)


class SearchBackend(MujocoBackend):

    def apply_initial(self, init, realized, C, before_settle=None):
        if int(realized["episode"]) != 0:
            raise ValueError("Only the registered opening is available")
        stage(self.model, self.data, int(realized["seed"]))
        super().apply_initial(init, realized, C, before_settle)

    def mark_initial(self):
        super().mark_initial()
        self.resident.R.mark_start()
