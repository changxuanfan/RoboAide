from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from ._d02_lcd import ScaleLCD, panel
from .kitchen import BOWL, LEMON, SCALE, place
from .kitchen import prepare as setup_room

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
PREFIX = "kitchen_scale_dial_"


def prepare(backend, setup):
    setup_room(1, backend, setup)
    # Reuse the native look loader. Only these three visual collections change;
    # the existing body transforms and the actual spring/rack/gear are the source.
    look = backend.scene_look
    face = str(Path(__file__).parent / "data" / "d02_01" / "d02_01_face.blend")
    parts = {PREFIX + k for k in ("housing", "pointer", "dial")}
    look["assets"] = [dict(a, blend=face) if a.get("body") in parts else a for a in look.get("assets", [])]
    look["targets"] = dict(
        look.get("targets", {}),
        kitchen_scale_lcd=[panel(SCALE)],
        kitchen_scale_dial_needle=dict(
            body=PREFIX + "dial", object="Calibrated cursor", value="rot_z", pivot=[0.0, 0.0, 0.0], sign=1.0
        ),
    )
    m, d = backend.model, backend.data
    # The instrument can enter the solver's sleep state before its spring settles.
    # Keep that single tree active. Do not change the spring, gear, weight or output.
    tree = int(m.body_treeid[m.body(SCALE).id])
    if tree < 0:
        raise ValueError("Expected the original dynamic spring scale")
    m.tree_sleep_policy[tree] = int(mujoco.mjtSleepPolicy.mjSLEEP_NEVER)
    place(backend, LEMON, (4.144, 2.909, 0.797))
    place(backend, "tangerine_body", (4.245, 2.910, 0.807))
    # Keep the resident's place untouched. Bare wood, not two overlapping mats.
    mat = d.joint(m.body_jntadr[m.body("mat_n_body").id])
    mat.qpos[:] = (0.302, 2.329, 0.901, 0.7071067811865476, 0.0, 0.0, 0.7071067811865476)
    mat.qvel[:] = 0.0
    center = d.body(SCALE).xpos.copy()
    dest = np.array([3.805, 3.103, 0.764])
    rot = (
        Rotation.from_euler("z", -36, degrees=True)
        * Rotation.from_quat(d.body(SCALE).xquat, scalar_first=True).inv()
    )
    for name in (SCALE, BOWL):
        q = d.joint(m.body_jntadr[m.body(name).id])
        q.qpos[:3] = dest + rot.apply(q.qpos[:3] - center)
        q.qpos[3:] = (rot * Rotation.from_quat(q.qpos[3:], scalar_first=True)).as_quat(scalar_first=True)
        q.qvel[:] = 0.0
    mujoco.mj_forward(m, d)


def begin_capture(backend, setup):
    # Show the settled reading before the first camera request.
    backend.capture_devices = ScaleLCD(backend.sim).sample
    backend.capture_devices()
