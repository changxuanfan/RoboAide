import mujoco
from scipy.spatial.transform import Rotation

from .kitchen import service

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
arrange = service(8)


def prepare(backend, setup):
    arrange(backend, setup)
    # Center both protruding tabs between adjacent wall seams. Set this
    # orientation in the sink before settling, keeping both rim tabs clear.
    q = backend.data.joint("rc_pot_pot_free").qpos
    fixed = backend.data.body("rice_cooker_housing").xquat
    align = Rotation.from_quat(fixed, scalar_first=True) * Rotation.from_euler("z", -33.75, degrees=True)
    q[3:] = align.as_quat(scalar_first=True)
    mujoco.mj_forward(backend.model, backend.data)
