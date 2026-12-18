import mujoco
from scipy.spatial.transform import Rotation

from . import meals as a
from ._d02_table import GUEST_SPOONS
from .kitchen import place

SCENE_STATE = "old_person_table"
OPTIONS = {}
SETUP = {"settle_s": 0.72}
INITIAL = {}
EPISODES = 1
LEFT, RIGHT = "fridge_door_l", "fridge_door_r"
BUN, PAN = "filled_bun_om_001_body", "scallion_pancake_om_001_body"


def prepare(b, setup):
    m, d = b.model, b.data
    mujoco.mj_forward(m, d)
    for joint_name, value in a.OPEN[14].items():
        d.joint(joint_name).qpos[0] = value
    a.move_contents(b, 14)
    mujoco.mj_forward(m, d)
    # Seat the two loose foods and carton upright in their own lower door bins.
    for leaf, key, pos, quat in (
        (RIGHT, PAN, (0.202831, 0.554998, 1.0494), (0.709316, -0.076727, -0.034751, 0.69984)),
        (RIGHT, a.MILK, (0.303, 0.500, 1.049), (1.0, 0.0, 0.0, 0.0)),
        (LEFT, BUN, (-0.134083, 0.50109, 1.0603), (0.594961, -0.31329, 0.552985, 0.492014)),
    ):
        door = d.body(leaf)
        rot = Rotation.from_quat(door.xquat, scalar_first=True)
        q = d.joint(m.body_jntadr[m.body(key).id]).qpos
        q[:3] = door.xpos + rot.apply(pos)
        q[3:] = (rot * Rotation.from_quat(quat, scalar_first=True)).as_quat(scalar_first=True)
    for spoon in GUEST_SPOONS:
        d.joint(m.body_jntadr[m.body(spoon).id]).qpos[3:] = Rotation.from_euler("z", -90, degrees=True).as_quat(
            scalar_first=True
        )
    mujoco.mj_forward(m, d)
    for name, pt in a.PORTIONS.items():
        place(b, name, pt)
    place(b, a.ROLL, (3.688, 3.155, 0.825))
    place(b, a.CAKE, (4.05, 3.14, 0.817))
    place(b, GUEST_SPOONS[0], (4.177, 2.863, 0.780))
    place(b, GUEST_SPOONS[1], (4.286, 2.866, 0.780))
    mujoco.mj_forward(m, d)
