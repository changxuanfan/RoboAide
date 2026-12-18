import mujoco
import numpy as np

from benchmark.s01.setups import move_opening_objects, penetration

from .trolley import OPTIONS as OPTIONS
from .trolley import SETUP as SETUP

SCENE_STATE = 'wheelchair'


def prepare(b, setup):
    # The incidental candy previously sat on top of the only notebook.
    # Preserve the same item on the same desktop, on a clear side patch.
    name = 'on_desk_11_candy'
    m, d = b.model, b.data
    lo, hi = b.aabb(name)
    center = np.array([*(lo[:2] + hi[:2]) / 2, lo[2]])
    for x in (1.69, 1.74, 1.79, 1.84, 1.89, 1.66):
        for y in (-2.4, -2.45, -2.35, -2.30, -2.26, -2.51, -2.20, -1.98, -1.91, -1.88, -1.61, -1.56):
            hit = np.array([-1], dtype=np.int32)
            length = mujoco.mj_ray(m, d, np.array([x, y, .82]), np.array([0., 0., -1.]),
                                   None, 1, -1, hit)
            if not .062 < length < .078:
                continue
            offset = np.array([x, y, .752]) - center
            move_opening_objects(b, (name,), offset)
            if penetration(b, (name,)) >= -.0001:
                return
            move_opening_objects(b, (name,), -offset)
    raise ValueError('A clear, supported desk patch for the loose candy is required')


OPTIONS = dict(OPTIONS, robot_pose='door')
