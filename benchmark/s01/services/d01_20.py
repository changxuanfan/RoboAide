import mujoco

from .care import place
from .trolley import OPTIONS as OPTIONS
from .trolley import SETUP as SETUP

SCENE_STATE = 'armchair'
DRAWERS = ('desk_PrismaticJoint_left', 'desk_PrismaticJoint_right')


def open_desk(b):
    for k in DRAWERS:
        q = b.data.joint(k).qpos
        side = k.split('_')[-1]
        offset = -.213 - float(q[0])
        for key, info in b.objects.items():
            if f'desk_drawer_{side}_' in key:
                b.data.qpos[info['qadr']] += offset
        q[0] = -.213
    mujoco.mj_forward(b.model, b.data)


def prepare(b, setup):
    open_desk(b)
    place(b, 'paper_ball0', [1.36, -2.15, .657, 1., 0., 0., 0.])
    place(b, 'paper_ball1', [1.334, -1.625, .642, 1., 0., 0., 0.])
    place(b, 'paper_ball2', [.223, -2.20, .742, 1., 0., 0., 0.])
    place(b, 'egg', [.195, -2.4, .774])
    place(b, 'bread_roll', [.474, -2.406, .773])


OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
