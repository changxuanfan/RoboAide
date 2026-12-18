from .care import place
from .comfort import INITIAL as INITIAL
from .d01_20 import open_desk
from .trolley import OPTIONS as CLEAR
from .trolley import SETUP as SETUP

SCENE_STATE = 'armchair'
OPTIONS = dict(CLEAR, lighting_time='night')


def prepare(b, setup):
    open_desk(b)
    place(b, 'adhesive_tape', [.226, -2.2, .746])
    place(b, 'keypad_phone', [.39, -2.18, .743, 1., 0., 0., 0.])
    b.data.joint('glasses_case_lid').qpos[0] = 1.52


OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
