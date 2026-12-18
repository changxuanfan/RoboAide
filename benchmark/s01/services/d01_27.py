from .care import place
from .comfort import INITIAL as INITIAL
from .trolley import OPTIONS as CLEAR
from .trolley import SETUP as SETUP

SCENE_STATE = 'semi'
OPTIONS = dict(CLEAR, lighting_time='night')


def prepare(b, setup):
    place(b, 'hearing_aid_right', [.258, -2.194, .747])


OPTIONS = dict(OPTIONS, robot_pose='aisle_north')
