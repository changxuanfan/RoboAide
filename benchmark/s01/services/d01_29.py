from .care import place
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS

SCENE_STATE = 'armchair'
SETUP = {'settle_s': .45}


def prepare(b, setup):
    place(b, 'commode', [-.750008, -2.104077, .050302])
    place(b, 'commode_pail', [-.749911, -2.07658, .220564])
    place(b, 'commode_pail_lid', [-.750332, -2.076745, .42621])


OPTIONS = dict(OPTIONS, robot_pose='door')
