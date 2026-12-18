from .care import offer
from .comfort import INITIAL as INITIAL

SCENE_STATE = 'wheelchair'
OPTIONS = dict(lite=False, lighting_time='night', robot_pose='room_center')
SETUP = {'settle_s': .45}


def prepare(b, setup):
    offer(b, 'wc_armrest_rx')
