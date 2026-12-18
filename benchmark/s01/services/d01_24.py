from .care import offer
from .comfort import INITIAL as INITIAL
from .offered_start import seat
from .trolley import OPTIONS as CLEAR

SCENE_STATE = 'wheelchair'
SETUP = {'settle_s': 1.25}
OPTIONS = dict(CLEAR, lighting_time='night')


def prepare(b, setup):
    offer(b, 'wc_cupped_rx')
    seat(b, 'oximeter', 'oximeter_base')


OPTIONS = dict(OPTIONS, robot_pose='door')
