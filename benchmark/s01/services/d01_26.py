from .care import offer
from .comfort import INITIAL as INITIAL
from .comfort import OPTIONS as OPTIONS
from .trolley import SETUP as SETUP

SCENE_STATE = 'wheelchair'


def prepare(b, setup):
    offer(b, 'wc_armrest_rx')
