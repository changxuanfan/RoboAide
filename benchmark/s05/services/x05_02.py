"""Park the rescue vehicles."""
from .apartment_x_child import Child as begin
from .cross import prepare

SCENE_STATE = 'x05'
PERSONA = 'child'
SETUP = {'settle_s': .7}
EPISODES = 1
__all__ = ['begin', 'prepare']
