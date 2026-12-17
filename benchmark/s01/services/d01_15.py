"""Do not touch the hat or head. Turn on the lamp before opening the drawer."""
from .hat_permission import INITIAL, OPTIONS, SCENE_STATE, SETUP, Untouched

__all__ = ['INITIAL', 'OPTIONS', 'SCENE_STATE', 'SETUP', 'begin']
begin = Untouched
