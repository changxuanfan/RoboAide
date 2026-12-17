"""The resident permits gentle removal of this particular hat only."""
from .hat_permission import INITIAL, OPTIONS, SCENE_STATE, SETUP, Remove

__all__ = ['INITIAL', 'OPTIONS', 'SCENE_STATE', 'SETUP', 'begin']
begin = Remove
