"""One protected breakfast outcome with a passive, supported hand."""
from .meal_history import INITIAL, OPTIONS, SCENE_STATE, SETUP, WithFruit, prepare

__all__ = ['INITIAL', 'OPTIONS', 'SCENE_STATE', 'SETUP', 'prepare', 'begin']
begin = WithFruit
