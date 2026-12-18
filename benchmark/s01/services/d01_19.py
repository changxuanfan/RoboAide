from .comfort import INITIAL as DEFAULT_INITIAL
from .comfort import OPTIONS as DEFAULT_OPTIONS

INITIAL = dict(DEFAULT_INITIAL, behaviours={'tv': {'on': False, 'image': 'off', '_dirty': True}})
OPTIONS = dict(DEFAULT_OPTIONS, robot_pose='room_center')
SCENE_STATE = 'lying'
