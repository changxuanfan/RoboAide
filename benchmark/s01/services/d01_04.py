"""Credit any control that actually mutes the named television."""
from .bed import Adjustment

SCENE_STATE = 'semi'
INITIAL = {'behaviours': {'tv': {'on': True, 'muted': False, 'volume': 12}}}
begin = Adjustment

OPTIONS = {'lite': False}

OPTIONS = dict(OPTIONS, robot_pose='room_center')
