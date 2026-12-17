"""Allow fine corrections while protecting the other bed sections."""
from .bed import Adjustment

SCENE_STATE = 'lying'


class Knee(Adjustment):
    knee = True


begin = Knee

OPTIONS = {'lite': False}

OPTIONS = dict(OPTIONS, robot_pose='room_center')
