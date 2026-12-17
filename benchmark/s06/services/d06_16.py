"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare as _prepare


def prepare(b, setup):
    _prepare(b, setup)
    if getattr(b, 'family_key', None) == 'D06-16':
        arm = b.data.joint('changing_sconce_arm')
        arm.qpos[0] = .74
        arm.qvel[0] = 0.


__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_glider', 'nursery_service': 'D06-16', 'robot_pose': 'door'}
SETUP = {'outcomes': ['light', 'wardrobe'], 'hold': 0.5}
INITIAL = {"time_of_day": "10:00", "switches": {"changing_sconce_rocker": "off"}}
EPISODES = 1
