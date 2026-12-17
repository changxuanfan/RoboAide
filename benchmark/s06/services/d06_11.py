"""Nursery service registration."""
from .routine import Routine as begin
from .routine import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_glider', 'nursery_service': 'D06-11', 'robot_pose': 'door'}
SETUP = {'outcomes': ['nappy', 'pump', 'light', 'wardrobe'], 'hold': 0.5, 'cart_clear': True, 'open_wardrobe': True}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
