"""Nursery service registration."""
from .routine import Routine as begin
from .routine import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'g1', 'setup': 'nursery_glider', 'nursery_service': 'D06-17', 'robot_pose': 'door'}
SETUP = {'outcomes': ['casements', 'shade', 'floor'], 'hold': 0.5}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
