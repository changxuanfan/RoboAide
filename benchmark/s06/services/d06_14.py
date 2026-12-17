"""Nursery service registration."""
from .bedside import Bedside as begin
from .bedside import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_standing"
OPTIONS = {'robot': 'g1', 'setup': 'nursery_standing', 'nursery_service': 'D06-14', 'robot_pose': 'door'}
SETUP = {'outcomes': ['chair', 'moon', 'floor'], 'hold': 0.5, 'clear_chair': True}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
