"""Nursery service registration."""
from .routine import Routine as begin
from .routine import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider', 'nursery_service': 'D06-05', 'robot_pose': 'door'}
SETUP = {'outcomes': ['mist', 'cool', 'shade'], 'hold': 0.5, 'water': {'humidifier_tank': 2.0}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
