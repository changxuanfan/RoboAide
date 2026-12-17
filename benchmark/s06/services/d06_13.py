"""Nursery service registration."""
from .nursery import Device as begin
from .nursery import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'g1', 'setup': 'nursery_glider', 'nursery_service': 'D06-13', 'robot_pose': 'door'}
SETUP = {'device': 'pail', 'hold': 0.5}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
