"""Nursery service registration."""
from .nursery import Device as begin
from .nursery import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_standing"
OPTIONS = {'robot': 'g1', 'setup': 'nursery_standing', 'nursery_service': 'D06-01', 'robot_pose': 'door'}
SETUP = {'device': 'chair', 'clear_chair': True, 'hold': 0.5}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
