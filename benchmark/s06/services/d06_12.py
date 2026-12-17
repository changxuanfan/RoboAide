"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_glider', 'nursery_service': 'D06-12', 'robot_pose': 'room_center'}
SETUP = {'outcomes': ['pump_off', 'wipes_off', 'packet_off'], 'hold': 0.5, 'land': {}, 'place': {}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
