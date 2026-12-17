"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider_rx"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_glider_rx', 'nursery_service': 'D06-19', 'robot_pose': 'door'}
SETUP = {'outcomes': [], 'hold': 0.5, 'land': {'teether_ring_body': 'hand'}, 'palm': 'teether_ring_body', 'place': {'teether_ring_body': [2.535, 0.886, 0.429]}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
