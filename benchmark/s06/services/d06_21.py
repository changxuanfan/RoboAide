"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider_rx"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider_rx', 'nursery_service': 'D06-21', 'robot_pose': 'room_center'}
SETUP = {'outcomes': ['warmer'], 'hold': 0.5, 'empty_warmer': True, 'land': {'cup_bamboo_body': 'hand'}, 'palm': 'cup_bamboo_body', 'place': {'cup_bamboo_body': [2.51, 0.68, 0.429]}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
