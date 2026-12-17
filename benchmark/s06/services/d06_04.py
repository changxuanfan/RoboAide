"""Nursery service registration."""
from .cold import ColdStation as begin
from .cold import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider', 'nursery_service': 'D06-04', 'robot_pose': 'door'}
SETUP = {'outcomes': ['warmer', 'drawer', 'steriliser'], 'hold': 0.5, 'empty_warmer': True, 'water': {'steriliser_reservoir': 0.09}, 'land': {'bottle_spare_a_body': 'bottle_warmer_housing'}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
