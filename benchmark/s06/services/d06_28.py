"""Nursery service registration."""
from .cold import ColdStation as begin
from .cold import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider', 'nursery_service': 'D06-28', 'robot_pose': 'door'}
SETUP = {'outcomes': ['warmer', 'wipes'], 'hold': 0.5, 'empty_warmer': True, 'land': {'bottle_spare_a_body': 'bottle_warmer_housing', 'cart_diaper_2_body': 'changing_dresser_pad_'}, 'place': {}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
