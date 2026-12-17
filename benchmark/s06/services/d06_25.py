"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'g1', 'setup': 'nursery_glider', 'nursery_service': 'D06-25', 'robot_pose': 'door'}
SETUP = {'outcomes': ['cart', 'wardrobe', 'drawer'], 'hold': 0.5, 'open_wardrobe': True, 'land': {'clean_laundry_basket_body': 'world__cell0'}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
