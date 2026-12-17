"""Nursery service registration."""
from .cart import StockedCart as begin
from .cart import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'rby1a', 'setup': 'nursery_glider', 'nursery_service': 'D06-07', 'robot_pose': 'door'}
SETUP = {'outcomes': ['light', 'cart', 'wardrobe', 'packet'], 'hold': 0.5, 'open_wardrobe': True}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
