"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider_rx"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider_rx', 'nursery_service': 'D06-20', 'robot_pose': 'door'}
SETUP = {'outcomes': ['toy_shut'], 'hold': 0.5, 'open_wardrobe': True, 'land': {'rattle_bird_body': 'hand', 'maraca_body': 'toy_chest_box'}, 'palm': 'rattle_bird_body'}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
