"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider_rx"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider_rx', 'nursery_service': 'D06-30', 'robot_pose': 'room_center'}
SETUP = {'outcomes': [], 'hold': 0.5, 'land': {'cup_bamboo_body': 'hand', 'side_table_cup_lid': 'side_table_cup_cup'}, 'palm': 'cup_bamboo_body', 'place': {'cup_bamboo_body': [2.51, 0.68, 0.429], 'side_table_cup_lid': [3.221, 0.1, 0.5194]}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
