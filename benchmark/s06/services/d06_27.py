"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider', 'nursery_service': 'D06-27', 'robot_pose': 'door'}
SETUP = {'outcomes': [], 'hold': 0.5, 'land': {'rattle_bunny_body': 'play_mat_pad_'}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
