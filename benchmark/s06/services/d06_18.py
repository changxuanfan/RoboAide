"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider_rx"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider_rx', 'nursery_service': 'D06-18', 'robot_pose': 'room_center'}
SETUP = {'outcomes': [], 'hold': 0.5, 'land': {'rattle_bunny_body': 'play_mat_pad_', 'rattle_bird_body': 'hand'}, 'palm': 'rattle_bird_body'}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
