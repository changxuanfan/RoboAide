"""Nursery service registration."""
from .cold import prepare
from .teether import StoredRing as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider_rx"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider_rx', 'nursery_service': 'D06-15', 'robot_pose': 'room_center'}
SETUP = {'outcomes': ['restore'], 'hold': 0.5, 'land': {'teether_ring_body': 'hand'}, 'palm': 'teether_ring_body', 'place': {}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
