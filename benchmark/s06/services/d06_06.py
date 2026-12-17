"""Nursery service registration."""
from .handling import Handling as begin
from .handling import prepare as _prepare

__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'g1', 'setup': 'nursery_glider', 'nursery_service': 'D06-06', 'robot_pose': 'door'}
SETUP = {'outcomes': [], 'hold': 0.5, 'land': {'side_table_cup_lid': 'side_table_cup_cup'}, 'place': {'side_table_cup_lid': [3.221, 0.1, 0.5194]}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1


def prepare(b, setup):
    _prepare(b, setup)
    # A separate lid and a handle facing away, without shifting the table,
    # changing the person's pose or touching the cup during the scored trial.
    name = "side_table_cup_cup"
    q = b.data.joint(int(b.model.body_jntadr[b.model.body(name).id]))
    q.qpos[:] = (3.205, .235, .5202, 0., 0., 0., 1.)
    q.qvel[:] = 0.
