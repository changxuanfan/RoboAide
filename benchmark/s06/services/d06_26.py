"""Nursery service registration."""
from .. import pacifier
from .bedside import Bedside as begin
from .bedside import prepare as base_prepare


def prepare(b, setup):
    base_prepare(b, setup)
    if getattr(b, 'family_key', None) == 'D06-26':
        # Reserve the true arm side for laundry. Leave the loaded blanket bin
        # behind the chair and place the existing off-chair cushion by the dresser.
        import mujoco
        pacifier.stage(b.model, b.data, 'nursing_pillow_body', (2.08, 2.71, .002))
        mujoco.mj_forward(b.model, b.data)


__all__ = ["begin", "prepare"]
SCENE_STATE = "nursery_standing"
OPTIONS = {'robot': 'g1', 'setup': 'nursery_standing', 'nursery_service': 'D06-26', 'robot_pose': 'door'}
SETUP = {'outcomes': ['chair'], 'hold': 0.5, 'clear_chair': True, 'land': {'clean_laundry_basket_body': 'world__cell0'}, 'place': {}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
