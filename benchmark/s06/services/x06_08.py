"""Swap the bench brush for the top diaper."""
from .apartment import prepare
from .apartment_x_stack import Brush as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'deliver': {'s06/ear_thermometer_body': 's03/console_carcass',
             's06/hairbrush_baby_body': 's06/ottoman_top',
             's06/cart_diaper_2_body': 's03/entry_bench_bench'},
 'hold': 0.5,
 'near': ['s06/hairbrush_baby_body'],
 'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's06/ear_thermometer_body': [8.854,
                                                    1.865,
                                                    0.707,
                                                    0.7071067811865476,
                                                    0.0,
                                                    0.7071067811865476,
                                                    0.0],
                       's06/hairbrush_baby_body': [7.28, 4.54, 0.453]}},
 'outcomes': [],
 'preserve': ['s06/cart_diaper_0_body', 's06/cart_diaper_1_body'],
 'settle_s': 0.7,
 'infant': True}
