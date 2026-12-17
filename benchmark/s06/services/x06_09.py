"""Bring the calendar and return the instrument."""
from .apartment import prepare
from .apartment_x_stack import Calendar as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'deliver': {'s06/ear_thermometer_body': 's03/console_carcass',
             's03/console_calendar_body': 's06/cubby_bench_bench',
             's06/cart_diaper_2_body': 's06/changing_dresser_pad_c2_2'},
 'hold': 0.5,
 'near': [],
 'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's06/ear_thermometer_body': [8.854,
                                                    1.865,
                                                    0.707,
                                                    0.7071067811865476,
                                                    0.0,
                                                    0.7071067811865476,
                                                    0.0]}},
 'outcomes': [],
 'preserve': ['s06/cart_diaper_0_body', 's06/cart_diaper_1_body'],
 'settle_s': 0.7,
 'infant': True,
 'upright': ['s03/console_calendar_body'],
 'pad_items': ['s06/cart_diaper_2_body']}
