"""Bring dry tissues and set out two changing supplies."""
from .apartment import prepare
from .apartment_x import Mother as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'deliver': {'s03/console_tissues_body': 's06/ottoman_top',
             's06/cart_cream_jar_body': 's06/changing_dresser_pad_c2_2',
             's06/cart_diaper_2_body': 's06/changing_dresser_pad_c2_2'},
 'hold': 0.5,
 'near': ['s03/console_tissues_body'],
 'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003]}},
 'outcomes': [],
 'settle_s': 0.7,
 'preserve': ['s06/cart_diaper_0_body', 's06/cart_diaper_1_body'],
 'upright': ['s06/cart_cream_jar_body']}
