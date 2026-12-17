"""Bring my lunch box and dry tissues."""
from .apartment import prepare
from .apartment_x import Mother as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'deliver': {'s03/console_tissues_body': 's06/ottoman_top', 's03/console_tiffin_body': 's06/cubby_bench_bench'},
 'hold': 0.5,
 'near': ['s03/console_tissues_body'],
 'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's03/console_tiffin_body': [6.522, 4.726, 0.852]}},
 'outcomes': [],
 'settle_s': 0.7,
 'upright': ['s03/console_tiffin_body']}
