"""Take away the bird rattle and bring dry tissues."""
from .apartment import prepare
from .apartment_x_family import Quiet as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'deliver': {'s03/console_tissues_body': 's06/ottoman_top', 's06/rattle_bird_body': 's03/entry_bench_bench'},
 'hold': 0.5,
 'near': ['s03/console_tissues_body'],
 'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003]}},
 'outcomes': [],
 'settle_s': 0.7}
