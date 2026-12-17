"""Store nursery toys in two rooms."""
from .apartment import prepare
from .apartment_x_family import Tidy as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'deliver': {'s06/maraca_body': 's05/entry_bench_bench', 's06/rattle_bird_body': 's06/toy_chest_box'},
 'hold': 0.5,
 'near': [],
 'opening': {'doors': {'shell_door_s05_': 1.665, 'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's03/plant_sofa_end_body': [1.55, 4.95, 0.01235],
                       's03/pouf_body': [0.8, 4.35, 0.0061],
                       's05/floor_plant_body': [4.095, 1.835, 0.00075]}},
 'outcomes': [],
 'settle_s': 0.7,
 'keep_awake': ['s06/toy_chest_box']}
