"""Set up the calendar and family photo."""
from .apartment import prepare
from .apartment_x_family import Display as begin

__all__ = ["begin", "prepare"]
SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'deliver': {'s03/console_calendar_body': 's06/cubby_bench_bench',
             's06/hairbrush_baby_body': 's06/ottoman_top',
             's06/shelf_photo_frame': 's06/cubby_bench_bench'},
 'hold': 0.5,
 'near': ['s06/hairbrush_baby_body'],
 'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's06/hairbrush_baby_body': [8.52, -0.734, 0.486]}},
 'outcomes': [],
 'preserve': ['s06/bench_tower_0_body',
              's06/bench_planter_body',
              's06/bench_tower_1_body',
              's06/bench_tower_2_body'],
 'settle_s': 0.7,
 'upright': ['s06/shelf_photo_frame', 's03/console_calendar_body']}
