from .apartment import prepare as prepare

SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's06/hairbrush_baby_body': [8.52, -0.734, 0.486]}},
 'settle_s': 0.7,
 'keep_awake': ['s03/console_calendar_body',
                's06/hairbrush_baby_body',
                's06/shelf_photo_frame',
                's06/bench_tower_0_body',
                's06/bench_planter_body',
                's06/bench_tower_1_body',
                's06/bench_tower_2_body']}
