from .apartment import prepare as prepare

SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's03/console_tiffin_body': [6.522, 4.726, 0.852]}},
 'settle_s': 0.7,
 'keep_awake': ['s03/console_tissues_body', 's03/console_tiffin_body']}
