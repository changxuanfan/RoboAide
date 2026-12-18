from .apartment import prepare as prepare

SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
SETUP = {'opening': {'doors': {'shell_door_s06_': 1.665},
             'opening': {},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       's06/ear_thermometer_body': [8.854,
                                                    1.865,
                                                    0.707,
                                                    0.7071067811865476,
                                                    0.0,
                                                    0.7071067811865476,
                                                    0.0]}},
 'settle_s': 0.7,
 'keep_awake': ['s06/ear_thermometer_body',
                's03/console_purse_body',
                's06/cart_diaper_2_body',
                's06/cart_diaper_0_body',
                's06/cart_diaper_1_body']}
