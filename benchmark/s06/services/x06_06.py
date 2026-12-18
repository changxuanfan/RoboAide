from .apartment import prepare as prepare

SCENE_STATE = "x06_mother"
OPTIONS = {}
EPISODES = 1
INITIAL = {}
CASE = "s03/f_glasses_case_0_body"
SETUP = {'opening': {'doors': {'shell_door_s06_': 1.665},
             'stage': {'s02/plant_e_body': [6.64, 1.962, 0.0003],
                       CASE: [7.28, 4.54, 0.453, 1.0, 0.0, 0.0, 0.0]}},
 'keep_awake': ['s06/floor_lamp_lamp',
                's06/side_table_lamp_body',
                's06/night_light_body',
                CASE],
 'settle_s': 0.7}
