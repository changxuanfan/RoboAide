from .handling import prepare as prepare

SCENE_STATE = "nursery_glider"
OPTIONS = {'robot': 'tiago_dual', 'setup': 'nursery_glider', 'nursery_service': 'D06-04', 'robot_pose': 'door'}
SETUP = {'empty_warmer': True, 'water': {'steriliser_reservoir': 0.09}}
INITIAL = {"time_of_day": "10:00"}
EPISODES = 1
