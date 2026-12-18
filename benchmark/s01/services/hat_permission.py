from .comfort import INITIAL as BASE

SCENE_STATE = 'semi'
OPTIONS = dict(lite=False, overbed_table_setup='breakfast_on_cabinet', lighting_time='night', robot_pose='aisle_north')
INITIAL = dict(BASE, worn_hat='beanie')
SETUP = {'settle_s': .45}
