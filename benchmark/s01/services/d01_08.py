SCENE_STATE = 'semi'
OPTIONS = {'lite': False, 'robot_pose': 'aisle_north'}


def prepare(b, setup):
    b.sim.behaviors['call'].reserve_test_line(('panel', 'pull'), 'panel')
