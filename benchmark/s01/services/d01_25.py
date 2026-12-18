from .care import place

SCENE_STATE = 'armchair'
SETUP = {'settle_s': .45}


def prepare(b, setup):
    place(b, 'paper_ball0', [1.17, -1.32, .032])


OPTIONS = {'lite': False}
OPTIONS = dict(OPTIONS, robot_pose='room_center')
