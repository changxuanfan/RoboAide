from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA, robot_pose="s01_door")
SETUP = dict(settle_s=0.8)


def begin(b, setup):
    return r.Monitor(b, r.monitor, .5)
