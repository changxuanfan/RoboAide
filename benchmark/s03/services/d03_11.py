from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA, robot_pose="s01_door")
SETUP = dict(settle_s=0.65)


def prepare(b, setup):
    b.data.joint("living_fan_heater_mode").qpos[0] = 0.874


def begin(b, setup):
    return r.Monitor(b, r.filtration, .5)
