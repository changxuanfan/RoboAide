from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.65)


def prepare(b, setup):
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51
