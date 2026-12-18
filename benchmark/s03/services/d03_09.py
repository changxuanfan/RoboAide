from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.8)


def prepare(b, setup):
    b.data.joint("living_fan_heater_mode").qpos[0] = 0.874
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51
