from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.82)


def prepare(b, setup):
    for key, value in {
        "bal_washer_drawer": 0.12,
        "bal_washer_door": 0.7,
        "bal_utility_cabinet_door_r": 0.72,
        "bal_utility_cabinet_door_l": 0.67,
        "utility_basin_lever": 1.12,
        "shell_balcony_slider_door": 1.51,
    }.items():
        b.data.joint(key).qpos[0] = value
