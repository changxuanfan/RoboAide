import math

from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.65)


def prepare(b, setup):
    # The request is to dim, not brighten, the already lit pendant.
    b.data.joint("shell_switch_panel_living_2_knob").qpos[0] = math.radians(240)
