"""Check the entire switched banks, not a single fixture on each side."""

import math

from benchmark.services.equipment import released

from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.65)


def prepare(b, setup):
    # The request is to dim, not brighten, the already lit pendant.
    b.data.joint("shell_switch_panel_living_2_knob").qpos[0] = math.radians(240)


def rest_lighting(a, b):
    ready, bad = r.reading(a, b)
    east = all(b.obs(f"downlights_living_e_{n}.lit") for n in range(1, 5))
    west = any(b.obs(f"downlights_living_w_{n}.lit") for n in range(1, 5))
    return ready and not west and released(b, living=True), bad or not east


def begin(b, setup):
    return r.Monitor(b, rest_lighting)
