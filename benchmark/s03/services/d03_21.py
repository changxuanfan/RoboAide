"""Both brakes before adjusting; physical release and one-notch rise on each side."""

import numpy as np

from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.65)
REAR = "rollator_four_wheel_rear"


def secured(a, b):
    state = a.state
    ready, bad = r.walker(a, b)
    parked = b.obs("rollator.parked") and b.obs("rollator.parked_l") and b.obs("rollator.parked_r")
    xy = b.data.body(REAR).xpos[:2]
    for side in "lr":
        level = b.obs(f"rollator_handle_{side}.height_idx")
        engaged = b.obs(f"rollator_handle_{side}.pin_engaged")
        if not engaged or level != state[side]:
            if not state["adjusted"]:
                bad |= not state["parked"]
            state["adjusted"] = True
        ready &= engaged and level == state[side] + 1
    if state["adjusted"]:
        bad |= not parked or np.linalg.norm(xy - np.asarray(state["park_xy"])) > 0.01
    elif not state["parked"]:
        state["park_xy"] = xy.copy().tolist()
    state["parked"] = parked
    return ready and state["adjusted"] and not b.robot_state()["holding"], bad


def begin(b, setup):
    levels = {s: b.obs(f"rollator_handle_{s}.height_idx") for s in "lr"}
    return r.Monitor(b, secured, 0.4, adjusted=False, parked=b.obs("rollator.parked"),
                     park_xy=b.data.body(REAR).xpos[:2].copy().tolist(), **levels)
