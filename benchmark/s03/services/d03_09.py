"""Use the actual tower receiver and moving vane, never the remote display alone."""

import math

from benchmark.services.equipment import released

from . import reading as r

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.8)


def prepare(b, setup):
    b.data.joint("living_fan_heater_mode").qpos[0] = 0.874
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51


def comfort(a, b):
    seated, off, _, bad = r._floor_unit(b)
    tower = b.sim.behaviors["living_ac_tower_ac"].s
    command = tower["on"] and tower["mode"] == "heat" and tower["setpoint_c"] == 24 and tower["swing"]
    angle = r.joint(b, "living_ac_tower_vane")
    if not command:
        a.state.pop("start", None)
        a.state["swept"] = False
    else:
        start = a.state.setdefault("start", angle)
        if abs(angle - start) > math.radians(3):
            a.state["swept"] = True
    ready = (
        off and r.joint(b, "shell_balcony_slider_door") < 0.01 and command
        and tower["louvre_frac"] > 0.2 and angle > math.radians(5) and a.state["swept"]
        and released(b, living=True)
    )
    return ready, bad or not seated


def begin(b, setup):
    return r.Monitor(b, comfort, 0.25, swept=False)
