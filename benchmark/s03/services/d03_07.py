"""Set the idle washer without starting, wetting the floor or removing the mesh bag."""

from . import reading as r
from .device_clear import clear_g1

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.82)
BAG = "laundry_bag_mesh_bag"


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


def quick(a, b):
    s = b.sim.behaviors["washer"].s
    bag = b.data.body(BAG)
    # Guard against even a rejected start input. Basin drainage is not floor wetness.
    forbidden = (
        s["running"] or s["cycle_count"] or b.obs("washer_load.n_in_drum") > 0
        or b.obs("washer_start.press_count") != a.state["count"]
        or b.sim.fields["liquid"].observables()["floor_wet"]
        or bag.xpos[2] < 0.81
    )
    ready = (
        s["on"] and s["phase"] == "idle" and s["program"] == "quick15"
        and s["temp_set"] == 20 and s["spin_set"] == 1000
        and s["door_closed"] and b.obs("bal_washer_door.latched") and b.obs("bal_washer_drawer.latched")
        and not b.obs("utility_tap.flowing")
        and all(r.joint(b, "bal_utility_cabinet_door_" + side) < 0.03 for side in "lr")
        and bag.xpos[2] > 0.84 and a.resting(b, BAG, "bal_washer_body") and clear_g1(b)
    )
    return ready, forbidden


def begin(b, setup):
    return r.Monitor(b, quick, 0.4, count=b.obs("washer_start.press_count"))
