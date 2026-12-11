"""Code shared by the benchmark's scenes: the home's plan and S01's wheelchair in the other rooms."""
import json
import os

import mujoco

from roboaide import paths

HOME = os.path.join(paths.ROOT, "benchmark", "home", "data", "home.json")       # room origins, openings and shell of the whole home


def load_home():
    with open(HOME, encoding="utf-8") as f:
        return json.load(f)


ROLLING = ("wheelchair_wheel_l_prim0", "wheelchair_wheel_r_prim0")


def wheel_rolling(model, floors):
    """S01's wheelchair placed in another room (as benchmark/s01/room.py and the whole home's build.rolling_floors do): the rear tyres' solid
    cylinders collide with the floor only (contype 16 / conaffinity 4; the room's floor boxes take conaffinity bit 16), everything else
    touches the tyre, push-rim and spoke pieces. Without it the brake pad presses on the solid cylinder and settles at 11.9 mm
    instead of S01's 10.8 mm (WC_LOCK 10.85): HOME's brake guard then warns of a stale snapshot. Returns (tyres, floors) changed."""
    nt = nf = 0
    for g in range(model.ngeom):
        name = model.geom(g).name
        if name in ROLLING:
            model.geom_contype[g], model.geom_conaffinity[g] = 16, 4
            nt += 1
        elif name in floors and model.geom_type[g] in (mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_PLANE) and model.geom_conaffinity[g] & 1:
            model.geom_conaffinity[g] |= 16
            nf += 1
    return nt, nf
