"""A lowering event on the winch with the original hangers still supported."""

import numpy as np

from benchmark.services.measure import local

from . import reading as r
from .s03_checks import assisted, clear
from .shared_slider import pinched as pinched
from .shared_slider import slider

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=1.3)
CARRIER = "crank_rack_carrier"
CRANK = "crank_rack_winch_crank"


def prepare(b, setup):
    r.dryer(b)
    b.data.joint("utility_basin_lever").qpos[0] = 0.0
    b.data.joint(CARRIER).qpos[0] -= 0.20
    b.data.joint(CRANK).qpos[0] -= 0.20 / 0.0079577
    for j in range(b.model.njnt):
        name = b.model.joint(j).name
        if name.startswith("laundry_") and name.endswith("hanger_free"):
            b.data.joint(j).qpos[2] += 0.20


def tidy(a, b):
    closed, bad = slider(a, b)
    travel = r.joint(b, CARRIER) - a.state["slide"]
    turns = r.joint(b, CRANK) - a.state["turn"]
    level = b.data.geom("crank_rack_carrier_prim0").xpos[2]
    # A carrier push can back-drive the coupling. Require crank-side interaction
    # and reject direct robot propulsion of the carrier while it moves.
    angle = r.joint(b, CRANK)
    if assisted(a, b, CRANK):
        a.state["driven"] += max(0.0, angle - a.state["previous_angle"])
    a.state["previous_angle"] = angle
    a.state["operated"] = a.state["driven"] >= 0.5 * turns and turns > 0
    if abs(b.data.joint(CARRIER).qvel[0]) > 0.001:
        bad |= assisted(a, b, CARRIER)
    bad |= any(not b.obs(k) for k in a.state["protected"])
    for hanger, origin in a.state["hangers"].items():
        offset = local(b, CARRIER, b.data.body(hanger).xpos)
        bad |= np.linalg.norm(offset - origin) > 0.025 or assisted(a, b, hanger)
    lowered = travel > 0.10 and turns > 0 and abs(travel - turns * 0.0079577) < 0.01
    ready = (
        a.state["operated"]
        and closed
        and lowered
        and abs(level - 1.47) < 0.08
        and abs(b.data.joint(CARRIER).qvel[0]) < 0.01
        and clear(a, b, CARRIER, CRANK)
    )
    return ready, bad


def begin(b, setup):
    occupied = [
        k for k, v in b.sim.observables().items() if k.startswith("hang_laundry") and k.endswith(".hanging") and v
    ]
    if len(occupied) != 5:
        raise ValueError("Missing original laundry")
    hangers = [k.removeprefix("hang_").removesuffix(".hanging") + "_hanger" for k in occupied]
    offsets = {k: local(b, CARRIER, b.data.body(k).xpos).tolist() for k in hangers}
    return r.Monitor(
        b,
        tidy,
        0.45,
        protected=occupied,
        hangers=offsets,
        operated=False,
        slide=r.joint(b, CARRIER),
        turn=r.joint(b, CRANK),
        driven=0.0,
        previous_angle=r.joint(b, CRANK),
    )
