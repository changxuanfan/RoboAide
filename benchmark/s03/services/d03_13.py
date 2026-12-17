"""Test flowing water only with both articles entirely outside the basin."""

import math

import numpy as np

from . import reading as r
from .device_clear import clear_g1

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.65)
BOTTLE, SPONGE, BAG = "basin_spray_body", "basin_sponge_body", "laundry_bag_mesh_bag"
WASHER = "bal_washer_body"
# Rounded outward from the fixed task assets. Include the full vertical column
# above the basin, not just the point at the incoming stream.
HALF = {BOTTLE: (0.024, 0.059, 0.145), SPONGE: (0.036, 0.051, 0.018)}


def prepare(b, setup):
    b.data.joint("shell_balcony_slider_door").qpos[0] = 1.51


def outside(d, key):
    body = d.body(key)
    rot = body.xmat.reshape(3, 3)
    center = body.xpos + rot[:, 2] * HALF[key][2]
    extent = abs(rot) @ np.asarray(HALF[key])
    left, front, _ = center - extent
    right, rear, _ = center + extent
    return right < 0.80 or left > 1.20 or rear < 4.31 or front > 4.80


def test_flow(a, b):
    d = b.data
    running = b.sim.behaviors["utility_tap"].s["flowing"]
    clear = outside(d, BOTTLE) and outside(d, SPONGE)
    if r.held(a.state, "steady", running and clear, b.t, 1.0):
        a.state["tested"] = True
    ready = (
        a.state.get("tested", False)
        and not running
        and r.upright(b, BOTTLE) > 0.95
        and all(d.body(k).xpos[2] > 0.84 and a.resting(b, k, WASHER) for k in (BOTTLE, SPONGE, BAG))
        and clear_g1(b)
    )
    invalid = (
        r.upright(b, BOTTLE) < math.cos(math.radians(20))
        or (running and not clear)
        or d.body(BAG).xpos[2] < 0.81
        or b.sim.fields["liquid"].observables()["floor_wet"]
    )
    return ready, invalid


def begin(b, setup):
    return r.Monitor(b, test_flow, 0.4)
