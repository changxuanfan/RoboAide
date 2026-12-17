"""Retain the original single case request. Check two physical latch chains."""

import math

import numpy as np

from benchmark.services.measure import local
from roboaide.physics import contacts

from . import reading as r
from .s03_checks import clear, stationary

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.COFFEE, robot_pose="s01_door")
SETUP = dict(settle_s=1.2)
BASE = "mahjong_case_leather_base"
TRAY = "mahjong_tray_tray"


def prepare(b, setup):
    for item in (BASE, TRAY, r.RED, r.GREEN):
        b.data.joint(item + "_free").qpos[:3] += [-0.20, 0.925, -0.298]


def catches(a, b):
    table = contacts.table(b.model, b.data)
    for side, seat in (("l", 7), ("r", 9)):
        prefix = "mahjong_case_leather_latch_" + side
        if abs(r.joint(b, prefix + "_lever")) >= math.radians(5):
            return False
        # On this fixed asset 7/9 are the left/right keeper seats on the
        # lid. A side brush against either lip or the lid panel is insufficient.
        tip = a.group(b, prefix + "_tip")
        lid = a.group(b, "mahjong_case_leather_lid")
        keeper = b.model.geom(f"mahjong_case_leather_lid_prim{seat}").id
        rows = table.rows_between(tip, lid)
        if not any(table.active[i] and keeper in table.geom[i] and table.force(i)[0] > 0 for i in rows):
            return False
    return True


def show(a, b):
    m = b.sim.behaviors["mahjong"].s
    d = b.data
    middle = d.body(r.TABLE).xpos[0]
    if r.joint(b, "mahjong_case_leather_lid") > math.radians(8):
        a.state["opened"] = True
    inside = local(b, BASE, d.body(TRAY).xpos)
    seated = (
        np.max(abs(inside[:2])) <= 0.012
        and 0.002 < inside[2] < 0.025
        and r.upright(b, TRAY) > 0.95
        and a.resting(b, TRAY, BASE)
    )
    done = (
        a.state["opened"]
        and m["latched"]
        and m["lid_closed"]
        and catches(a, b)
        and seated
        and d.body(r.RED).xpos[0] > middle + 0.18
        and d.body(r.GREEN).xpos[0] < middle - 0.18
        and all(
            d.body(k).xpos[2] > 0.38 and r.upright(b, k) > 0.93 and a.resting(b, k, r.TABLE) for k in (r.RED, r.GREEN)
        )
        and stationary(b, BASE)
        and clear(a, b, r.RED, r.GREEN, TRAY, BASE)
    )
    return done, False


def begin(b, setup):
    return r.Monitor(b, show, 0.45, opened=False)
