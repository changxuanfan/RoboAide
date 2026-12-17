"""Keep the wider case in the original drawer frame throughout the task."""

import numpy as np

from benchmark.services.measure import local
from roboaide.physics import contacts

from . import reading as r
from .device_clear import clear_g1
from .s03_checks import lost, unsupported
from .shared_slider import pinched

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.LAP)
SETUP = dict(settle_s=1.1)
DRAWER = "console_drawer"
FIXED = "console_drawer_glasses_base"
CASES = ("f_glasses_case_0_body", "f_glasses_case_0x_body")


def relative(b):
    return local(b, DRAWER, b.data.body(FIXED).xpos)


def pair(a, b):
    disturbed = (
        np.linalg.norm(relative(b) - a.state["start"]) > 0.012 or r.joint(b, "console_drawer_glasses_lid") > 0.08
    )
    gap = np.linalg.norm(b.data.body(CASES[0]).xpos[:2] - b.data.body(CASES[1]).xpos[:2])
    ready = (
        r.joint(b, DRAWER) < 0.01
        and gap < 0.18
        and all(b.data.body(k).xpos[2] > 0.43 and a.resting(b, k, "entry_bench_bench") for k in CASES)
        and clear_g1(b)
    )
    fall = any(lost(b, k, 0.41) or r.upright(b, k) < 0.7 for k in CASES)
    # No closing stroke with a fetched case still bearing on the drawer.
    closing = b.data.joint(DRAWER).qvel[0] < -0.02
    blocked = closing and any(a.fraction(b, k, DRAWER) > 0.10 for k in CASES)
    if closing:
        m, d = b.model, b.data
        blocked |= pinched(
            contacts.table(m, d), m.body(DRAWER).id, m.body("console_carcass").id, d.xaxis[m.joint(DRAWER).id]
        )
    for item in CASES:
        # A free fall must not become a success when the case happens to land on the bench.
        fall |= unsupported(a, b, item, DRAWER, "entry_bench_bench")
    rotation = abs(b.data.body(FIXED).xquat @ a.state["orientation"])
    return ready, disturbed or fall or blocked or rotation < 0.998


def begin(b, setup):
    return r.Monitor(b, pair, 0.4, start=relative(b).tolist(), orientation=b.data.body(FIXED).xquat.tolist())
