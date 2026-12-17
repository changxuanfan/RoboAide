"""Check support paths as well as boundaries of the detached walker basket."""

import mujoco as mj
import numpy as np

from . import reading as r
from .device_clear import clear_g1
from .s03_checks import box, disturbed, lost, mark, stationary, unsupported

SCENE_STATE = "empty"
OPTIONS = dict(resident=r.SOFA)
SETUP = dict(settle_s=0.92)
BASKET = "rollator_basket_hooked_basket"
BENCH = "entry_bench_bench"
KEYS = "foyer_keys_keys"
TAGGED = ("key_tagged_mailbox_key", "key_tagged_door_spare_key")
PURSE = "bench_purse_body"
TISSUE = "console_tissues_body"
TIN = "console_tiffin_body"
CASE = "console_drawer_glasses_base"
CARGO = (KEYS, PURSE, TISSUE)


def prepare(b, setup):
    r.place(b, BASKET, [7.796, 1.678, 0.453])


def hull(a, b, item):
    """Transform convex collision vertices, not inflated, rotated broad-phase boxes."""
    m, d = b.model, b.data
    key = ("mesh_vertices", item)
    if key not in a.masks:
        solid = (m.geom_contype != 0) | (m.geom_conaffinity != 0)
        ids = np.flatnonzero(a.group(b, item)[m.geom_bodyid] & solid)
        if not len(ids) or not (m.geom_type[ids] == int(mj.mjtGeom.mjGEOM_MESH)).all():
            return box(a, b, item, BASKET)
        meshes = []
        for geom in ids:
            mesh = m.geom_dataid[geom]
            start, count = m.mesh_vertadr[mesh], m.mesh_vertnum[mesh]
            meshes.append((geom, m.mesh_vert[start : start + count]))
        a.masks[key] = meshes
    frame = d.body(BASKET)
    points = np.vstack([vertices @ d.geom_xmat[i].reshape(3, 3).T + d.geom_xpos[i] for i, vertices in a.masks[key]])
    local = (points - frame.xpos) @ frame.xmat.reshape(3, 3)
    return local.min(axis=0), local.max(axis=0)


def contents(a, b):
    for k in CARGO:
        lower, upper = hull(a, b, k)
        if not stationary(b, k, 0.022) or lower[2] < -0.003 or upper[2] > 0.171:
            return False
        if np.any(np.maximum(abs(lower[:2]), abs(upper[:2])) > [0.176, 0.073]):
            return False
    # Count a load path through already-supported items, not a cycle of
    # mutual contacts with no support from the basket.
    supported = [BASKET]
    left = set(CARGO)
    while left:
        new = sorted(k for k in left if sum(a.fraction(b, k, target) for target in supported) >= 0.8)
        if not new:
            return False
        supported.extend(new)
        left.difference_update(new)
    return True


def pack(a, b):
    bad = (
        r.joint(b, "console_drawer_glasses_lid") > 0.08
        or disturbed(b, a.state["keys"], 0.005)
        or any(lost(b, k, 0.25) for k in (*CARGO, CASE, TIN, BASKET))
    )
    for item, origin in ((TIN, "console_carcass"), (CASE, "console_drawer")):
        bad |= unsupported(a, b, item, origin, BENCH) or r.upright(b, item) < 0.7
    for item, origin in ((KEYS, "key_tray_tray"), (TISSUE, "console_carcass")):
        others = tuple(k for k in CARGO if k != item)
        bad |= unsupported(a, b, item, origin, BASKET, *others)
    ready = (
        r.joint(b, "console_drawer") < 0.01
        and r.upright(b, TIN) > 0.93
        and all(b.data.body(k).xipos[2] > 0.45 and a.resting(b, k, BENCH) for k in (CASE, TIN, BASKET))
        and clear_g1(b)
        and contents(a, b)
    )
    return ready, bad


def begin(b, setup):
    return r.Monitor(b, pack, 0.45, keys=mark(b, TAGGED))
