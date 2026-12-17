"""Verify requested empty surfaces and closed child-room storage."""

import mujoco
import numpy as np

from benchmark.services.measure import load, mask
from roboaide.physics import contacts

STORAGE = (
    "desk_drawer_left",
    "desk_drawer_right",
    "bed_drawer_0",
    "bed_drawer_1",
    "bedside_drawer",
    "wardrobe_door_a",
    "wardrobe_door_b",
    "wardrobe_drawer",
    "aquarium_cabinet_door_l",
    "aquarium_cabinet_door_r",
    "window_seat_bin_0",
    "window_seat_bin_1",
    "window_seat_bin_2",
)


def storage_open(o, bedside_allowed=False):
    # The craft drawer reports closed and millimetres, unlike the other latches.
    return not o["s05/craft_cabinet_lock.closed"] or any(
        o[f"s05/{name}.open"] for name in STORAGE if not (bedside_allowed and name == "bedside_drawer")
    )


def clear_surface(b, name, cache):
    """Check whether a free item is actually supported, allowing mere brushes."""
    m = b.model
    t = contacts.table(m, b.data)
    if name not in cache:
        cache[name] = mask(m, name, subtree=True)
    surface = cache[name]
    rows = t.body[t.active]
    adjacent = rows[surface[rows].any(axis=1)]
    if not len(adjacent):
        return True
    for root in np.unique(m.body_rootid[adjacent[~surface[adjacent]]]):
        j = m.body_jntadr[root]
        if j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        # Match the service's existing 80% weight convention for supported objects.
        cargo = m.body_rootid == root
        if load(b, cargo, surface) >= 0.8 * m.body_subtreemass[root] * -m.opt.gravity[2]:
            return False
    return True
