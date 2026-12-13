"""The old person's small test scenes: one of his published openings (roboaide/resident/resident_in_home.py) rebuilt as a room with S01's
wheelchair asset and the furniture the opening names, for the resident tests.

    opening_scene(opening, rec=None, extra_world="")      a published opening rebuilt as a room

A room that puts the old person in his wheelchair: place S01's `wheelchair` asset (prefix "wheelchair", raw, with its meta equalities) and
`wheelchair_cushion` (prefix "wheelchair_cushion"), build, call benchmark.s01.room.set_wheelchair(model, data, "parked") (brakes on)
and then roboaide.resident.resident_in_home.apply_old_person_opening(h, "old_person/<opening>") and old_person_body(model, data, h).
"""

import mujoco
import numpy as np

from roboaide.resident import household_poses
from roboaide.resident.resident_in_home import (
    OPENINGS,
    TABLES,
    apply_old_person_opening,
    coffee_xml,
    dining_xml,
    load_openings,
    make_old_person,
    old_person_body,
    sofa3_xml,
)


def scene(opening, furniture_at=None, prefix="p_", extra_world=""):
    """The small scene of an old person opening: floor, S01's wheelchair and cushion at the origin facing -y (brakes on) or the sofa,
    the table at furniture_at (dict: dining edge_y / coffee centre; None: no table yet), the old person (not posed).
    Returns dict(model, data, human, posture, opening, frame, furniture_at)."""
    from benchmark.s01 import room
    from roboaide.physics.asset import Asset
    from roboaide.physics.model import build
    spec = OPENINGS[opening]
    S = room.Scene()
    S.state, S.lite = "wheelchair", False
    S.world += household_poses.FLOOR + '<light pos="0 -2 3" dir="0 1 -1.2" diffuse="0.7 0.7 0.7"/>' + extra_world
    frame = (np.zeros(3), 0.0)
    if spec["support"] == "wheelchair":
        wa = Asset("wheelchair")
        S.put(wa, (0.0, 0.0), yaw=0.0, fixed=False, raw=True, prefix="wheelchair")
        S.put(Asset("wheelchair_cushion"), (0.0, 0.0), yaw=0.0, fixed=False, raw=True, prefix="wheelchair_cushion")
        S.equality += wa.meta["equality"].replace("{P}", "wheelchair_")
    else:
        x, frame = sofa3_xml()
        S.world += x
    fa = furniture_at or {}
    if spec["furniture"] in TABLES and "edge_y" in fa:
        S.world += dining_xml(fa["edge_y"], fa.get("cx", 0.0), TABLES[spec["furniture"]])
    if spec["furniture"] == "coffee" and "c" in fa:
        S.world += coffee_xml(*fa["c"])
    if 'material="room_floor"' in S.world:              # a review set around the scene
        S.mesh += '<material name="room_floor" rgba="0.62 0.48 0.36 1"/>'
    h = make_old_person(prefix)
    eq = S.equality + f'<weld name="{household_poses.WELD}{h.prefix}" body1="world" body2="{h.prefix}root" active="false"/>'
    model, data = build(dict(assets=S.mesh, world=S.world, contact=S.contact, equality=eq, actuator=S.actuator), [h])
    h.bind(model, data)
    if spec["support"] == "wheelchair":
        room.set_wheelchair(model, data, "parked")          # brakes locked (any state but "wheelchair"): parked at the table
    mujoco.mj_forward(model, data)
    h._receive = spec.get("receive")
    h._hold = sorted(spec.get("arms") or {})
    return dict(model=model, data=data, human=h, posture=spec["posture"], opening=opening, frame=frame, furniture_at=furniture_at,
                looks=S.looks)


def opening_scene(opening, rec=None, extra_world=""):
    """The small scene of a published (or given) record, as a room uses it: built, placed from the record, Body made.
    Returns the scene dict with body, advance, people."""
    rec = rec or load_openings()[f"old_person/{opening}"]
    sc = scene(opening, furniture_at=rec.get("furniture_at"), extra_world=extra_world)
    m, d, h = sc["model"], sc["data"], sc["human"]
    apply_old_person_opening(h, f"old_person/{opening}", frame=sc["frame"], rec=rec)
    mujoco.mj_forward(m, d)
    b = old_person_body(m, d, h, record_forces=False)
    sc.update(body=b, advance=household_poses._stepper(m, d, [b]), people=[(h, sc["posture"])])
    return sc
