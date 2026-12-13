"""The old person (the S01 resident) in the other rooms of the home: the same body, his published contact
shapes and his S01 wheelchair, in new openings that S01 never loads.

    S02 kitchen   wc_table      in his wheelchair at the dining table, pushed in until the armrests meet the table edge (brakes on)
                  wc_table_rx   the same, right forearm on the table top, palm up (receive)
    S03 living    wc_coffee     in his wheelchair beside the coffee table (its long side 0.10 m from his right wheel, brakes on)
                  wc_coffee_rx  the same, right forearm on the armrest, the open hand past its front end, palm up (receive)
                  sofa          seated on the three-seat sofa (S03 sofa_three_seat: seat top 0.43 m), from his S01 armchair opening
                  sofa_rx       the same, right forearm on the sofa arm, palm up (receive)

Nothing of S01 changes: his body is built exactly as S01 builds it (body_model.Human with RESIDENT_SHAPE, contact_body.install reads
the published contact shapes read-only; contact_body refuses to fit or write them), the wheelchair and its cushion are S01's assets
placed like tests/unit/resident/rig.py does, and the openings start from S01's published wheelchair and armchair openings
(benchmark/s01/data/openings.json, read only). His posture names are S01's own ("wheelchair", "armchair": the same tone rules and
held joints, joints.ACTIVE_HOLD); a receive variant adds active tone on the receiving arm (handover.hold_arm). The new openings
are settled with household_poses.settle2 and published to roboaide/resident/data/old_person_openings.json.

Contact shapes: these postures use his published shapes (the rest set with the sitting blend, as in S01's own wheelchair and armchair
openings). fit_report() measures the posed skin against them in each new opening (contact_body.measure, the S01 acceptance limits);
a new fit would be stored as a new entry only if a posture failed them (none does; the numbers are in each record's "fit").

    make_old_person(prefix="p_", outfit=None)          the S01 resident's Human with his published shapes and hand sites (MJCF sites
                                                    on his hand bodies in these models only)
    pose(sc), pose_arms(sc, arms), record(sc)       posing and recording (used by the openings' authoring tool)
    apply_old_person_opening(h, key, anchor=None, frame=None)   put him (and his wheelchair's joints) into a published opening in a room
    old_person_body(model, data, h)                     his Body (roboaide.resident.body.Body, posture from the record) + receiving arm
"""
import hashlib
import json
import os

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from roboaide import paths

from . import handover, household_poses

OPENINGS_FILE = os.path.join(paths.PACKAGE, "resident", "data", "old_person_openings.json")
S01_OPENINGS = paths.room_data("s01", "openings.json")      # read only
ANCHOR = "wheelchair_frame_r"            # the wheelchair's root body (S01's wheelchair opening is stored against it)

# The S02 dining table (top 0.76 m, 0.693 m clear under the slim aprons, 1.60 x 0.90 m;
# the asset dining_table_oak is not built yet): a 40 mm top board and a 27 mm apron set 50 mm back (ADA 2010 306.3 asks 27 in = 0.686 m
# of knee clearance).
DINING = dict(top=0.76, board=0.04, apron=0.027, apron_in=0.05, w=1.60, d=0.90, leg=0.05,
              rx_in=0.18)      # "table" palm up: the wrist this far onto the top, the forearm lying on it (see RX_TABLE_IN_M)
# The S04 vanity (vanity_terrazzo_accessible: counter 0.84 m, 0.58 m deep, wall-hung with open knee space under the bowl; S04 W1):
# a 50 mm counter and a 60 mm front rail (knee clearance 0.73 m)
VANITY = dict(top=0.84, board=0.05, apron=0.06, apron_in=0.05, w=1.20, d=0.58, leg=0.05)
TABLES = {"dining": DINING, "vanity": VANITY}
TABLE_CLEAR_M = 0.015                   # the armrests' front ends stop this far from the table edge
# The S03 coffee table (coffee_table_walnut: 1.10 x 0.55 m, top 0.385 m) and sofa (sofa_three_seat: 2.04 x 0.92 m, seat cushion top
# 0.43 m, 0.585 m deep, 0.126 m thick, arm tops 0.60 m, back about 0.83 m high); the sofa's tilt and arm width are estimated.
COFFEE = dict(top=0.385, w=1.10, d=0.55, board=0.03, gap=0.10)
SOFA3 = dict(seat_top=0.43, cushion_t=0.126, depth=0.585, w=1.72, back_h=0.40, back_t=0.16, back_tilt_deg=12.0, arm_top=0.60,
             arm_w=0.16, base_h=0.304)

# Openings = a posture family (support + S01 posture) + an arm preset {side: (place, palm, fingers)} (+ head) + optional furniture.
# Wheelchair openings are stored relative to the wheelchair, so all but the table ones are valid wherever a room parks it (at a
# window, a door, beside a sofa, ...). place (arm_target): lap / knee (on the thigh), armrest, table (forearm on the table top),
# chest (held forward at chest height), lap_fwd (held forward just above the lap), raised (held forward, slightly raised, elbows
# bent), low_fwd (held forward and down), rim (on the wheel's hand rim), sofa_arm. palm: up / down / medial (towards the midline);
# fingers: None (as in the opening), cupped, grip (handover.FINGER_SHAPES). receive: the side whose hand sites a task checks.
_WC = dict(support="wheelchair", posture="wheelchair", furniture=None, room="any")
_SOFA = dict(support="sofa", posture="armchair", furniture="sofa3", room="s03")
BOTH = lambda place, palm, fingers=None: {"L": (place, palm, fingers), "R": (place, palm, fingers)}
OPENINGS = {
    # S02 dining table (P1) and S03 coffee table
    "wc_table": dict(_WC, furniture="dining", room="s02"),
    "wc_table_rx": dict(_WC, furniture="dining", room="s02", arms={"L": ("lap", "down", None), "R": ("table", "up", None)}, receive="R"),
    "wc_table_both": dict(_WC, furniture="dining", room="s02", arms=BOTH("table", "down", "flat"), receive="R"),
    # S04 vanity W1: knees under the counter, right hand resting on the counter edge (palm down), left hand in the lap
    "wc_vanity": dict(_WC, furniture="vanity", room="s04", arms={"L": ("lap", "down", None), "R": ("table", "down", "flat")}, receive="R"),
    # palm_up False: on the 0.84 m counter his palm is posed 31 deg from up with the forearm at its supination stop and settles 33-42 deg
    # from up for every reach tried, too steep for a cup; it takes the towel (a carer sets a cup on the counter or into a grip)
    "wc_vanity_rx": dict(_WC, furniture="vanity", room="s04", arms={"L": ("lap", "down", None), "R": ("table", "up", None)}, receive="R",
                         palm_up=False),
    "wc_coffee": dict(_WC, furniture="coffee", room="s03"),
    "wc_coffee_rx": dict(_WC, furniture="coffee", room="s03", arms={"L": ("lap", "down", None), "R": ("armrest", "up", None)}, receive="R"),
    # anywhere the wheelchair is parked
    "wc_lap_up": dict(_WC, arms=BOTH("lap", "up"), receive="R"),
    "wc_thighs": dict(_WC, arms=BOTH("knee", "down"), receive="R"),
    "wc_armrests": dict(_WC, arms=BOTH("armrest", "down"), receive="R"),
    "wc_armrest_rx": dict(_WC, arms={"L": ("lap", "down", None), "R": ("armrest", "up", None)}, receive="R"),
    "wc_forward_rx": dict(_WC, arms={"L": ("lap", "down", None), "R": ("chest", "up", None)}, receive="R"),
    "wc_cupped_rx": dict(_WC, arms={"L": ("lap", "down", None), "R": ("lap_fwd", "up", "cupped")}, receive="R"),
    # the right hand held forward above the lap, palm up, cradling (FINGER_SHAPES "mug"); an open C grip at chest height,
    # palm medial, closes on nothing for a mug (it fell through in every placement tried)
    "wc_grip_rx": dict(_WC, arms={"L": ("lap", "down", None), "R": ("lap_fwd", "up", "mug")}, receive="R"),
    "wc_dress": dict(_WC, arms=BOTH("raised", "down"), receive="R"),
    "wc_bow": dict(_WC, arms=BOTH("low_fwd", "down"), head="bow", receive="R"),
    "wc_rims": dict(_WC, arms=BOTH("rim", "down", "grip"), receive="R"),
    # S03 sofa
    "sofa": dict(_SOFA),
    "sofa_rx": dict(_SOFA, arms={"L": ("lap", "down", None), "R": ("sofa_arm", "up", None)}, receive="R"),
}
HEAD = {"bow": {"neck01": (24, 0, 0), "head": (10, 0, 0)}}
# on the sofa he sits on the end seat on his right (S03 sofa seat_0, cushion centre x -0.573 in the sofa's frame), beside the arm his
# receiving forearm rests on; the support frame of the sofa openings is the middle cushion's top centre (S03 frame seat_1)
SOFA_SEAT_X = -0.573
RX_TABLE_IN_M = 0.10                    # "table": the wrist this far onto the table beyond its edge (a table's own rx_in for palm up)
# (dining table, palm up: at 0.10 his forearm rose from the elbow below the edge to the hand and the settled palm faced 28-34 deg from up,
# a cup set on it slid off; at 0.18 the forearm lies on the top, the palm faces 15 deg from up and a cup and a towel rest in it)
# "lap" palm up (wc_lap_up): the wrist this much higher again, the back of the hand just clear of the thigh. Fragile: 0.018 settles
# (drift 0.91 deg, a towel rests in the right hand); 0.020 drifted 1.07 deg at a finger, 0.019 dropped the towel and 0.016-0.017 diverged
LAP_UP_CLEAR_M = 0.018
RX_TABLE_OUT_M = -0.03                  # "table": the wrist this far outward of the shoulder (a table's own rx_out for palm up)


def make_old_person(prefix="p_", outfit=None):
    """The S01 resident exactly as S01 builds him (benchmark/s01/room.make_resident: RESIDENT_SHAPE, published contact shapes),
    in cloth shoes (out of bed), plus the hand sites."""
    from . import contact_body
    from .body_model import RESIDENT_MALE_CLOTH_SHOES, RESIDENT_SHAPE, Human
    h = Human(prefix, **RESIDENT_SHAPE, outfit=outfit or RESIDENT_MALE_CLOTH_SHOES)
    contact_body.install(h)                 # published shapes, read only (UnpublishedBody if the environment builds another mesh)
    handover.install_sites(h)
    h.role = "old_person"
    return h


# ---------------------------------------------------------------------------------------------------------------------------------
# furniture (static boxes, the same material grades as the household small scenes)
def dining_xml(edge_y, cx=0.0, c=None):
    """The dining table, its near (south) edge at y = edge_y facing -y... the table lies at y < edge_y (in front of a person facing -y)."""
    c = c or DINING
    yc = edge_y - c["d"] / 2
    s = household_poses._box("dining_top", (cx, yc, c["top"] - c["board"] / 2), (c["w"] / 2, c["d"] / 2, c["board"] / 2), "wood_finished", rgba="0.72 0.58 0.42 1")
    za = c["top"] - c["board"] - c["apron"] / 2
    s += household_poses._box("dining_apron_n", (cx, edge_y - c["apron_in"] - 0.01, za), (c["w"] / 2 - 0.06, 0.01, c["apron"] / 2), "wood_finished")
    s += household_poses._box("dining_apron_s", (cx, edge_y - c["d"] + c["apron_in"] + 0.01, za), (c["w"] / 2 - 0.06, 0.01, c["apron"] / 2), "wood_finished")
    zl = (c["top"] - c["board"]) / 2
    for i, (sx, sy) in enumerate([(-1, 0), (1, 0), (-1, 1), (1, 1)]):
        s += household_poses._box(f"dining_leg{i}", (cx + sx * (c["w"] / 2 - 0.06), edge_y - 0.06 - sy * (c["d"] - 0.12), zl), (c["leg"] / 2, c["leg"] / 2, zl), "wood_finished")
    return s


def coffee_xml(cx, cy):
    c = COFFEE
    s = household_poses._box("coffee_top", (cx, cy, c["top"] - c["board"] / 2), (c["d"] / 2, c["w"] / 2, c["board"] / 2), "wood_finished", rgba="0.45 0.32 0.22 1")
    zl = (c["top"] - c["board"]) / 2
    for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
        s += household_poses._box(f"coffee_leg{i}", (cx + sx * (c["d"] / 2 - 0.04), cy + sy * (c["w"] / 2 - 0.04), zl), (0.02, 0.02, zl), "wood_finished")
    return s


def sofa3_xml():
    """The S03 three-seat sofa as boxes, facing -y, seat front edge at y = -depth/2, support frame at the seat centre top."""
    c = SOFA3
    st, ct, dp, w = c["seat_top"], c["cushion_t"], c["depth"], c["w"]
    uph = "0.55 0.50 0.45 1"
    s = household_poses._box("sofa_base", (0, 0.06, c["base_h"] / 2), (w / 2 + c["arm_w"], dp / 2 + 0.1, c["base_h"] / 2), "wood_finished")
    s += household_poses._box("sofa_cushion", (0, 0, st - ct / 2), (w / 2, dp / 2, ct / 2), "foam", rgba=uph)
    a = np.radians(c["back_tilt_deg"])
    bc = (0, dp / 2 + c["back_t"] / 2 + np.sin(a) * c["back_h"] / 2 - 0.02, st - 0.02 + np.cos(a) * c["back_h"] / 2)
    s += household_poses._box("sofa_back", bc, (w / 2, c["back_t"] / 2, c["back_h"] / 2), "foam", euler=(np.degrees(a), 0, 0), rgba=uph)
    for i, sx in enumerate((1, -1)):
        s += household_poses._box(f"sofa_arm{i}", (sx * (w / 2 + c["arm_w"] / 2), 0.06, c["arm_top"] / 2), (c["arm_w"] / 2, dp / 2 + 0.1, c["arm_top"] / 2), "foam", rgba=uph)
    return s, (np.array([0.0, 0.0, st]), 0.0)


# ---------------------------------------------------------------------------------------------------------------------------------




def _wc_geoms(m):
    return [g for g in range(m.ngeom) if m.body(int(m.geom_bodyid[g])).name.startswith("wheelchair") and (m.geom_contype[g] or m.geom_conaffinity[g])]


def _aabb(m, d, g):
    a = m.geom_aabb[g]
    Rg = d.geom_xmat[g].reshape(3, 3)
    C = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * a[3:] + a[:3]
    W = C @ Rg.T + d.geom_xpos[g]
    return W.min(0), W.max(0)


def wheelchair_armrest(m, d, side, fwd=(0.0, -1.0, 0.0)):
    """The armrest pad on that side (body wheelchair_arm_l / _r; l is the occupant's left): (top z, front point along fwd, centre
    x, centre y) of its collision shapes within 2 cm of its top (the pad, not the post)."""
    b = m.body("wheelchair_arm_" + ("l" if side == "L" else "r")).id
    gs = [g for g in _wc_geoms(m) if int(m.geom_bodyid[g]) == b]
    boxes = [_aabb(m, d, g) for g in gs]
    top = max(hi[2] for lo, hi in boxes)
    pad = [(lo, hi) for lo, hi in boxes if hi[2] >= top - 0.02]
    lo = np.min([p[0] for p in pad], 0)
    hi = np.max([p[1] for p in pad], 0)
    c = (lo + hi) / 2
    f = np.asarray(fwd, float)
    front = c + f * (np.abs(f) @ ((hi - lo) / 2))
    return float(top), front, float(c[0]), float(c[1])


_DIRS = None


def geom_points(m, d, g, n=240):
    """World points on the surface of geom g (exact for boxes and meshes, sampled for round shapes): the real extent of an inclined
    shape, which a rotated bounding box overstates by centimetres."""
    global _DIRS
    if _DIRS is None:
        u = np.random.default_rng(0).normal(size=(n, 3))
        _DIRS = u / np.linalg.norm(u, axis=1, keepdims=True)
    t, sz = int(m.geom_type[g]), m.geom_size[g]
    Rg, c = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
    if t == mujoco.mjtGeom.mjGEOM_MESH:
        k = int(m.geom_dataid[g])
        P = m.mesh_vert[m.mesh_vertadr[k]:m.mesh_vertadr[k] + m.mesh_vertnum[k]]
    elif t == mujoco.mjtGeom.mjGEOM_BOX:
        P = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * sz
    elif t == mujoco.mjtGeom.mjGEOM_ELLIPSOID:
        P = _DIRS * sz
    elif t == mujoco.mjtGeom.mjGEOM_SPHERE:
        P = _DIRS * sz[0]
    elif t == mujoco.mjtGeom.mjGEOM_CAPSULE:
        P = np.vstack([_DIRS * sz[0] + [0, 0, sz[1]], _DIRS * sz[0] - [0, 0, sz[1]]])
    elif t == mujoco.mjtGeom.mjGEOM_CYLINDER:
        a = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        ring = np.c_[np.cos(a), np.sin(a)] * sz[0]
        P = np.vstack([np.c_[ring, np.full(24, sz[1])], np.c_[ring, np.full(24, -sz[1])]])
    else:
        lo, hi = _aabb(m, d, g)
        return np.array([lo, hi])
    return P @ Rg.T + c


def table_edge_for(m, d, h, clear=TABLE_CLEAR_M, tab=None):
    """Where the dining table's edge goes in front of the posed wheelchair and person: the front-most point (smallest y) of everything
    that cannot pass under the top (wheelchair shapes and his collision blocks reaching above the knee clearance) less `clear`."""
    from . import contact_body
    tab = tab or DINING
    under = tab["top"] - tab["board"] - tab["apron"] - 0.005
    ys = []
    # his blocks count whatever their collision bits (in the first pass his Body is not built yet and they are all off)
    for g in _wc_geoms(m) + sorted(contact_body.geoms_of(m, h.prefix)):
        P = geom_points(m, d, g)
        P = P[(P[:, 2] > under) & (P[:, 2] < tab["top"] + 0.30)]
        if len(P):
            ys.append(P[:, 1].min())
    return float(min(ys) - clear)


def _face(h, yaw_deg=0.0):
    """Turn the whole person about the vertical through the pelvis so he faces yaw_deg (0: -y)."""
    q = h.data.qpos[h.root_adr:h.root_adr + 7].copy()
    Rr = R.from_quat(q[3:], scalar_first=True)
    f = Rr.apply([0.0, -1.0, 0.0])
    cur = np.degrees(np.arctan2(f[0], -f[1]))
    turn = R.from_euler("z", yaw_deg - cur, degrees=True)
    h.set_root(rot=turn * Rr)


def pose(sc):
    """Pose the old person in the scene from his S01 opening (wheelchair: relative to the wheelchair; sofa: the armchair opening's joints,
    turned to face -y and seated on the sofa), then the receiving arm. Returns a log dict."""
    from . import joints
    m, d, h = sc["model"], sc["data"], sc["human"]
    spec = OPENINGS[sc["opening"]]
    log = {}
    if spec["support"] == "wheelchair":
        joints.apply_opening(h, "wheelchair", path=S01_OPENINGS)
    else:
        joints.apply_opening(h, "armchair", path=S01_OPENINGS)
        _face(h, 0.0)
        c = SOFA3
        h.set_root(pos=np.r_[SOFA_SEAT_X, 0.0, 1.0])
        household_poses._seat(h, c["seat_top"], c["depth"] / 2, gap=0.03)
        household_poses._feet_down(h, 0.0)
    h.mj.mj_kinematics(m, d)
    if spec.get("head"):
        h.set_pose(HEAD[spec["head"]])
    if spec.get("arms"):
        log["palm_deg"] = pose_arms(sc, spec["arms"])
    mujoco.mj_forward(m, d)
    return log


PALM_ABOVE = {"up": 0.022, "down": 0.030, "medial": 0.030}       # wrist joint above the support it rests on (adult; x hand scale)


def arm_target(sc, side, place, palm):
    """(wrist target, elbow pole) of one arm preset place (see OPENINGS)."""
    m, d, h = sc["model"], sc["data"], sc["human"]
    sx = 1.0 if side == "L" else -1.0
    sh = h.world_pos(f"upperarm01.{side}")
    f, left = household_poses._fwd_axes(h)
    out, z = sx * left, np.array([0.0, 0.0, 1.0])
    above = PALM_ABOVE[palm] * handover.site_defs(h)[f"geometry.{side}"]["hand_len"] / handover.ADULT_HAND_M
    pole = out - z
    if place in ("lap", "knee"):
        hip, knee = h.world_pos(f"upperleg01.{side}"), h.world_pos(f"lowerleg01.{side}")
        p = hip + (0.50 if place == "lap" else 0.78) * (knee - hip) - 0.02 * out
        tgt = np.r_[p[:2], p[2] + h.capsules[f"upperleg01.{side}"][2] + above + (LAP_UP_CLEAR_M if palm == "up" else 0.0)]   # palm up: the back of the hand clear
    elif place == "armrest":
        top, front, cx, _cy = wheelchair_armrest(m, d, side, fwd=f)
        back = household_poses.RX_ARMREST_IN_M if palm == "up" else 0.07
        tgt = np.r_[(front - f * back)[:2], top + above]
        pole = -f - 0.5 * z + 0.15 * out                     # the elbow back along the armrest: the forearm lies on it
    elif place == "table":
        edge = sc["furniture_at"]["edge_y"]
        top = TABLES[OPENINGS[sc["opening"]]["furniture"]]["top"]
        tab = TABLES[OPENINGS[sc["opening"]]["furniture"]]
        t_in = tab.get("rx_in", RX_TABLE_IN_M) if palm == "up" else RX_TABLE_IN_M
        t_out = tab.get("rx_out", RX_TABLE_OUT_M) if palm == "up" else RX_TABLE_OUT_M
        tgt = np.array([sh[0] + t_out * out[0], edge - t_in, top + above + (0.012 if palm == "down" else 0.0)])
        pole = out - z + 0.3 * f
    elif place == "chest":
        tgt = sh + 0.36 * f - 0.12 * z
    elif place == "lap_fwd":
        tgt = sh + 0.30 * f - 0.38 * z - 0.02 * out
    elif place == "raised":
        tgt = sh + 0.40 * f + 0.03 * out
        pole = out - 0.5 * z
    elif place == "low_fwd":
        tgt = sh + 0.36 * f - 0.22 * z
    elif place == "rim":
        b = m.body("wheelchair_wheel_" + ("l" if side == "L" else "r")).id
        boxes = [_aabb(m, d, g) for g in _wc_geoms(m) if int(m.geom_bodyid[g]) == b]
        lo, hi = np.min([x[0] for x in boxes], 0), np.max([x[1] for x in boxes], 0)
        c, rad = (lo + hi) / 2, (hi[2] - lo[2]) / 2
        a = np.radians(25.0)
        tgt = c + rad * (np.sin(a) * f + np.cos(a) * z) + 0.03 * z
        tgt += out * ((hi - c) @ np.abs(out) + 0.015)          # on the hand rim, just outside the wheel
        pole = out - 0.6 * f
    elif place == "sofa_arm":
        c = SOFA3
        tgt = np.array([sx * (c["w"] / 2 + c["arm_w"] / 2), -(c["depth"] / 2 + 0.1) + 0.06 + household_poses.RX_ARMREST_IN_M, c["arm_top"] + above])
        pole = -f - 0.5 * z + 0.15 * out
    else:
        raise KeyError(place)
    return np.asarray(tgt, float), tuple(np.asarray(pole, float))


def pose_arms(sc, arms):
    """Pose each listed arm: reach (two-bone, elbow towards the pole), palm orientation (handover.orient_palm), finger shape.
    Returns {side: palm angle error (deg)}."""
    m, d, h = sc["model"], sc["data"], sc["human"]
    f, left = household_poses._fwd_axes(h)
    out = {}
    for side in sorted(arms):
        place, palm, fingers = arms[side]
        sx = 1.0 if side == "L" else -1.0
        tgt, pole = arm_target(sc, side, place, palm)
        h.reach(side, tgt, pole=pole)
        normal = {"up": (0, 0, 1.0), "down": (0, 0, -1.0), "medial": tuple(-sx * left)}[palm]
        fdir = tuple(f - 0.15 * np.array([0, 0, 1.0])) if palm == "medial" or place == "rim" else None
        out[side] = round(handover.orient_palm(h, side, normal, fdir), 1)
        handover.shape_fingers(h, side, fingers)
    household_poses._clamp_rom(h)
    h.mj.mj_kinematics(m, d)
    return out


def old_person_body(model, data, h, record_forces=True):
    """His Body (roboaide.resident.body.Body: S01's body.yaml, 70 kg, the posture's S01 tone rules), the spring zeros from the opening
    applied on h (h._opening), plus the receiving arm's tone when the opening has one (h._receive)."""
    from .body import Body
    posture = (getattr(h, "_opening", None) or {}).get("state") or getattr(h, "_posture", None)
    b = Body(model, data, human=h, posture=posture, record_forces=record_forces)
    b.extra_hold = []
    for side in getattr(h, "_hold", None) or []:          # every posed arm is held (supported ones too: orientation and grip)
        handover.hold_arm(model, data, b, side, scale=1.0, finger_k=getattr(h, "_finger_k", None))
        b.extra_hold += handover.hold_bones(side)
    if getattr(h, "_head_hold", False):
        b.extra_hold += ["neck01", "head"]
    return b


def _all_geoms_but(m, prefix):
    from . import contact_body
    mine = set(contact_body.geoms_of(m, prefix))
    return [g for g in range(m.ngeom) if g not in mine and (m.geom_contype[g] or m.geom_conaffinity[g])
            and m.body(int(m.geom_bodyid[g])).name[:len(prefix)] != prefix]


def _support_joints(m):
    """Joints of the wheelchair and its cushion (everything but the anchor's free joint): {name: (qpos address, size, free)}."""
    out = {}
    for j in range(m.njnt):
        nm = m.joint(j).name
        if not nm.startswith("wheelchair"):
            continue
        b = int(m.jnt_bodyid[j])
        if m.body(b).name == ANCHOR:
            continue
        free = int(m.jnt_type[j]) == int(mujoco.mjtJoint.mjJNT_FREE)
        out[nm] = (int(m.jnt_qposadr[j]), 7 if free else 1, free)
    return out


def _anchor_pose(m, d):
    b = m.body(ANCHOR).id
    return d.xpos[b].copy(), R.from_quat(d.xquat[b], scalar_first=True)


def record(sc, method="settle2"):
    """The published opening: his root and every hinge angle and spring zero (deg); relative to the wheelchair (anchor) or the
    support frame (sofa); the wheelchair's own joints (free ones relative to the anchor); the table's placement; the receive side."""
    from . import contact_body
    m, d, h = sc["model"], sc["data"], sc["human"]
    spec = OPENINGS[sc["opening"]]
    io = h.jio
    root = d.qpos[h.root_adr:h.root_adr + 7].copy()
    joints_deg, spring = {}, {}
    for bone in io.hinge_bones():
        names = io.dof_names(bone)
        qi = io.qpos_idx(bone)
        joints_deg[bone] = {n: round(float(np.degrees(v)), 4) for n, v in zip(names, d.qpos[qi])}
        spring[bone] = {n: round(float(np.degrees(v)), 4) for n, v in zip(names, m.qpos_spring[qi])}
    rec = dict(person="old_person", opening=sc["opening"], posture=spec["posture"], receive=getattr(h, "_receive", None), room=spec["room"],
               hold=getattr(h, "_hold", []), arms=spec.get("arms"), head=spec.get("head"),
               palm_up=spec.get("palm_up", True) if spec.get("receive") else None,     # the receiving palm can face up (a cup can rest on it)
               finger_k=getattr(h, "_finger_k", None) or handover.ARM_HOLD_FINGER_K,
               body_qhash=contact_body._skin_qhash(h), joints_deg=joints_deg, spring_deg=spring, method=method,
               furniture_at=sc.get("furniture_at"))
    if spec["support"] == "wheelchair":
        pa, Ra = _anchor_pose(m, d)
        rel = np.r_[Ra.inv().apply(root[:3] - pa), (Ra.inv() * R.from_quat(root[3:], scalar_first=True)).as_quat(scalar_first=True)]
        sup = {}
        for nm, (a, n, free) in _support_joints(m).items():
            if free:
                q = d.qpos[a:a + 7]
                sup[nm] = np.r_[Ra.inv().apply(q[:3] - pa), (Ra.inv() * R.from_quat(q[3:], scalar_first=True)).as_quat(scalar_first=True)].round(7).tolist()
            else:
                sup[nm] = round(float(d.qpos[a]), 7)
        rec.update(anchor=ANCHOR, root_rel=rel.round(7).tolist(), support_qpos=sup,
                   anchor_pose=np.r_[pa, Ra.as_quat(scalar_first=True)].round(7).tolist())
    else:
        p, yaw = sc["frame"]
        Rf = R.from_euler("z", yaw, degrees=True)
        rel = np.r_[Rf.inv().apply(root[:3] - p), (Rf.inv() * R.from_quat(root[3:], scalar_first=True)).as_quat(scalar_first=True)]
        rec.update(anchor=None, root_rel=rel.round(7).tolist(), support="sofa: seat cushion top centre (frame of sofa3_xml)")
    return rec


def load_openings():
    return household_poses.load_openings(OPENINGS_FILE)


def apply_old_person_opening(h, key, frame=None, rec=None):
    """Put the old person (built, bound to the room's model) into the published opening key ("old_person/<opening>").
    Wheelchair openings: his wheelchair must be in the model (S01's asset with prefix "wheelchair", its cushion "wheelchair_cushion");
    wherever the room put it, its joints (brakes, wheels, casters, footrests, cushion) are set from the record and he is placed relative
    to it. Sofa openings: frame = (seat cushion top centre point, yaw deg) of the room's sofa (the record's support frame).
    Leaves h._opening (spring zeros, posture) and h._receive for old_person_body. Returns the record."""
    from . import contact_body
    rec = rec or load_openings()[key]
    if rec["body_qhash"] != contact_body._skin_qhash(h):
        raise ValueError(f"the opening {key} was made for body {rec['body_qhash']}, not {contact_body._skin_qhash(h)}")
    m, d, io = h.model, h.data, h.jio
    rel = np.asarray(rec["root_rel"], float)
    if rec.get("anchor"):
        mujoco.mj_kinematics(m, d)
        pa, Ra = _anchor_pose(m, d)
        sj = _support_joints(m)
        for nm, v in rec["support_qpos"].items():
            if nm not in sj:
                continue
            a, n, free = sj[nm]
            if free:
                v = np.asarray(v, float)
                d.qpos[a:a + 7] = np.r_[pa + Ra.apply(v[:3]), (Ra * R.from_quat(v[3:], scalar_first=True)).as_quat(scalar_first=True)]
            else:
                d.qpos[a] = v
        root = np.r_[pa + Ra.apply(rel[:3]), (Ra * R.from_quat(rel[3:], scalar_first=True)).as_quat(scalar_first=True)]
    else:
        p, yaw = frame if frame is not None else (np.zeros(3), 0.0)
        Rf = R.from_euler("z", yaw, degrees=True)
        root = np.r_[np.asarray(p, float) + Rf.apply(rel[:3]), (Rf * R.from_quat(rel[3:], scalar_first=True)).as_quat(scalar_first=True)]
    d.qpos[h.root_adr:h.root_adr + 7] = root
    spring = {}
    for bone, ax in rec["joints_deg"].items():
        names = io.dof_names(bone)
        d.qpos[io.qpos_idx(bone)] = np.radians([ax[n] for n in names])
        spring[bone] = np.radians([rec["spring_deg"][bone][n] for n in names])
    d.qvel[:] = 0
    mujoco.mj_kinematics(m, d)
    h._opening = dict(state=rec["posture"], spring=spring, file=OPENINGS_FILE)
    h._receive = rec.get("receive")
    h._hold = rec.get("hold") or []
    h._finger_k = float(rec.get("finger_k") or 0.0)          # the open hand's finger tone the opening was settled with
    return rec




def model_prims(model, h):
    """His collision shapes as they are in the model now (the sitting and elbow blends applied by Body.update_shape), in each
    bone's frame: {bone: [prim]} in contact_body's primitive format (palm and sole pads included, self-collision proxies not)."""
    from . import contact_body
    out = {}
    for g, bone in sorted(contact_body.geoms_of(model, h.prefix).items()):
        pos, quat, size = model.geom_pos[g].copy(), model.geom_quat[g].copy(), model.geom_size[g].copy()
        if int(model.geom_type[g]) == int(mujoco.mjtGeom.mjGEOM_CAPSULE):
            ax = R.from_quat(quat, scalar_first=True).apply([0.0, 0.0, size[1]])
            out.setdefault(bone, []).append(dict(type="capsule", a=pos - ax, b=pos + ax, r=float(size[0])))
        else:
            out.setdefault(bone, []).append(dict(type="ellipsoid", c=pos, quat=quat, size=size))
    return out


def fit_report(sc):
    """How well his published contact shapes fit his posed skin in this opening: contact_body.measure by group (p98 inside / outside,
    mm) against contact_body.LIMIT_M (trunk and limbs 15 mm, hands and feet 10 mm), with the shapes as Body has blended them for the
    posture (contact_body.measure alone uses the rest set, which overstates every seated pose)."""
    from . import contact_body
    m, d, h = sc["model"], sc["data"], sc["human"]
    if sc.get("body") is not None:
        sc["body"].update_shape(force=True)
        mujoco.mj_forward(m, d)
    rep, _ = contact_body.measure(h, m, d, bones=model_prims(m, h))
    out = {}
    for g, r in rep.items():
        out[g] = {k: (round(v * 1000, 1) if isinstance(v, float) and not k.endswith("frac_over") else v) for k, v in r.items()}
        out[g]["limit_mm"] = round(contact_body.LIMIT_M.get(g, 0.015) * 1000, 1)
    return out




def weld_xml(h):
    """The inactive pelvis weld settle2 needs: add it to the room's small-scene equality (settle_variant)."""
    return f'<weld name="{household_poses.WELD}{h.prefix}" body1="world" body2="{h.prefix}root" active="false"/>'


def settle_variant(model, data, h, posture, arms=None, head=None, receive="R"):
    """A receive / arm variant of a room's own opening of the old person (S04's shower seat and WC openings): the old person already placed in that
    opening in the room's small scene (built with weld_xml(h) in its equality), the arm preset `arms` ({side: (place, palm,
    fingers)}, places that need no furniture of ours: lap, knee, chest, lap_fwd, raised, low_fwd) and `head` (HEAD) are posed, the
    body settled with household_poses.settle2 under his S01 posture rules `posture` ("edge", "wheelchair", ...). Returns the new
    record: root_qpos (world), joints_deg, spring_deg, posture, hold, receive - apply it like a joints.apply_opening record."""
    sc = dict(model=model, data=data, human=h, opening=None, furniture_at=None)
    h._posture, h._hold, h._receive = posture, sorted(arms or {}), receive
    b = old_person_body(model, data, h, record_forces=False)
    if head:
        h.set_pose(HEAD[head])
    if arms:
        pose_arms(sc, arms)
    b.retarget()
    b.update_shape(force=True)
    data.qvel[:] = 0
    mujoco.mj_forward(model, data)
    log = household_poses.settle2(model, data, [(h, posture)], [b], household_poses._stepper(model, data, [b]))
    io = h.jio
    jd = {bone: {n: round(float(np.degrees(v)), 4) for n, v in zip(io.dof_names(bone), data.qpos[io.qpos_idx(bone)])} for bone in io.hinge_bones()}
    sp = {bone: {n: round(float(np.degrees(v)), 4) for n, v in zip(io.dof_names(bone), model.qpos_spring[io.qpos_idx(bone)])} for bone in io.hinge_bones()}
    return dict(posture=posture, receive=receive, hold=h._hold, arms=arms, head=head, joints_deg=jd, spring_deg=sp,
                root_qpos=np.round(data.qpos[h.root_adr:h.root_adr + 7], 7).tolist(), settle2=log)




def publish(recs):
    import fcntl
    with open(OPENINGS_FILE + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        allrec = load_openings()
        allrec.update(recs)
        tmp = OPENINGS_FILE + f".{os.getpid()}.tmp"
        with open(tmp, "w") as f:
            json.dump(dict(sorted(allrec.items())), f, indent=1)
        os.replace(tmp, OPENINGS_FILE)


def s01_files_digest():
    """sha256 of every file S01 loads for the resident's body and openings (published contact shapes, openings, body and joint
    tables): checked unchanged before and after making the old person's openings."""
    from . import contact_body
    files = [contact_body.SHAPES, S01_OPENINGS, os.path.join(paths.PACKAGE, "resident", "data", "body.yaml"),
             os.path.join(paths.PACKAGE, "resident", "data", "joints.yaml")]
    return {os.path.relpath(f, paths.ROOT): hashlib.sha256(open(f, "rb").read()).hexdigest()[:16] for f in files}




