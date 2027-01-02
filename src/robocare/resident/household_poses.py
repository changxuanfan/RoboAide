"""Openings of household members (src/robocare/resident/household.py): how a member is posed on what supports them, settled in a
small scene and published, then put into a room.

Every opening is made like the S01 resident's (benchmark/s01, src/robocare/resident/opening.py; the S04 room's seated openings): the member is
posed kinematically and lowered onto the support, then settled with S01's settle2 method (settle2 below; the older
spring-offset calibration is kept as method="calib"): pelvis welded, supported joints re-zeroed twice, weld released, two free
falls with re-zero, settled until nothing moves; joints held by active tone (HOLD) keep their posed zero. Standing people are
balanced (centre of mass over 45% of the foot from the heel, knees locked at their extension stop) when posed and again under the
weld. The record is rebuilt in a fresh scene and checked; if it drifts there it is settled once more from that state (settle by
resuming from the published state) and re-recorded. The settled pose plus the spring zero points are published to
src/robocare/resident/data/household_openings.json. A room puts the member there relative to the support's frame
(apply_member_opening) and the member holds still: the published state is an equilibrium of its own springs, weight and contacts.

    OPENINGS                          name -> who, posture, small-scene furniture, posing
    small_scene(name)                 build the small scene of an opening with its members (published shapes)
    make_opening(name)                pose, calibrate, settle, check, return the record (tools: python -m ... make <name>)
    apply_member_opening(h, key, frame=None)  put a built member into a published opening (frame: support frame in the room)
    check(model, data, people, seconds=5)     joint drift, penetration into furniture and other people, hand clipping

The small-scene furniture is primitive geometry with the room's material grades, sized like common household furniture (dining
chair seat 0.43 m, sofa cushion 0.42 m, crib mattress 0.30 m with the rail top 0.72 m, changing pad 0.90 m with raised edges, a 20 mm
play mat, a nursing glider with reclined back and padded armrests); a
room uses its own furniture at the same support heights, or re-settles from the published state.
"""

import json
import os
import time
import weakref

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare import paths
from robocare.names import resolve

from . import household

OPENINGS_FILE = os.path.join(paths.PACKAGE, "resident", "data", "household_openings.json")

# ---------------------------------------------------------------------------------------------------------------------------------
# small-scene furniture: static geoms in the world body, named <kind>_<part>; each piece has a support frame (the point on its top
# surface the openings are stored against: x, y, z, yaw deg).
CHAIR = dict(seat_h=0.43, seat_w=0.44, seat_d=0.42, board=0.02, back_h=0.42, back_tilt_deg=8.0)
SOFA = dict(seat_h=0.42, seat_w=0.80, seat_d=0.56, back_h=0.45, back_tilt_deg=14.0, arm_h=0.60)
CRIB = dict(mattress_h=0.30, in_w=0.60, in_l=1.20, mattress_t=0.10, rail_top=0.72, rail_t=0.03)
CHANGING = dict(pad_h=0.90, w=0.50, l=0.72, edge_h=0.08, edge_w=0.06)
MAT = dict(t=0.02, size=1.2)
BED = dict(
    top=0.42, w=0.90, l=1.95, mattress_t=0.18, pillow=(0.50, 0.32, 0.09)
)  # single bed, mattress top 0.42 m (S05)
STUDY = dict(
    seat_h=0.35,
    seat_w=0.38,
    seat_d=0.34,
    back_h=0.32,
    back_tilt_deg=6.0,
    desk_h=0.64,
    desk_d=0.55,
    desk_w=1.0,
    desk_gap=0.06,
    foot_h=0.10,
    foot_d=0.30,
)  # child's adjustable study chair, desk and footrest (S05: seat 0.32-0.38, top 0.60-0.70)
RUG = dict(t=0.012, size=1.6)
U_PILLOW = dict(
    w=0.42, l=0.40, t=0.10, h=0.13, back_y=0.13
)  # mat_sitting: the baby's pelvis at the frame origin, the back cushion behind
# nursing glider (S06): upholstered seat cushion over a wooden frame, a reclined cushioned back, padded armrests (seat 0.45 m, the
# armrest 0.21 m above the seat: the height of a seated adult's elbow, so the forearms carrying an infant can rest on them)
GLIDER = dict(
    seat_h=0.45,
    seat_w=0.52,
    seat_d=0.50,
    cushion_t=0.08,
    back_h=0.62,
    back_t=0.08,
    back_tilt_deg=14.0,
    arm_h=0.21,
    arm_w=0.09,
)


def _box(name, c, half, material, yaw=0.0, rgba="0.6 0.55 0.5 1", euler=None):
    from robocare.physics.materials import geom_attr

    q = R.from_euler("z", yaw, degrees=True) if euler is None else R.from_euler("xyz", euler, degrees=True)
    w = q.as_quat(scalar_first=True)
    return (
        f'<geom name="{name}" type="box" pos="{c[0]:.4f} {c[1]:.4f} {c[2]:.4f}" size="{half[0]:.4f} {half[1]:.4f} {half[2]:.4f}" '
        f'quat="{w[0]:.6f} {w[1]:.6f} {w[2]:.6f} {w[3]:.6f}" rgba="{rgba}"{geom_attr(material)}/>'
    )


def furniture_xml(kind, at=(0.0, 0.0), yaw=0.0):
    """World XML of one piece facing -y (a person using it faces -y, like the Anny body at rest) and its support frame
    (position of the support point, yaw)."""
    x0, y0 = at
    Rz = R.from_euler("z", yaw, degrees=True)

    def P(x, y, z):
        return np.array([x0, y0, 0.0]) + Rz.apply([x, y, z])

    s = ""
    if kind == "chair":
        c = CHAIR
        h, w, d, t = c["seat_h"], c["seat_w"], c["seat_d"], c["board"]
        s += _box("chair_seat", P(0, 0, h - t / 2), (w / 2, d / 2, t / 2), "wood_finished", yaw)
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
            s += _box(
                f"chair_leg{i}",
                P(sx * (w / 2 - 0.02), sy * (d / 2 - 0.02), (h - t) / 2),
                (0.017, 0.017, (h - t) / 2),
                "wood_finished",
                yaw,
            )
        a = np.radians(c["back_tilt_deg"])
        bc = P(0, d / 2 + np.sin(a) * c["back_h"] / 2, h + np.cos(a) * c["back_h"] / 2)
        s += _box("chair_back", bc, (w / 2, 0.012, c["back_h"] / 2), "wood_finished", euler=(np.degrees(a), 0, yaw))
        frame = (P(0, 0, h), yaw)
    elif kind == "sofa":
        c = SOFA
        h, w, d = c["seat_h"], c["seat_w"], c["seat_d"]
        s += _box("sofa_base", P(0, 0.06, 0.12), (w / 2 + 0.12, d / 2 + 0.06, 0.12), "wood_finished", yaw)
        s += _box(
            "sofa_cushion", P(0, 0, (h + 0.24) / 2), (w / 2, d / 2, (h - 0.24) / 2), "foam", yaw, rgba="0.45 0.5 0.55 1"
        )
        a = np.radians(c["back_tilt_deg"])
        bc = P(0, d / 2 + 0.06 + np.sin(a) * c["back_h"] / 2, h + np.cos(a) * c["back_h"] / 2)
        s += _box(
            "sofa_back",
            bc,
            (w / 2, 0.08, c["back_h"] / 2),
            "foam",
            euler=(np.degrees(a), 0, yaw),
            rgba="0.45 0.5 0.55 1",
        )
        for i, sx in enumerate((-1, 1)):
            s += _box(
                f"sofa_arm{i}",
                P(sx * (w / 2 + 0.07), 0.05, c["arm_h"] / 2),
                (0.07, d / 2 + 0.12, c["arm_h"] / 2),
                "foam",
                yaw,
                rgba="0.45 0.5 0.55 1",
            )
        frame = (P(0, 0, h), yaw)
    elif kind == "crib":
        c = CRIB
        mh, W, L, t = c["mattress_h"], c["in_w"], c["in_l"], c["rail_t"]
        # long axis along x: a person kneeling at the long side faces +y... the crib is placed so its long side faces -y (the user)
        s += _box(
            "crib_mattress",
            P(0, 0, mh - c["mattress_t"] / 2),
            (L / 2, W / 2, c["mattress_t"] / 2),
            "mattress",
            yaw,
            rgba="0.92 0.92 0.88 1",
        )
        s += _box("crib_base", P(0, 0, mh - c["mattress_t"] - 0.01), (L / 2 + t, W / 2 + t, 0.01), "wood_finished", yaw)
        top = c["rail_top"]
        for i, sy in enumerate((-1, 1)):
            s += _box(
                f"crib_side{i}",
                P(0, sy * (W / 2 + t / 2), (mh - c["mattress_t"] + top) / 2),
                (L / 2 + t, t / 2, (top - mh + c["mattress_t"]) / 2),
                "wood_finished",
                yaw,
            )
        for i, sx in enumerate((-1, 1)):
            s += _box(
                f"crib_end{i}",
                P(sx * (L / 2 + t / 2), 0, (top + 0.12) / 2),
                (t / 2, W / 2 + t, (top + 0.12) / 2),
                "wood_finished",
                yaw,
            )
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
            s += _box(
                f"crib_post{i}",
                P(sx * (L / 2 + t / 2), sy * (W / 2 + t / 2), (mh - c["mattress_t"]) / 2),
                (0.02, 0.02, (mh - c["mattress_t"]) / 2),
                "wood_finished",
                yaw,
            )
        frame = (P(0, 0, mh), yaw)
    elif kind == "changing":
        c = CHANGING
        h, w, l, eh, ew = c["pad_h"], c["w"], c["l"], c["edge_h"], c["edge_w"]
        s += _box(
            "changing_body", P(0, 0, (h - 0.04) / 2), (l / 2 + 0.04, w / 2 + 0.04, (h - 0.04) / 2), "wood_finished", yaw
        )
        s += _box("changing_pad", P(0, 0, h - 0.02), (l / 2, w / 2, 0.02), "foam", yaw, rgba="0.85 0.9 0.92 1")
        for i, sy in enumerate((-1, 1)):
            s += _box(
                f"changing_edge{i}",
                P(0, sy * (w / 2 - ew / 2), h + eh / 2),
                (l / 2, ew / 2, eh / 2),
                "foam",
                yaw,
                rgba="0.85 0.9 0.92 1",
            )
        frame = (P(0, 0, h), yaw)
    elif kind == "mat":
        c = MAT
        s += _box(
            "mat_foam",
            P(0, 0, c["t"] / 2),
            (c["size"] / 2, c["size"] / 2, c["t"] / 2),
            "foam",
            yaw,
            rgba="0.75 0.85 0.7 1",
        )
        frame = (P(0, 0, c["t"]), yaw)
    elif kind == "bed":
        c = BED
        s += _box(
            "bed_frame",
            P(0, 0, (c["top"] - c["mattress_t"]) / 2),
            (c["w"] / 2 + 0.03, c["l"] / 2 + 0.03, (c["top"] - c["mattress_t"]) / 2),
            "wood_finished",
            yaw,
        )
        s += _box(
            "bed_mattress",
            P(0, 0, c["top"] - c["mattress_t"] / 2),
            (c["w"] / 2, c["l"] / 2, c["mattress_t"] / 2),
            "mattress",
            yaw,
            rgba="0.9 0.9 0.92 1",
        )
        pw, pd, ph = c["pillow"]
        s += _box(
            "bed_pillow",
            P(0, c["l"] / 2 - pd / 2 - 0.05, c["top"] + ph / 2),
            (pw / 2, pd / 2, ph / 2),
            "foam",
            yaw,
            rgba="0.95 0.95 0.97 1",
        )
        frame = (
            P(0, 0, c["top"]),
            yaw,
        )  # sitting: the person sits at the -x long edge facing -x is set by the opening's yaw
    elif kind == "study":
        c = STUDY
        h, w, d = c["seat_h"], c["seat_w"], c["seat_d"]
        s += _box("study_seat", P(0, 0, h - 0.015), (w / 2, d / 2, 0.015), "plastic_hard", yaw, rgba="0.35 0.55 0.7 1")
        s += _box("study_column", P(0, 0, (h - 0.03) / 2), (0.025, 0.025, (h - 0.03) / 2), "painted_steel", yaw)
        s += _box("study_base", P(0, 0, 0.02), (0.25, 0.25, 0.02), "plastic_hard", yaw)
        a = np.radians(c["back_tilt_deg"])
        s += _box(
            "study_back",
            P(0, d / 2 + np.sin(a) * c["back_h"] / 2 + 0.02, h + 0.05 + np.cos(a) * c["back_h"] / 2),
            (w / 2, 0.012, c["back_h"] / 2),
            "plastic_hard",
            euler=(np.degrees(a), 0, yaw),
            rgba="0.35 0.55 0.7 1",
        )
        dy = (
            -d / 2 - c["desk_gap"] - c["desk_d"] / 2 + 0.10
        )  # the desk edge 4 cm in front of the seat front edge... overlapped by the knees
        s += _box(
            "study_desk",
            P(0, dy, c["desk_h"] - 0.012),
            (c["desk_w"] / 2, c["desk_d"] / 2, 0.012),
            "wood_finished",
            yaw,
            rgba="0.8 0.72 0.6 1",
        )
        for i, sx in enumerate((-1, 1)):
            s += _box(
                f"study_desk_side{i}",
                P(sx * (c["desk_w"] / 2 - 0.012), dy, (c["desk_h"] - 0.024) / 2),
                (0.012, c["desk_d"] / 2, (c["desk_h"] - 0.024) / 2),
                "wood_finished",
                yaw,
            )
        s += _box(
            "study_footrest",
            P(0, -d / 2 - 0.12, c["foot_h"] / 2),
            (0.22, c["foot_d"] / 2, c["foot_h"] / 2),
            "plastic_hard",
            yaw,
            rgba="0.5 0.5 0.52 1",
        )
        frame = (P(0, 0, h), yaw)
    elif kind == "glider":
        c = GLIDER
        h, w, d, ct = c["seat_h"], c["seat_w"], c["seat_d"], c["cushion_t"]
        base = h - ct
        uph = "0.78 0.74 0.68 1"
        s += _box(
            "glider_frame", P(0, 0.03, base - 0.025), (w / 2 + c["arm_w"], d / 2 + 0.05, 0.025), "wood_finished", yaw
        )
        for i, (sx, sy) in enumerate([(-1, -1), (1, -1), (-1, 1), (1, 1)]):
            s += _box(
                f"glider_leg{i}",
                P(sx * (w / 2 + c["arm_w"] - 0.03), sy * (d / 2 + 0.01), (base - 0.05) / 2),
                (0.022, 0.022, (base - 0.05) / 2),
                "wood_finished",
                yaw,
            )
        s += _box("glider_cushion", P(0, 0, base + ct / 2), (w / 2, d / 2, ct / 2), "foam", yaw, rgba=uph)
        a_ = np.radians(c["back_tilt_deg"])
        bh, bt = c["back_h"], c["back_t"]
        bc = P(0, d / 2 + bt / 2 + np.sin(a_) * bh / 2 - 0.01, h - 0.02 + np.cos(a_) * bh / 2)
        s += _box("glider_back", bc, (w / 2, bt / 2, bh / 2), "foam", euler=(np.degrees(a_), 0, yaw), rgba=uph)
        top = h + c["arm_h"]
        for i, sx in enumerate((-1, 1)):
            s += _box(
                f"glider_arm{i}",
                P(sx * (w / 2 + c["arm_w"] / 2), 0.03, (base - 0.05 + top) / 2),
                (c["arm_w"] / 2, d / 2 + 0.03, (top - base + 0.05) / 2),
                "foam",
                yaw,
                rgba=uph,
            )
        frame = (P(0, 0, h), yaw)
    elif kind == "u_pillow":
        # a U-shaped nursing pillow on the mat (about 0.50 x 0.45 m, 0.13 m tall, 0.10 m thick): back behind the sitting infant, arms
        # along her sides
        c, t, hgt = U_PILLOW, U_PILLOW["t"], U_PILLOW["h"]
        z0 = MAT["t"] + hgt / 2
        s += _box(
            "u_pillow_back", P(0, c["back_y"], z0), (c["w"] / 2, t / 2, hgt / 2), "foam", yaw, rgba="0.92 0.86 0.78 1"
        )
        for i, sx in enumerate((-1, 1)):
            s += _box(
                f"u_pillow_arm{i}",
                P(sx * (c["w"] / 2 - t / 2), c["back_y"] - c["l"] / 2, z0),
                (t / 2, c["l"] / 2 - t / 2, hgt / 2),
                "foam",
                yaw,
                rgba="0.92 0.86 0.78 1",
            )
        frame = (P(0, 0, MAT["t"]), yaw)
    elif kind == "rug":
        c = RUG
        s += _box(
            "rug_pile",
            P(0, 0, c["t"] / 2),
            (c["size"] / 2, c["size"] / 2, c["t"] / 2),
            "fabric",
            yaw,
            rgba="0.7 0.6 0.5 1",
        )
        frame = (P(0, 0, c["t"]), yaw)
    else:
        raise KeyError(kind)
    return s, frame


# S06's basket (wicker_basket_flat): footprint 0.384 x 0.293 m, rim 0.119 m, 0.6 kg, with 0.72 kg of folded infant garments in it;
# the long side runs across her (its handles, on the short ends, at her sides)
HAMPER = dict(w=0.384, d=0.293, h=0.119, t=0.016, mass=0.60, load=0.72)


HAMPER_HANDLES = {
    "handle_l": (-0.181, 0.0, 0.108),
    "handle_r": (0.180, 0.0, 0.108),
}  # S06's frames (object frame), 1 cm below the rim
HAMPER_HOLE = (
    0.055,
    0.080,
    0.110,
)  # each handle a hole through the short wall (11 x 3 cm, a hand fits): half-width, bottom, top (m); the rail above it


def _short_wall(name, x, t, half_y, mass):
    """A short end wall of the hamper with its handle hole: a lower panel, two jambs beside the hole and the rail above it."""
    c = HAMPER
    hy, z0, z1 = HAMPER_HOLE
    h = c["h"]
    rgba = 'rgba="0.72 0.6 0.42 1" friction="0.9 0.005 0.0001"'
    jy = (half_y - hy) / 2
    parts = [
        (f"{name}", (t / 2, half_y, z0 / 2), (x, 0.0, z0 / 2)),
        (f"{name}_jamb0", (t / 2, jy, (z1 - z0) / 2), (x, -(hy + jy), (z0 + z1) / 2)),
        (f"{name}_jamb1", (t / 2, jy, (z1 - z0) / 2), (x, hy + jy, (z0 + z1) / 2)),
        (f"{name}_rail", (t / 2, half_y, (h - z1) / 2), (x, 0.0, (z1 + h) / 2)),
    ]
    m = mass / len(parts)
    return "".join(
        f'<geom name="{n}" type="box" size="{s[0]} {s[1]} {s[2]}" pos="{p[0]} {p[1]} {p[2]}" mass="{m:.4f}" {rgba}/>'
        for n, s, p in parts
    )


def object_xml(name):
    """A free object of an opening (body <name>_root, free joint <name>_free). hamper: open box (bottom and four walls) and a soft
    heap of laundry inside; its frame at the centre of the bottom's underside."""
    if name != "hamper":
        raise KeyError(name)
    c = HAMPER
    w, dd, hh_, t = c["w"] / 2, c["d"] / 2, c["h"], c["t"]
    mw = c["mass"] * 0.7 / 4
    g = (
        f'<geom name="hamper_bottom" type="box" size="{w} {dd} {t / 2}" pos="0 0 {t / 2}" mass="{c["mass"] * 0.3:.3f}" rgba="0.72 0.6 0.42 1" friction="0.9 0.005 0.0001"/>'
        f'<geom name="hamper_wall_f" type="box" size="{w} {t / 2} {hh_ / 2}" pos="0 {-dd + t / 2} {hh_ / 2}" mass="{mw:.3f}" rgba="0.72 0.6 0.42 1" friction="0.9 0.005 0.0001"/>'
        f'<geom name="hamper_wall_b" type="box" size="{w} {t / 2} {hh_ / 2}" pos="0 {dd - t / 2} {hh_ / 2}" mass="{mw:.3f}" rgba="0.72 0.6 0.42 1" friction="0.9 0.005 0.0001"/>'
    )
    g += (
        "".join(_short_wall(f"hamper_wall_{n}", sx * (w - t / 2), t, dd - t, mw) for n, sx in (("l", -1.0), ("r", 1.0)))
        + "".join(
            f'<site name="hamper_{n}" pos="{p[0]} {p[1]} {p[2]}" size="0.006"/>' for n, p in HAMPER_HANDLES.items()
        )
        + f'<geom name="hamper_laundry" type="ellipsoid" size="{w - 2 * t} {dd - 2 * t} {hh_ * 0.42}" pos="0 0 {t + hh_ * 0.42}" mass="{c["load"]:.3f}" rgba="0.85 0.86 0.9 1" contype="0" conaffinity="0"/>'
    )
    return f'<body name="hamper_root" pos="0 0.6 0.3"><freejoint name="hamper_free"/>{g}</body>'


class Obj:
    """A free object of an opening, with the root interface the carrying code uses for people (prefix, root_adr, set_root)."""

    def __init__(self, model, data, name):
        self.model, self.data, self.name, self.prefix = model, data, name, name + "_"
        self.root_adr = int(model.jnt_qposadr[model.joint(name + "_free").id])
        self.dof_adr = int(model.jnt_dofadr[model.joint(name + "_free").id])
        self.body_id = model.body(name + "_root").id

    def set_root(self, pos=None, rot=None):
        q = self.data.qpos
        if pos is not None:
            q[self.root_adr : self.root_adr + 3] = pos
        if rot is not None:
            q[self.root_adr + 3 : self.root_adr + 7] = rot.as_quat(scalar_first=True)
        mujoco.mj_kinematics(self.model, self.data)

    def geoms(self):
        return [g for g in range(self.model.ngeom) if int(self.model.geom_bodyid[g]) == self.body_id]


FLOOR = '<geom name="floor" type="plane" pos="0 0 0" size="6 6 0.1" group="3" friction="0.35 0.005 0.0001"/>'

# ---------------------------------------------------------------------------------------------------------------------------------
# Posing. Angles as for Human.set_pose (degrees about the parent's x, y, z; symmetric bones written once, mirrored for .R).
# Anny: z up, the person faces -y, left is +x. Hip flexion is negative x on upperleg01, knee flexion positive x on lowerleg01.
STAND = {
    "upperleg01": (1, 0, 0),
    "lowerleg01": (-2, 0, 0),
    "foot": (0, 0, 0),
    "neck01": (-4, 0, 0),
}  # knees straight against their extension stop (locked, as people stand)
SIT = {
    "spine05": (2, 0, 0),
    "spine03": (4, 0, 0),
    "spine01": (4, 0, 0),
    "neck01": (-6, 0, 0),
    "upperleg01": (-84, 0, 0),
    "lowerleg01": (84, 0, 0),
    "foot": (-2, 0, 0),
}
SIT_SOFA = {
    "spine05": (-4, 0, 0),
    "spine03": (2, 0, 0),
    "spine01": (4, 0, 0),
    "neck01": (6, 0, 0),
    "upperleg01": (-96, 0, 0),
    "lowerleg01": (86, 0, 0),
    "foot": (-2, 0, 0),
}
KNEEL = {
    "spine05": (2, 0, 0),
    "spine03": (3, 0, 0),
    "spine01": (3, 0, 0),
    "neck01": (8, 0, 0),
    "upperleg01": (-14, 0, -6),
    "lowerleg01": (96, 0, 0),
    "foot": (-52, 0, 0),
}
# infant supine: arms up and out with flexed elbows, hips flexed, abducted and turned out with the knees bent (the relaxed supine
# posture of a healthy infant, "frog legs")
BABY_SUPINE = {"neck01": (4, 0, 0), "upperleg01": (-48, 0, -26), "lowerleg01": (62, 0, 0), "foot": (-10, 0, 0)}
CROSS_LEGGED = {
    "spine05": (6, 0, 0),
    "spine03": (6, 0, 0),
    "spine01": (4, 0, 0),
    "neck01": (-6, 0, 0),
    "upperleg01.L": (-72, 0, -38),
    "upperleg01.R": (-72, 0, 38),
    "lowerleg01": (122, 0, 0),
    "foot": (-20, 0, 0),
}
# cross-legged on the floor, set directly on the hinges (degrees by axis; the Euler table above could not express the abducted and
# outward-turned hips and came out as a squat): hips flexed, abducted and turned out, knees fully bent, the right shin in front of
# the left
# Within these bodies' ranges of motion (hip abduction <= 40, outward rotation <= 35.6, knee <= 127.6 deg) a cross-legged seat has
# the pelvis rolled back (CROSS_TILT) with the knees high and the shins crossed close in front; the spine curves forward so the
# trunk is upright. The hip flexion is searched per body so the buttocks and the crossed feet reach the floor together
# (_cross_legs).
CROSS_TILT = -26.0
CROSS_TRUNK = {"spine05": (18, 0, 0), "spine03": (26, 0, 0), "spine01": (16, 0, 0), "neck01": (-20, 0, 0)}
CROSS_HINGES = {
    "upperleg01.L": dict(flex=112, abd=40, rot=-35),
    "upperleg01.R": dict(flex=118, abd=38, rot=-35),
    "lowerleg01.L": dict(flex=126),
    "lowerleg01.R": dict(flex=124),
    "foot.L": dict(tc=-50, st=16),
    "foot.R": dict(tc=-50, st=16),
}
# The child cross-legged (with the child's own range of motion, household.CLINICAL: hip abduction to 48 deg, external
# rotation to 45 deg, knee to 145 deg): the pelvis rolled back less, hips abducted and turned out further, knees fully bent, the
# shins crossed low in front, the feet under the opposite knees.
CROSS_TILT_CHILD = (
    -2.0
)  # nearly upright: at -12 deg he rolled back, at +4 he fell forward; the hands on the knees (held arms,
#                                  hold_arms) brace the trunk on the knees and shins, as a child sitting like this does
CROSS_TRUNK_SOFA = {
    "spine05": (2, 0, 0),
    "spine03": (4, 0, 0),
    "spine01": (4, 0, 0),
    "neck01": (8, 0, 0),
}  # back against the sofa
CROSS_ARMS_CHILD = "knees"  # "knees": hands resting on the knees; "floor_back": propped on both hands behind the hips
CROSS_HANDS_CHILD = (0.17, 0.10, 0.028)  # floor_back: wrist out from the pelvis, back from it, above the floor (m)
CROSS_TRUNK_CHILD = {"spine05": (12, 0, 0), "spine03": (16, 0, 0), "spine01": (10, 0, 0), "neck01": (-16, 0, 0)}
CROSS_HINGES_CHILD = {
    "upperleg01.L": dict(flex=98, abd=46, rot=-43),
    "upperleg01.R": dict(flex=102, abd=45, rot=-43),
    "lowerleg01.L": dict(flex=138),
    "lowerleg01.R": dict(flex=135),
    "foot.L": dict(tc=-35, st=12),
    "foot.R": dict(tc=-35, st=12),
}
# kneeling sitting back on the heels (kneel_mat): knees at 140 deg, hips at 50 deg (thighs about 40 deg below horizontal), ankles
# pointed so the insteps lie on the floor
KNEEL_SIT_TRUNK = {"spine05": (2, 0, 0), "spine03": (3, 0, 0), "spine01": (3, 0, 0), "neck01": (6, 0, 0)}
KNEEL_SIT_HINGES = {
    "upperleg01.L": dict(flex=50, abd=4),
    "upperleg01.R": dict(flex=50, abd=4),
    "lowerleg01.L": dict(flex=140),
    "lowerleg01.R": dict(flex=140),
    "foot.L": dict(tc=-45),
    "foot.R": dict(tc=-45),
}
# the baby sitting on the mat (mat_sitting): pelvis upright, trunk a little forward, legs in a wide V with the knees bent and
# turned out, the hands set on the thighs; they settle onto the nursing pillow's arms
BABY_SIT_TILT = -12.0  # leaning back into the nursing pillow
BABY_SIT_TRUNK = {"spine05": (4, 0, 0), "spine03": (6, 0, 0), "spine01": (4, 0, 0), "neck01": (-10, 0, 0)}
BABY_SIT_HINGES = {
    "upperleg01.L": dict(flex=82, abd=34, rot=-25),
    "upperleg01.R": dict(flex=82, abd=34, rot=-25),
    "lowerleg01.L": dict(flex=40),
    "lowerleg01.R": dict(flex=40),
    "foot.L": dict(tc=-10),
    "foot.R": dict(tc=-10),
}
BABY_SIT_ALONG = 0.45  # hands set on the thighs this far from hip to knee (at 0.6 the right hand settled on the pillow
# arm's edge, not a stable rest: the robustness check failed)
# sitting on the floor with the legs out in front in a loose V, knees a little bent, hands on the thighs (a child playing on the rug)
FLOOR_V_TRUNK = {"spine05": (2, 0, 0), "spine03": (4, 0, 0), "spine01": (4, 0, 0), "neck01": (-4, 0, 0)}
FLOOR_V_HINGES = {
    "upperleg01.L": dict(flex=84, abd=24, rot=-12),
    "upperleg01.R": dict(flex=82, abd=22, rot=-10),
    "lowerleg01.L": dict(flex=24),
    "lowerleg01.R": dict(flex=16),
    "foot.L": dict(tc=-22),
    "foot.R": dict(tc=-20),
}
LIE_BACK = {"neck01": (6, 0, 0), "upperleg01": (-4, 0, -4), "lowerleg01": (6, 0, 0), "foot": (-25, 0, 0)}
DESK = {
    "spine05": (6, 0, 0),
    "spine03": (8, 0, 0),
    "spine01": (8, 0, 0),
    "neck01": (8, 0, 0),
    "upperleg01": (-84, 0, -4),
    "lowerleg01": (78, 0, 0),
    "foot": (-2, 0, 0),
}
# comfort: the supine infant's hips set per side - flexed, opened and a little turned out (BABY_SUPINE's Euler legs left
# one hip adducted at its stop)
# frog legs (an 8-month-old's own range, household.CLINICAL: abduction grows with flexion, external rotation 65): the thighs
# flexed, opened and turned out so their outer sides lie towards the mat, the knees bent, the soles turned towards each other
BABY_SUPINE_HIPS = {
    f"{b}.{s}": v
    for s in "LR"
    for b, v in (("upperleg01", dict(flex=60, abd=55, rot=-40)), ("lowerleg01", dict(flex=95)), ("foot", dict(tc=-10)))
}
BED_LYING_FORE = (
    0.7,
    0.0,
    -0.7,
)  # bed_lying: the forearm out along the mattress beside his hip, elbow bent about 40 deg (straight, it settled at -4)
BABY_LAP = {
    "spine05": (6, 0, 0),
    "spine03": (6, 0, 0),
    "spine01": (4, 0, 0),
    "neck01": (-6, 0, 0),
    "upperleg01": (-82, 0, -16),
    "lowerleg01": (52, 0, 0),
    "foot": (-6, 0, 0),
}

# nursing glider: reclined against the back cushion (the root turned back 12 deg), hips and knees about 90 deg, feet flat
SIT_GLIDER = {
    "spine05": (-2, 0, 0),
    "spine03": (2, 0, 0),
    "spine01": (4, 0, 0),
    "neck01": (10, 0, 0),
    "upperleg01": (-90, 0, 2),
    "lowerleg01": (86, 0, 0),
    "foot": (-4, 0, 0),
}
# a child on a deep sofa: back against the back cushion, legs out along the seat (knees slightly bent)
SIT_SOFA_CHILD = {
    "spine05": (-2, 0, 0),
    "spine03": (2, 0, 0),
    "spine01": (4, 0, 0),
    "neck01": (8, 0, 0),
    "upperleg01": (-78, 0, -4),
    "lowerleg01": (12, 0, 0),
    "foot": (12, 0, 0),
}

# name: dict(roles, posture, furniture [(kind, at, yaw)], support (furniture kind or "floor"), pose(fn name)
ADULTS = ("mother",)
CHANGING_TABLE_Y = (
    -0.50
)  # changing_hand: the changing table's centre this far in front of her (her hand on the baby's belly)
# hold_legs: the leg bones whose spring zeros stay at the posed angles while settling (True: the knees and ankles, a crossed sit)
INFANT_LEGS = ("upperleg01", "lowerleg01", "foot")
# the sleeping infant's arms (the lying frame: x out to its side, z towards its head): the upper arms raised beside the head,
# the forearms folded back towards the crown, hands by the ears (the common "hands up" sleep posture of infants)
# (upper arm about 95 deg from the trunk: raised further, 110 deg, it went past the infant's comfortable shoulder elevation)
CRIB_UPPER = (0.9, 0.0, 0.15)
CRIB_FORE = (-0.35, 0.15, 0.9)
# awake on the play mat: the upper arms out and a little up off the mat, elbows bent about 100 deg, hands up by the chest and the
# face (not the starfish of straight arms out to the sides; y is towards the mat, so -y lifts the arm)
MAT_UPPER = (0.8, -0.25, -0.1)
MAT_FORE = (-0.3, -0.55, 0.75)
# seated on the chair, the child's knee joints this far (m) in front of the seat's front edge (his thighs are shorter than the seat).
# A narrow window for the slimmer 25.5 kg body: 0.035 laid his thick calf block 30 mm into the seat's edge (popped him off the
# front), 0.055 sat him too far out, 0 jammed the calves under the edge; 0.015 settles (sit_chair and sit_chair_rx)
CHILD_KNEE_CLEAR = 0.015
# kneeling at the crib: each hand on the rail this far (m) outside its shoulder
KNEEL_CRIB_HAND_OUT = 0.05


def _hold_legs_rec(v):
    """The record's hold_legs: None, true (knees and ankles) or the list of held leg bones."""
    return None if not v else (True if v is True else list(v))


OPENINGS = {
    "stand": dict(roles=ADULTS + ("child",), posture="m_stand", furniture=[], support="floor"),
    "sit_chair": dict(
        roles=ADULTS + ("child",), posture="m_sit", furniture=[("chair", (0.0, 0.0), 0.0)], support="chair"
    ),
    "sit_sofa": dict(
        roles=ADULTS + ("child",), posture="m_sit_sofa", furniture=[("sofa", (0.0, 0.0), 0.0)], support="sofa"
    ),
    "kneel_crib": dict(
        roles=ADULTS,
        posture="m_kneel",
        furniture=[("crib", (0.0, -0.62), 0.0)],
        support="floor",
        kept_mm=120.0,  # the man's hips sink about 10 cm back towards his heels as he settles against the rail
        hold_arms=("L", "R"),
    ),  # hands on the rail held there (with her wider shoulders, released arms folded to the elbow stop)
    # the supine infant holds its hips and knees flexed by its own tone (an 8-month-old's physiological flexion posture): its leg
    # springs keep their posed zeros (hold_legs with the hips; INFANT_LEGS) instead of being re-zeroed where gravity let the legs fall
    "crib": dict(
        roles=("baby",), posture="m_lie", furniture=[("crib", (0.0, 0.0), 0.0)], support="crib", hold_legs=INFANT_LEGS
    ),
    "changing": dict(
        roles=("baby",),
        posture="m_lie",
        furniture=[("changing", (0.0, 0.0), 0.0)],
        support="changing",
        hold_legs=INFANT_LEGS,
    ),
    "mat": dict(
        roles=("baby",), posture="m_lie", furniture=[("mat", (0.0, 0.0), 0.0)], support="mat", hold_legs=INFANT_LEGS
    ),
    # kneeling sitting back on her heels at the play mat (she sits back about 10 cm further onto her heels as she settles)
    "kneel_mat": dict(
        roles=ADULTS, posture="m_kneel", furniture=[("mat", (0.0, -0.75), 0.0)], support="floor", kept_mm=130.0
    ),
    "bed_edge": dict(roles=ADULTS + ("child",), posture="m_sit", furniture=[("bed", (0.0, 0.0), 90.0)], support="bed"),
    "bed_lying": dict(roles=("child",), posture="m_lie", furniture=[("bed", (0.0, 0.0), 0.0)], support="bed"),
    "desk": dict(roles=("child",), posture="m_sit", furniture=[("study", (0.0, 0.0), 0.0)], support="study"),
    # the child cross-legged on the rug (with his own range of motion, CROSS_HINGES_CHILD)
    "floor_cross": dict(
        roles=("child",), posture="m_sit", furniture=[("rug", (0.0, 0.0), 0.0)], support="rug", hold_arms=("L", "R")
    ),
    # the child sitting on the rug, legs out in front (cross-legged is beyond the shared joint ranges: see CROSS_TILT)
    "floor_sit": dict(roles=("child",), posture="m_sit", furniture=[("rug", (0.0, 0.0), 0.0)], support="rug"),
    # the carer sitting cross-legged on the play mat, near its back edge, facing the middle of the mat
    "mat_sit": dict(roles=("mother",), posture="m_sit", furniture=[("mat", (0.0, 0.0), 0.0)], support="mat"),
    # the baby sitting on the play mat (S06; an 8-month-old sits on its own): legs out in a wide V, trunk a little forward, both
    # hands on the mat between the knees (the tripod sit of infants learning to sit)
    # supported in a U-shaped nursing pillow (an 8-month-old sitting on her own has no passive balance: free, she fell over in every
    # trial); hands on her thighs
    "mat_sitting": dict(
        roles=("baby",),
        posture="m_sit",
        furniture=[("mat", (0.0, 0.0), 0.0), ("u_pillow", (0.0, 0.0), 0.0)],
        support="mat",
    ),
    # the child kneeling sitting back on his heels on the rug (S05 #8 fallback for cross-legged), hands on his thighs
    "kneel_rug": dict(
        roles=("child",), posture="m_kneel", furniture=[("rug", (0.0, 0.0), 0.0)], support="rug", kept_mm=130.0
    ),
    # the carer alone in the nursing glider, forearms on the armrests
    "glider": dict(roles=("mother",), posture="m_sit", furniture=[("glider", (0.0, 0.0), 0.0)], support="glider"),
    # carer standing at the changing table with the left hand on the baby's belly
    "changing_hand": dict(
        roles=("mother", "baby"),
        posture=("m_stand", "m_lie"),
        furniture=[("changing", (0.0, CHANGING_TABLE_Y), 0.0)],
        support="floor",
        pair=True,
        kept_mm=130.0,
    ),  # she settles leaning over the table edge (head about 11 cm lower)
    # infant held seated on the carer's lap, leaning back against her, her arms around it; the carer sits in the nursing glider
    "lap": dict(
        roles=("mother", "baby"),
        posture=("m_sit", "m_lap"),
        furniture=[("glider", (0.0, 0.0), 0.0)],
        support="glider",
        pair=True,
    ),
}
# Standing holds (S06): the carer standing with the baby held upright against her left shoulder - the baby sits on her
# left forearm (carrying tone, CARRY_K) and leans into her chest - and her right hand on its back (standing_shoulder) or free and
# palm up to receive (standing_shoulder_rx).
OPENINGS["standing_shoulder"] = dict(
    roles=("mother", "baby"),
    posture=("m_stand", "m_lap"),
    furniture=[],
    support="floor",
    pair=True,
    carry_arms=("L",),
    hold_arms=("R",),
    hold_role="mother",
    hold_legs=True,
    grip=("mother", "lowerarm01.L", "baby", "root"),
    kept_mm=130.0,
)
OPENINGS["standing_shoulder_rx"] = dict(
    OPENINGS["standing_shoulder"],
    base="standing_shoulder",
    hold_arms=(),
    free_hand="R",
    receive=dict(side="R", how=None, who=("mother",)),
)

# floor_cross_sofa: the child cross-legged on the rug, leaning back against the front of the sofa behind him (S03, S05: a child
# sitting on the floor in front of the sofa or the bed); his hands on his knees. Recorded in the sofa's frame (seat top centre).
OPENINGS["floor_cross_sofa"] = dict(
    roles=("child",),
    posture="m_sit",
    furniture=[("rug", (0.0, 0.0), 0.0), ("sofa", (0.0, 0.50), 0.0)],
    support="sofa",
    pose_frame="rug",
    base="floor_cross",
    back_to="sofa",
    cross_tilt=-6.0,
    hold_arms=("L", "R"),
    hold_legs=True,
    kept_mm=130.0,
    legs_kept_deg=30.0,
    grip=[(None, None, "child", "root")],
)

# glider_shoulder (the seated hold, S06 #2's fallback): the carer in the nursing glider, the baby sitting on her lap facing her,
# upright against her chest, its head at her left shoulder; her left hand on its bottom and lower back, her right hand on its upper
# back (glider_shoulder_rx: her right hand free, palm up in front of her). The held-baby grip as standing_shoulder.
OPENINGS["glider_shoulder"] = dict(
    roles=("mother", "baby"),
    posture=("m_sit", "m_lap"),
    furniture=[("glider", (0.0, 0.0), 0.0)],
    support="glider",
    pair=True,
    hold_arms=("L", "R"),
    hold_role="mother",
    grip=("mother", "lowerarm01.L", "baby", "root"),
    kept_mm=130.0,
    resettles=6,
)
# glider_shoulder_rx (S06): the baby held against her chest by her left arm alone - the forearm under its
# bottom and the hand spread on its lower back (two grips) - leaning into her, its head at her left shoulder; her right hand resting
# on her right thigh, palm down and relaxed (a palm turned up there read as a broken arm), ready to take something
OPENINGS["glider_shoulder_rx"] = dict(
    OPENINGS["glider_shoulder"],
    base="glider_shoulder",
    hold_arms=("L",),
    free_hand="R",
    grip=[("mother", "lowerarm01.L", "baby", "root"), ("mother", "wrist.L", "baby", "spine05")],
    receive=dict(side="R", how=None, who=("mother",), arms={"R": ("lap_mid", "down", "relaxed")}),
)

# standing_hip: the baby astride her left hip, facing her side, her left forearm under its bottom and round it; her right arm hangs
# free (standing_hip_rx: palm up in front of her, as standing_shoulder_rx). standing_basket: a laundry basket (HAMPER, a free body)
# held in front of her hips on both palms, its back wall against her.
OPENINGS["standing_hip"] = dict(
    roles=("mother", "baby"),
    posture=("m_stand", "m_lap"),
    furniture=[],
    support="floor",
    pair=True,
    carry_arms=("L",),
    hold_arms=(),
    hold_role="mother",
    hold_legs=True,
    grip=("mother", "lowerarm01.L", "baby", "root"),
    kept_mm=130.0,
)
OPENINGS["standing_hip_rx"] = dict(
    OPENINGS["standing_hip"], base="standing_hip", free_hand="R", receive=dict(side="R", how=None, who=("mother",))
)
OPENINGS["standing_basket"] = dict(
    roles=("mother",),
    posture="m_stand",
    furniture=[],
    support="floor",
    carry_arms=("L", "R"),
    objects=("hamper",),
    kept_mm=130.0,
    object_kept_mm=250.0,
    grip=[("mother", "wrist.L", "obj:hamper", None), ("mother", "wrist.R", "obj:hamper", None)],
    max_grasp_err_mm=10.0,
)

# Receive variants (demo tasks end by handing something to a person). The base opening, then the right arm in
# a receiving posture with the palm up (handover.palm_up), held by active tone (handover.hold_arm; its joints keep their posed spring
# zero in settle2). how (receive_arm): "forward" the forearm held out in front (standing, at the changing table, seated without
# armrests); "armrest" the forearm resting on the armrest, the open hand just past its front end; "side" lying, the arm out on the
# mattress beside the body. who: the role that receives (the baby never does).
RECEIVE = {
    "stand_rx": ("stand", ("mother", "child"), "forward"),
    "glider_rx": ("glider", ("mother",), "armrest"),
    "lap_rx": ("lap", ("mother",), "armrest"),  # with the cross hold (lap_hold below)
    "sit_chair_rx": ("sit_chair", ("child",), "forward"),
    "bed_edge_rx": ("bed_edge", ("child",), "forward"),
    "bed_lying_rx": ("bed_lying", ("child",), "side"),
}
RECEIVE_SIDE = "R"
# Arm-preset variants (the posture library): the base opening with each listed arm placed
# {side: (place, palm, fingers)} by pose_arms (places: member_arm_target; palm up / down / medial; fingers None, cupped, grip).
ARM_VARIANTS = {
    # the child (S05, S03)
    "stand_hook_rx": ("stand", ("child",), {"R": ("hook", "up", "cupped")}),
    "stand_arms_back": ("stand", ("child",), {"L": ("back_out", "medial", None), "R": ("back_out", "medial", None)}),
    "desk_both": ("desk", ("child",), {"L": ("surface", "down", None), "R": ("surface", "down", None)}),
    "bed_lying_sides": ("bed_lying", ("child",), {"L": ("side_down", "down", None), "R": ("side_down", "down", None)}),
    "bed_edge_cupped": ("bed_edge", ("child",), {"L": ("lap_mid", "up", "cupped"), "R": ("lap_mid", "up", "cupped")}),
    "sit_chair_knees_up": ("sit_chair", ("child",), {"L": ("knee", "up", None), "R": ("knee", "up", None)}),
    "floor_cross_rx": ("floor_cross", ("child",), {"R": ("knee_top", "up", None)}),
    # the adult (S03 sofa; S06)
    "sit_sofa_thighs": ("sit_sofa", ("mother",), {"L": ("knee", "down", None), "R": ("knee", "down", None)}),
    # at the changing table, left hand on the baby, right hand open palm up beside the pad just past its raised front edge (S06 #7)
    "changing_rx": ("changing_hand", ("mother",), {"R": ("beside_pad", "up", "receive")}),
}
for _name, (_base, _who, _how) in RECEIVE.items():
    _spec = dict(OPENINGS[_base], base=_base, receive=dict(side=RECEIVE_SIDE, how=_how, who=_who))
    if not _spec.get("pair"):
        _spec["roles"] = _who
    OPENINGS[_name] = _spec
OPENINGS["lap_rx"]["lap_hold"] = "cross"
for _name, (_base, _who, _arms) in ARM_VARIANTS.items():
    _spec = dict(OPENINGS[_base], base=_base, receive=dict(side=RECEIVE_SIDE, how=None, arms=_arms, who=_who))
    if not _spec.get("pair"):
        _spec["roles"] = _who
    OPENINGS[_name] = _spec


def base_of(opening):
    return OPENINGS[opening].get("base", opening)


def _yaw(h, yaw_deg, extra=None):
    rot = R.from_euler("z", yaw_deg, degrees=True)
    return rot * extra if extra is not None else rot


def _hands_on_thighs(h, along=0.62, inset=0.0):
    """Seated: upper arms hanging slightly forward, forearms forward and down until the wrists are just above the thighs (no inverse
    kinematics: reaching for a point on a narrow lap brought the two hands together, and released interlocked they threw the body)."""
    hipL, kneeL = h.world_pos("upperleg01.L"), h.world_pos("lowerleg01.L")
    rad = h.capsules["upperleg01.L"][2]
    tgt_z = float((hipL + along * (kneeL - hipL))[2] + rad + 0.03)
    frame = h.world_rot("spine05")
    best = None
    for k in np.linspace(-0.2, 1.6, 37):
        h.arms(upper=(0.16, -0.30, -1.0), fore=(0.10, -1.0, -k), frame=frame)
        z = 0.5 * (h.world_pos("wrist.L")[2] + h.world_pos("wrist.R")[2])
        if best is None or abs(z - tgt_z) < best[0]:
            best = (abs(z - tgt_z), k)
    h.arms(upper=(0.16, -0.30, -1.0), fore=(0.10, -1.0, -best[1]), frame=frame)


def pose_member(h, opening, frame, partner=None):
    """Kinematic pose of member h for the opening (before any physics): joint angles, root orientation and an approximate root
    position on the support (the physics lowers it exactly). frame: (support point, yaw deg)."""
    p, yaw = np.asarray(frame[0], float), float(frame[1])
    from . import hands

    h.reset_pose()
    for side in "LR":
        hands.relax(h, side)
    up = R.from_euler("z", yaw, degrees=True)
    if opening == "stand":
        h.set_root(pos=[p[0], p[1], 1.0], rot=up)
        _set_pose(h, dict(STAND, neck01=(-8, 0, 0)))
        _lock_knees(h)
        _set_hinges(h, {f"upperleg01.{s}": dict(flex=-3.0, abd=1.5, rot=0.0) for s in "LR"})
        h.arms(upper=(0.26, -0.04, -1), fore=(0.10, -0.28, -1))
        _level_feet(h)
        h.balance_frac = 0.31 if h.role == "mother" else 0.45
        h.balance_err = _balance_stance(h, yaw, h.balance_frac)
        h.rest_on(p[2] + 0.004, names=["foot"])
    elif opening in ("glider", "lap", "glider_shoulder") and h.role != "baby":
        c = GLIDER
        h.set_root(pos=[p[0], p[1], 1.0], rot=up * R.from_euler("x", -12, degrees=True))
        _set_pose(h, SIT_GLIDER)
        _seat(h, p[2], p[1] + c["seat_d"] / 2, gap=0.03)
        _feet_down(h, p[2] - c["seat_h"])
        if opening == "glider":  # hands resting on the thighs (fingers draped over the soft armrest edge crept)
            _hands_on_thighs(h, along=0.6)
    elif opening == "sit_chair" and h.role != "baby":
        c = CHAIR
        h.set_root(pos=[p[0], p[1], 1.0], rot=up)
        _set_pose(h, SIT)
        _seat(h, p[2], p[1] + c["seat_d"] / 2)
        if (
            h.role == "child"
        ):  # thighs shorter than the seat: sit forward so the backs of the knees clear the front edge by 3.5 cm
            q = h.data.qpos[h.root_adr : h.root_adr + 3].copy()
            q[1] += (p[1] - c["seat_d"] / 2 - CHILD_KNEE_CLEAR) - h.world_pos("lowerleg01.L")[1]
            h.set_root(pos=q)
            h.rest_on(p[2] + 0.004, names=["upperleg01", "root", "spine05"])
        _feet_down(h, p[2] - CHAIR["seat_h"])
        if opening == "sit_chair":
            _hands_on_thighs(h)
    elif opening == "sit_sofa" and h.role == "child":
        c = SOFA
        h.set_root(pos=[p[0], p[1], 1.0], rot=up * R.from_euler("x", -10, degrees=True))
        _set_pose(h, SIT_SOFA_CHILD)
        _seat(h, p[2], p[1] + c["seat_d"] / 2, gap=0.075)
        h.rest_on(p[2] + 0.004, names=["upperleg01", "root", "spine05", "lowerleg01", "foot"])
        _hands_on_thighs(h, along=0.5)
    elif opening == "sit_sofa":
        c = SOFA
        h.set_root(pos=[p[0], p[1], 1.0], rot=up * R.from_euler("x", -10, degrees=True))
        _set_pose(h, SIT_SOFA)
        _seat(h, p[2], p[1] + c["seat_d"] / 2, gap=0.03)
        _feet_down(h, p[2] - SOFA["seat_h"])
        _hands_on_thighs(h, along=0.55)
    elif opening == "kneel_crib":
        h.set_root(pos=[p[0], p[1], 1.0], rot=up)
        _set_pose(h, KNEEL)
        h.rest_on(p[2] + 0.004, names=["lowerleg01"])
        rail_y = -0.62 + CRIB["in_w"] / 2 + CRIB["rail_t"] / 2
        sh = h.world_pos("upperarm01.L")
        for s, sx in (("L", 1.0), ("R", -1.0)):
            tgt = np.array([sx * (abs(sh[0]) + KNEEL_CRIB_HAND_OUT), rail_y + 0.035, CRIB["rail_top"] + 0.03])
            h.reach(s, tgt, pole=(sx * 1.0, 0.5, -0.8))
    elif opening in ("kneel_mat", "kneel_rug"):
        # kneeling sitting back on the heels (S06): shins and insteps flat on the floor, buttocks over the heels, trunk upright,
        # hands on the thighs; the shins give a long base (an upright kneel topples). Needs the adult's own knee range
        # (household.CLINICAL: 145 deg)
        h.set_root(pos=[p[0], p[1], 1.0], rot=up)
        _set_pose(h, KNEEL_SIT_TRUNK)
        _set_hinges(h, KNEEL_SIT_HINGES)
        v = h.world_pos("foot.L") - h.world_pos("lowerleg01.L")
        Rv = up.inv().apply(v)
        th = np.arctan2(-Rv[2], Rv[1])  # turn about the person's x so the shin lies level, pointing back
        h.set_root(rot=up * R.from_euler("x", th))
        h.rest_on(p[2] + 0.004, names=["lowerleg01", "foot"])
        _hands_on_thighs(h, along=0.6)
    elif opening == "bed_edge":
        h.set_root(pos=[p[0], p[1], 1.0], rot=R.from_euler("z", 0, degrees=True))
        _set_pose(h, SIT)
        h.set_root(pos=[p[0], p[1] - BED["w"] / 2 + 0.16, 1.0])
        if h.role == "child":  # a child sits well back: the backs of the knees 4 cm past the edge
            q = h.data.qpos[h.root_adr : h.root_adr + 3].copy()
            q[1] += (p[1] - BED["w"] / 2 - 0.04) - h.world_pos("lowerleg01.L")[1]
            h.set_root(pos=q)
        h.rest_on(p[2] + 0.006, names=["upperleg01", "root", "spine05"])
        _feet_down(h, 0.0)
        _hands_on_thighs(h)
    elif opening == "desk":
        c = STUDY
        h.set_root(pos=[p[0], p[1], 1.0], rot=up)
        _set_pose(h, DESK)
        _seat(h, p[2], p[1] + c["seat_d"] / 2)
        _feet_down(h, c["foot_h"])
        sh = h.world_pos("upperarm01.L")
        for s_, sx in (("L", 1.0), ("R", -1.0)):  # forearms on the desk top, hands in front of the chest
            tgt = np.array([p[0] + sx * 0.13, p[1] - c["seat_d"] / 2 - c["desk_gap"] - 0.12, c["desk_h"] + 0.03])
            h.reach(s_, tgt, pole=(sx * 0.6, 0.6, -1.0))
    elif opening in ("floor_cross", "mat_sit"):
        child = (
            opening == "floor_cross"
        )  # the child's cross-legged sit (his own wider hips and knees, household.CLINICAL)
        tilt, trunk, hinges = (
            (CROSS_TILT_CHILD, CROSS_TRUNK_CHILD, CROSS_HINGES_CHILD)
            if child
            else (CROSS_TILT, CROSS_TRUNK, CROSS_HINGES)
        )
        if (
            child and getattr(h, "_cross_tilt", None) is not None
        ):  # floor_cross_sofa: leaning back against the sofa front
            tilt, trunk = h._cross_tilt, CROSS_TRUNK_SOFA
        h.set_root(
            pos=[p[0], p[1] + (0.30 if opening == "mat_sit" else 0.0), 1.0],
            rot=up * R.from_euler("x", tilt, degrees=True),
        )
        _set_pose(h, trunk)
        _cross_legs(h, hinges)
        h.rest_on(p[2] + 0.004, names=["upperleg01", "root", "spine05", "lowerleg01", "foot"])
        if child and CROSS_ARMS_CHILD == "floor_back":
            # leaning back a little on both hands, flat on the floor behind and beside the hips (arms held: struts)
            from . import handover

            r0 = h.world_pos("root")
            bk = up.apply([0.0, 1.0, 0.0])
            sd = up.apply([1.0, 0.0, 0.0])
            for s_, sx in (("L", 1.0), ("R", -1.0)):
                h.reach(
                    s_,
                    r0 * [1, 1, 0]
                    + sd * sx * CROSS_HANDS_CHILD[0]
                    + bk * CROSS_HANDS_CHILD[1]
                    + [0, 0, p[2] + CROSS_HANDS_CHILD[2]],
                    pole=(sx * 1.0, 0.8, 0.0),
                )
                handover.orient_palm(h, s_, (0.0, 0.0, -1.0), tuple(bk), 0.0, swivel=False)
                handover.shape_fingers(h, s_, "flat")
        elif child:
            pose_arms(h, None, {"L": ("knee_top", "down", None), "R": ("knee_top", "down", None)})
        else:
            _hands_on_thighs(h, along=0.85, inset=0.0)
    elif opening == "mat_sitting":
        h.set_root(pos=[p[0], p[1], 1.0], rot=up * R.from_euler("x", BABY_SIT_TILT, degrees=True))
        _set_pose(h, BABY_SIT_TRUNK)
        _set_hinges(h, BABY_SIT_HINGES)
        h.rest_on(p[2] + 0.004, names=["upperleg01", "root", "spine05", "lowerleg01", "foot"])
        # back against the pillow's back cushion (3 mm gap)
        q = h.data.qpos[h.root_adr : h.root_adr + 3].copy()
        q[1] += (p[1] + U_PILLOW["back_y"] - U_PILLOW["t"] / 2 - 0.003) - _rear(
            h, ("root", "spine05", "spine03", "spine01")
        )
        h.set_root(pos=q)
        h.rest_on(p[2] + 0.004, names=["upperleg01", "root", "spine05", "lowerleg01", "foot"])
        _hands_on_thighs(h, along=BABY_SIT_ALONG)
    elif opening == "floor_sit":
        h.set_root(pos=[p[0], p[1] + 0.2, 1.0], rot=up * R.from_euler("x", -12, degrees=True))
        _set_pose(h, FLOOR_V_TRUNK)
        _set_hinges(h, FLOOR_V_HINGES)
        h.rest_on(p[2] + 0.004, names=["upperleg01", "root", "spine05", "lowerleg01", "foot"])
        # propped on both hands on the floor a little behind and beside the hips (how a child sits back on the floor)
        r0 = h.world_pos("root")
        for s_, sx in (("L", 1.0), ("R", -1.0)):
            h.reach(s_, np.array([r0[0] + sx * 0.17, r0[1] + 0.10, p[2] + 0.03]), pole=(sx * 1.0, 0.8, 0.0))
    elif opening == "bed_lying":
        lie = up * R.from_euler("x", -90, degrees=True)
        h.set_root(pos=[p[0], p[1], 1.0], rot=lie)
        _set_pose(h, LIE_BACK)
        # arms by his sides, hands on the mattress beside the hips, palms down (fingers resting on his own chest drift)
        h.arms(upper=(0.25, -0.2, -1.0), fore=BED_LYING_FORE, frame=lie)
        dy = (p[1] + BED["l"] / 2 - 0.22) - h.world_pos("head")[1]
        h.set_root(pos=[p[0], h.data.qpos[h.root_adr + 1] + dy, 1.0])
        h.rest_on(p[2] + 0.004, names=["root", "spine05", "spine03", "upperleg01", "lowerleg01"])
        top = (
            p[2] + BED["pillow"][2] + 0.004
        )  # head up onto the pillow: neck and upper chest flex until the skull clears it
        for k in range(41):
            _set_pose(h, dict(LIE_BACK, neck01=(6 + 0.8 * k, 0, 0), spine01=(0.3 * k, 0, 0)))
            if h.lowest_point(["head"]) >= top:
                break
        h.arms(upper=(0.25, -0.2, -1.0), fore=BED_LYING_FORE, frame=lie)
    elif (
        opening in CARRY_OPENINGS and h.role != "baby"
    ):  # the carer standing (her arms are posed with the carried person)
        h.set_root(pos=[p[0], p[1], 1.0], rot=up)
        _set_pose(h, dict(STAND, neck01=(4, 0, 0)))
        _lock_knees(h)
        h.arms(upper=(0.26, -0.04, -1), fore=(0.10, -0.28, -1))
        _level_feet(h)
        h.rest_on(p[2] + 0.004, names=["foot"])
        if opening == "standing_basket":
            _pose_basket_carry(h, up)
    elif opening == "standing_shoulder":  # the baby at the carer's left shoulder, carer = partner (posed)
        _pose_shoulder_carry(h, partner, up, free=getattr(partner, "_free_hand", None))
    elif opening == "glider_shoulder":  # the baby on the seated carer's lap, against her shoulder
        _pose_lap_shoulder(h, partner, up, free=getattr(partner, "_free_hand", None))
    elif opening == "standing_hip":  # the baby astride the carer's left hip
        _pose_hip_carry(h, partner, up, free=getattr(partner, "_free_hand", None))
    elif opening == "changing_hand" and h.role != "baby":  # the carer standing at the changing table, hand on the baby
        h.set_root(pos=[p[0], p[1], 1.0], rot=up)
        _set_pose(h, dict(STAND, spine05=(5, 0, 0), spine03=(8, 0, 0), spine01=(6, 0, 0), neck01=(18, 0, 0)))
        _lock_knees(h)
        h.arms(upper=(0.26, -0.04, -1), fore=(0.10, -0.28, -1))
        _level_feet(h)
        h.rest_on(p[2] + 0.004, names=["foot"])
        # at the changing table she leans lightly against its front edge and on her hand: the centre of mass further forward over the
        # feet than in free standing, so the table and the hand on the baby take a little of her weight instead of pushing her back
        h.balance_frac = CHANGING_FRAC
        h.balance_err = _balance_stance(h, yaw, h.balance_frac)
        h.table_gap = _clear_of_changing(h, yaw)  # standing in front of the table, not in it
        if partner is not None:
            belly = partner.world_pos("spine03") + np.array([0.0, 0.0, 0.07])
            for _ in range(3):  # the reaching arm moves the centre of mass: lean, reach again
                h.reach("L", belly + np.array([0.0, 0.0, 0.025]), pole=(1.0, 0.4, -0.8))
                h.balance_err = _balance_stance(h, yaw, h.balance_frac)
                h.rest_on(p[2] + 0.004, names=["foot"])
                h.table_gap = _clear_of_changing(h, yaw)
            h.hand_shift = _hand_on_baby(h, partner, belly + np.array([0.0, 0.0, 0.025]), pole=(1.0, 0.4, -0.8))
    elif opening in ("crib", "changing", "mat", "changing_hand"):
        lie = up * R.from_euler("z", -90, degrees=True) * R.from_euler("x", -90, degrees=True)
        h.set_root(pos=[p[0], p[1], 1.0], rot=lie)
        _set_pose(h, BABY_SUPINE)
        _set_hinges(h, BABY_SUPINE_HIPS)  # both hips opened (a frog-legged baby), not one leg adducted to its stop
        if opening in (
            "changing",
            "changing_hand",
        ):  # between the pad's raised edges: elbows by the sides, hands up by the chest
            h.arms(
                upper=(0.45, -0.15, -1.0), fore=(-0.15, -0.45, 0.9), frame=lie
            )  # elbows about 120 deg (148 was the stop)
        elif opening == "crib":  # asleep: arms up by the head, elbows bent, hands beside the ears
            h.arms(upper=CRIB_UPPER, fore=CRIB_FORE, frame=lie)
        else:
            h.arms(upper=MAT_UPPER, fore=MAT_FORE, frame=lie)
        h.set_root(pos=[p[0] - 0.02, p[1], 1.0])
        h.rest_on(p[2] + 0.004)
    elif opening == "lap":  # the baby on the carer's lap, carer = partner (already posed)
        c = partner
        lean = up * R.from_euler(
            "x", -20 if getattr(c, "_lap_hold", None) == "cross" else -14, degrees=True
        )  # leaning back against the carer
        h.set_root(pos=[p[0], p[1], 1.0], rot=lean)
        _set_pose(h, BABY_LAP)
        h.arms(upper=(0.25, -0.6, -0.75), fore=(0.1, -1.0, -0.2), frame=up)
        hipL, hipR = c.world_pos("upperleg01.L"), c.world_pos("upperleg01.R")
        kneeL, kneeR = c.world_pos("lowerleg01.L"), c.world_pos("lowerleg01.R")
        mid = (hipL + hipR) / 2 + 0.30 * ((kneeL + kneeR) / 2 - (hipL + hipR) / 2)
        rad = c.capsules["upperleg01.L"][2]
        h.set_root(pos=[mid[0], mid[1], 1.0])
        h.rest_on(mid[2] + rad + 0.004, names=["upperleg01", "root", "spine05"])
        # the baby's back 1.5 cm in front of the carer's belly
        front = min(_front(c, ("spine05", "spine03", "root")), mid[1] + 0.25)
        q = h.data.qpos[h.root_adr : h.root_adr + 3].copy()
        q[1] += (front - 0.008) - _rear(h, ("root", "spine05", "spine03", "spine01"))
        h.set_root(pos=q)
        h.rest_on(mid[2] + rad + 0.004, names=["upperleg01", "root", "spine05"])
        # the carer holds the baby at its sides: each hand on the baby's flank at the waist, palms inwards, forearms along its
        # sides (the two hands stay apart)
        w_ = h.world_pos("spine05")
        half = max(abs(h.world_pos("upperleg01.L")[0] - w_[0]), 0.04) + h.capsules["upperleg01.L"][2] * 0.6
        if getattr(c, "_lap_hold", None) == "cross":
            # lap_rx: her left forearm across the baby's belly, the hand on its right flank (it leans back against her and cannot
            # tip forward or to her right); her right arm is free to receive (posed by receive_arm afterwards)
            pel = h.world_pos("root")  # across the baby's lower belly at the pelvis, like a lap belt
            c.reach(
                "L",
                np.array([pel[0] - (half + LAP_CROSS_CLEAR), pel[1] - LAP_CROSS_FWD, pel[2] + 0.03]),
                pole=(1.0, -0.8, -0.6),
            )
        else:
            for s_, sx in (("L", 1.0), ("R", -1.0)):
                c.reach(s_, w_ + np.array([sx * (half + LAP_HAND_CLEAR), -0.01, 0.02]), pole=(sx * 1.0, 0.6, -0.6))
        c.mj.mj_kinematics(c.model, c.data)
    else:
        raise KeyError(opening)
    _clamp_rom(h)
    h.mj.mj_kinematics(h.model, h.data)


def _set_pose(h, pose):
    """Human.set_pose, then the knees set by their anatomical flexion (the pose's x angle) with no twist: projecting an Euler knee
    rotation onto these bodies' knee axes gave 34 deg of flexion and 23 deg of twist for an 84 deg seated knee."""
    h.set_pose(pose)
    io = h.jio
    for side in "LR":
        e = pose.get(f"lowerleg01.{side}") or pose.get("lowerleg01")
        if e is None:
            continue
        bone = f"lowerleg01.{side}"
        names = list(io.dof_names(bone))
        q = np.zeros(len(names))
        q[names.index("flex")] = np.radians(abs(e[0]))
        io.set_angles(bone, q)
    h.mj.mj_kinematics(h.model, h.data)


def _lock_knees(h, deg=-1.8):
    """Standing: both knees at their extension stop (range -2 deg; anatomical knee flexion only, no twist). People stand with the
    knees locked and the weight line just in front of the knee axis, so the knee is held by its stop, not by muscle; _set_pose
    takes the absolute value of the table's knee angle and would leave them 2 deg flexed."""
    io = h.jio
    for side in "LR":
        bone = f"lowerleg01.{side}"
        names = list(io.dof_names(bone))
        q = np.zeros(len(names))
        q[names.index("flex")] = np.radians(deg)
        io.set_angles(bone, q)
    h.mj.mj_kinematics(h.model, h.data)


def _cross_legs(h, hinges=None):
    """CROSS_HINGES (or `hinges`) with the hip flexion of both legs shifted (-12..+4 deg) to bring the lowest point of the buttocks and of the
    crossed feet and shins to the same height, the shins not overlapping."""
    best = None
    for df in np.arange(-12.0, 4.5, 1.0):
        t = {k: dict(v) for k, v in (hinges or CROSS_HINGES).items()}
        for s_ in "LR":
            t[f"upperleg01.{s_}"]["flex"] += df
        _set_hinges(h, t)
        zb, zf = h.lowest_point(["root", "upperleg01"]), h.lowest_point(["foot", "lowerleg01"])
        sc_ = abs(zb - zf)
        if best is None or sc_ < best[0]:
            best = (sc_, t)
    _set_hinges(h, best[1])
    return best[0]


def _set_hinges(h, table):
    """{bone: {dof name: degrees}}: hinge angles set directly (anatomical, the same values give a mirrored pose on .L and .R)."""
    io = h.jio
    for bone, ax in table.items():
        names = list(io.dof_names(bone))
        q = io.get_angles(bone).copy()
        for n, v in ax.items():
            q[names.index(n)] = np.radians(v)
        io.set_angles(bone, q)
    h.mj.mj_kinematics(h.model, h.data)


def _clamp_rom(h):
    """Every hinge inside its range of motion (inverse kinematics and the pose tables can leave a finger or wrist a little outside;
    released there, the joint limit throws the light finger segments and the whole body)."""
    io = h.jio
    for bone in io.hinge_bones():
        e = io.bones[bone]
        q = h.data.qpos[e["qidx"]]
        h.data.qpos[e["qidx"]] = np.clip(q, e["ranges"][:, 0] + 1e-4, e["ranges"][:, 1] - 1e-4)
    if getattr(h, "member", None):  # members inside their comfortable ranges (comfort.py), not at a stop
        from . import comfort

        comfort.clamp(
            h, margin=0.0
        )  # no margin: a record rebuilt inside its ranges must not move (orient_palm keeps one)


def _rear(h, names=("root", "spine05", "upperleg01")):
    """Rearmost point (largest y in the frame of the root's yaw) of the capsules of these bones: the buttocks and lower back."""
    ys = []
    for n, gid in zip(h.capsules, h.cap_ids):
        if n.startswith(tuple(names)):
            a, b, r = h.capsules[n]
            Rm, p = h.data.xmat[h.bid(n)].reshape(3, 3), h.world_pos(n)
            hd = h.heads[h.idx(n)]
            ys += [(Rm @ (a - hd) + p)[1] + r, (Rm @ (b - hd) + p)[1] + r]
    return max(ys)


def _front(h, names):
    """Frontmost point (smallest y) of the capsules of these bones."""
    ys = []
    for n in h.capsules:
        if n.startswith(tuple(names)):
            a, b, r = h.capsules[n]
            Rm, p = h.data.xmat[h.bid(n)].reshape(3, 3), h.world_pos(n)
            hd = h.heads[h.idx(n)]
            ys += [(Rm @ (a - hd) + p)[1] - r, (Rm @ (b - hd) + p)[1] - r]
    return min(ys)


def _seat(h, seat_z, back_y, gap=0.015):
    """Sit the posed body on a seat: buttocks gap in front of back_y (the backrest's front / the seat's rear edge), resting on seat_z."""
    q = h.data.qpos[h.root_adr : h.root_adr + 3].copy()
    q[1] += back_y - gap - _rear(h)
    h.set_root(pos=q)
    h.rest_on(seat_z + 0.004, names=["upperleg01", "root", "spine05"])


def _sole_pads(h, side):
    """World bottom points of the bearing pads under one foot (contact_body.foot_sole: the blocks with role "sole")."""
    m, d = h.model, h.data
    out = []
    for k, q in enumerate(h._contact_body[f"foot.{side}"]):
        if q.get("role") != "sole" or q.get("tread"):  # only the four flat pads define the standing plane
            continue
        g = resolve(m, "geom", f"col_foot.{side}_{k}", prefix=h.prefix)
        Rm = d.geom_xmat[g].reshape(3, 3)
        out.append(d.geom_xpos[g] - Rm @ (np.asarray(q["size"]) * (Rm.T @ [0, 0, 1.0])))
    return np.array(out)


def _level_feet(h, iters=3):
    """Standing: turn each foot about its long and its transverse axis (ankle joint, both within range) until its four bearing pads are
    level, so the whole sole bears weight (the A-pose's slightly abducted legs leave the feet on their outer edges)."""
    for _ in range(iters):
        for s_ in "LR":
            ft = f"foot.{s_}"
            q0 = h.jio.get_angles(ft).copy()

            def tilt(x):
                q = q0.copy()
                q[: len(x)] = q0[: len(x)] + x
                h.jio.set_angles(ft, q)
                h.mj.mj_kinematics(h.model, h.data)
                P = _sole_pads(h, s_)
                A = np.c_[P[:, 0], P[:, 1], np.ones(len(P))]
                coef = np.linalg.lstsq(A, P[:, 2], rcond=None)[0]
                return coef[0] ** 2 + coef[1] ** 2

            from scipy.optimize import minimize

            n = min(2, len(q0))
            r = minimize(
                lambda x: tilt(x), np.zeros(n), method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-10, maxiter=200)
            )
            tilt(r.x)


def _com(h, carry=()):
    """Whole-body centre of mass (the masses Body assigned; kinematics must be current), with the people h carries."""
    m, d = h.model, h.data
    bs = []
    for x in (h, *carry):
        root = m.body(x.prefix + "root").id
        bs += list(np.flatnonzero(m.body_rootid == m.body_rootid[root]))  # (an Obj: its own free body)
    M = m.body_mass[bs]
    return (M[:, None] * d.xipos[bs]).sum(0) / M.sum()


def _root7(h):
    return h.data.qpos[h.root_adr : h.root_adr + 7].copy()


def _follow(h, carry, before):
    """Move the people h carries rigidly with h's root (from root pose `before` to the current one)."""
    if not carry:
        return
    now = _root7(h)
    R0, R1 = R.from_quat(before[3:], scalar_first=True), R.from_quat(now[3:], scalar_first=True)
    T = R1 * R0.inv()
    for c in carry:
        q = _root7(c)
        c.set_root(pos=now[:3] + T.apply(q[:3] - before[:3]), rot=T * R.from_quat(q[3:], scalar_first=True))


# changing_rx: the right wrist in the changing table's frame, over the pad's raised front edge near its right end, 4 cm above it. Since
# she stands clear of the table (CHANGING_GAP_M) an earlier target (-0.26, 0.30, 0.12) held the open hand against her belly: a towel
# laid on it pressed into her and was thrown off. Tried (x, y, z): 0.30 / 0.26 / 0.24 forward of the edge or x -0.20..-0.40 dropped
# the towel or left a joint outside its comfortable range; (-0.30, 0.20, 0.15) pushed the hand into the edge and she fell.
CHANGING_RX_HAND = (-0.26, 0.22, 0.14)
CARRY_OPENINGS = ("standing_shoulder", "standing_hip", "standing_basket")
CARRY_K = 3.0  # the carrying arm's tone x the receiving-arm tone (an 8 kg infant on the forearm: about 3 deg of sag)
CARRY_FINGER_K = 3.0  # finger tone floor of a carrying hand (x tone scale; at 1.2 the basket bent the fingers 3-4 deg into its bottom)
CARRY_LEG_K = 3.0  # the carrier's legs and trunk tone x this while she carries (see household.member_body)
SEAT_BAND_M = (
    0.003,
    0.005,
)  # a carried infant / basket is lowered onto the carrying forearm(s) until this far above them
# standing_shoulder: the baby upright against her chest, chin at her left shoulder, sitting on her left forearm
SHOULDER_LEAN_DEG = 16.0  # the baby leans this far into the carer's chest
SHOULDER_GAP_M = 0.008  # between the baby's chest and the carer's (collision shapes)
SHOULDER_FOREARM = (0.06, 0.03, 0.0, 0.004)
SHOULDER_SEAT_BACK_M = 0.08  # the forearm under its buttocks, this far behind its crotch (its legs hang in front of the forearm)  # the baby's mid-line inside her left shoulder, its neck above her shoulder joint; her wrist
# beyond its crotch, the forearm's top below it (m)
SHOULDER_TRUNK = {"spine05": (4, 0, 0), "spine03": (4, 0, 0), "spine01": (2, 0, 0), "neck01": (-4, 0, 0)}
# astride her forearm, legs spread sideways and hanging (thighs flexed towards her met her belly and held it 13 cm off her hand)
# (spread thighs slope down across the forearm's path under its seat: legs now hang close, the forearm under its buttocks behind them)
SHOULDER_HINGES = {
    "upperleg01.L": dict(flex=35, abd=20, rot=0),
    "upperleg01.R": dict(flex=35, abd=20, rot=0),
    "lowerleg01.L": dict(flex=5),
    "lowerleg01.R": dict(flex=5),
    "foot.L": dict(tc=-10),
    "foot.R": dict(tc=-10),
}
SHOULDER_BACK_HAND = (
    0.35,
    0.03,
)  # her right palm on its upper back: wrist this many hand lengths to her right of its spine, m below spine01
SHOULDER_RX_HAND = (
    0.0,
    0.30,
    1.03,
)  # *_rx: her right wrist (x from her right shoulder, m in front of her chest, height m)
# standing_hip: the baby astride her left hip, facing her side, sitting on her left forearm
HIP_YAW_DEG = -80.0
HIP_TRUNK = {"spine05": (6, 0, 0), "spine03": (6, 0, 0), "spine01": (4, 0, 0), "neck01": (-6, 0, 0)}
HIP_HINGES = {
    "upperleg01.L": dict(flex=62, abd=48, rot=-15),
    "upperleg01.R": dict(flex=62, abd=48, rot=-15),
    "lowerleg01.L": dict(flex=75),
    "lowerleg01.R": dict(flex=75),
    "foot.L": dict(tc=-10),
    "foot.R": dict(tc=-10),
}
HIP_FOREARM = (
    0.07,
    0.04,
    0.02,
)  # her left forearm: elbow out from the shoulder, elbow behind it, wrist above the elbow (m)
HIP_GAP_M = 0.008
# standing_basket: the basket carried on both forearms (cradled), its back wall against her
BASKET_WRIST_OUT_M = 0.06  # the wrist this far outside the handle (the fingers through the hole)
BASKET_REACH_FRAC = 0.93  # the handles at this fraction of her full arm's reach (elbows a little bent)
BASKET_ARM_DROP_M = (
    0.40  # the handle rails this far below her shoulder joints (arms hanging a little forward: at her hips)
)
BASKET_HAND_IN_M = 0.03  # the wrists this far inside the shoulders (towards the mid-line)
BASKET_GAP_M = 0.008


def _pts(h, bones=None):
    """World points on the person's collision shapes (only bones starting with one of `bones`)."""
    from . import contact_body
    from .resident_in_home import geom_points

    m, d = h.model, h.data
    P = [
        geom_points(m, d, g)
        for g, b in sorted(contact_body.geoms_of(m, h.prefix).items())
        if bones is None or b.startswith(tuple(bones))
    ]
    return np.vstack(P)


def _geoms(x, bones=None):
    """Collision geoms of a person (bones starting with one of `bones`) or of an Obj."""
    from . import contact_body

    if isinstance(x, Obj):
        return [g for g in x.geoms() if x.model.geom_contype[g] or x.model.geom_conaffinity[g]]
    return [
        g
        for g, b in sorted(contact_body.geoms_of(x.model, x.prefix).items())
        if bones is None or b.startswith(tuple(bones))
    ]


def _dist(mine, other_geoms, m, d):
    """The smallest signed distance between two geom sets (mj_geomDistance, 10 cm cut-off)."""
    mujoco.mj_kinematics(m, d)
    ft = np.zeros(6)
    best = 0.1
    for g in mine:
        for o in other_geoms:
            if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[o]) > m.geom_rbound[g] + m.geom_rbound[o] + 0.1:
                continue
            best = min(best, mujoco.mj_geomDistance(m, d, g, o, 0.1, ft))
    return best


def _move_to_band(x, other_geoms, dirn, band, step=0.001, max_m=0.4, bones=None, mine=None):
    """Move person or Obj x until its shapes (or the geoms `mine`) are within band (lo, hi) of the others: dirn points AWAY from the
    others (too close: along it; too far: against it)."""
    dirn = np.asarray(dirn, float) / np.linalg.norm(dirn)
    if mine is None:
        mine = _geoms(x, bones) if bones else _geoms(x)
    m, d = x.model, x.data
    dd = _dist(mine, other_geoms, m, d)
    for _ in range(int(max_m / step)):
        if band[0] <= dd < band[1]:
            break
        q = _root7(x)
        x.set_root(pos=q[:3] + dirn * (step if dd < band[0] else -step))
        dd = _dist(mine, other_geoms, m, d)
    return dd


def _free_palm_up(c, up, seated=False):
    """*_rx: her right hand palm up in front of her (SHOULDER_RX_HAND), free to receive. Seated (glider_shoulder_rx): lower and out to
    her right, elbow bent (SEATED_RX_HAND: out to her right of the shoulder, in front of the chest, below the shoulder; at
    shoulder height it would reach across the baby's face)."""
    from . import handover

    fwd = up.apply([0.0, -1.0, 0.0])
    side = up.apply([1.0, 0.0, 0.0])
    shR = c.world_pos("upperarm01.R")
    Pc = _pts(c, ("spine03", "spine05"))
    if seated:
        tgt = shR - side * SEATED_RX_HAND[0] - np.array([0.0, 0.0, SEATED_RX_HAND[2]])
        tgt = tgt - fwd * (tgt @ fwd) + fwd * (float((Pc @ fwd).max()) + SEATED_RX_HAND[1])
        c.reach("R", tgt, pole=(-1.0, 0.6, -1.0))
    else:
        tgt = np.array([shR[0] + SHOULDER_RX_HAND[0], 0.0, SHOULDER_RX_HAND[2]])
        tgt[:2] = tgt[:2] - fwd[:2] * (tgt[:2] @ fwd[:2]) + fwd[:2] * (float((Pc @ fwd).max()) + SHOULDER_RX_HAND[1])
        c.reach("R", tgt, pole=(-1.0, 0.3, -1.0))
    handover.palm_up(c, "R")


def _free_rest_thigh(c, up, along=0.55):
    """Her free right hand resting on her right thigh `along` the way from hip to knee: palm down (as far as the forearm turns
    comfortably; comfort.py), fingers forward along the thigh and loosely curled, the elbow by her side."""
    from . import handover

    hip, knee = c.world_pos("upperleg01.R"), c.world_pos("lowerleg01.R")
    rad = c.capsules["upperleg01.R"][2]
    p = hip + along * (knee - hip)
    tgt = p + np.array([0.0, 0.0, rad + FREE_REST_LIFT])
    c.reach("R", tgt, pole=(-1.0, 0.4, -1.0))
    f = knee - hip
    f[2] = min(f[2], 0.0)
    handover.orient_palm(c, "R", (0.0, 0.0, -1.0), tuple(f / np.linalg.norm(f)), 0.0)
    handover.shape_fingers(c, "R", "cupped")


FREE_REST_LIFT = 0.022  # the wrist's height over the thigh's top (the palm and fingers lie on it)
GLIDER_SHOULDER_RX = (
    0.10,
    0.22,
    18.0,
)  # glider_shoulder_rx: closer in along her thighs and leaning further into her (held by two grips)


SEATED_RX_HAND = (
    0.02,
    0.22,
    0.27,
)  # seated free hand: 2 cm to her right of the shoulder, 22 cm in front of the chest, 27 cm below it: palm up over her right thigh (36: on the armrest; 24-30 further out let the baby slide off)


def _carry_done(c, carried):
    """Clamp, then balance the carer with what she carries over her feet, and stand her (with it) on the floor."""
    _clamp_rom(c)
    c._carry_people = list(carried)
    _balance_stance(c, 0.0, BALANCE_FRAC, carry=carried)
    before = _root7(c)
    c.rest_on(0.004, names=["foot"])
    _follow(c, carried, before)
    mujoco.mj_kinematics(c.model, c.data)


def _pose_shoulder_carry(h, c, up, free=None):
    """The baby h held upright against carer c's left chest and shoulder: her left forearm points forward from her side (elbow
    bent about 90 deg, palm up) and the baby sits astride it, facing her, leaning SHOULDER_LEAN_DEG into her chest, its head at her
    left shoulder; her right palm on its upper back, or (free="R") palm up in front of her (SHOULDER_RX_HAND). Then the carer is
    balanced with the baby (combined centre of mass over her feet).
    Placement: the forearm first (a shelf fixed to her), the baby then lowered onto it from above and moved in against her chest
    from in front (band searches from clear space; from inside her body the distance search was unreliable)."""
    from . import handover

    fwd, side = up.apply([0.0, -1.0, 0.0]), up.apply([1.0, 0.0, 0.0])
    # the baby first: facing her, its neck at her left shoulder's height, its mid-line inside her shoulder, brought in against her
    # chest from in front (band search from clear space)
    shL = c.world_pos("upperarm01.L")
    face = up * R.from_euler("z", 180, degrees=True) * R.from_euler("x", SHOULDER_LEAN_DEG, degrees=True)
    h.set_root(pos=[0.0, 0.0, 1.5], rot=face)
    _set_pose(h, SHOULDER_TRUNK)
    _set_hinges(h, SHOULDER_HINGES)
    h.arms(upper=(0.2, -0.05, -1.0), fore=(0.1, -0.3, -0.9), frame=h.world_rot("spine01"))
    q = _root7(h)
    q[:3] += side * ((shL - h.world_pos("spine03")) @ side - SHOULDER_FOREARM[0]) + fwd * 0.6
    q[2] += (shL[2] + SHOULDER_FOREARM[1]) - h.world_pos("neck01")[2]
    h.set_root(pos=q[:3])
    larm = _geoms(c, ("lowerarm01.L", "wrist.L", "metacarpal", "finger"))
    _move_to_band(
        h, [g for g in _geoms(c) if g not in larm], fwd, (SHOULDER_GAP_M, SHOULDER_GAP_M + 0.002), step=0.002, max_m=0.8
    )
    # her left forearm under its seat, palm up (fingers cupped round its far thigh)
    Pr = _pts(h, ("root",))
    crotch = Pr[int(np.argmin(Pr[:, 2]))]
    r_fa = c.capsules["lowerarm01.L"][2]
    # across under its buttocks and both thigh roots (a forearm pointing forward met only one sloping thigh: the baby hung on the
    # grip), from her left side towards her mid-line
    wr = (
        crotch
        - side * SHOULDER_FOREARM[2]
        + fwd * SHOULDER_SEAT_BACK_M
        - np.array([0.0, 0.0, r_fa + SHOULDER_FOREARM[3]])
    )
    c.reach("L", wr, pole=(1.0, -0.3, -0.8))
    handover.orient_palm(c, "L", (0.0, 0.0, 1.0), None, 0.0, swivel=False)
    handover.shape_fingers(c, "L", "flat")  # cupped fingers stood up into its thigh and held its seat off the forearm
    arm = _geoms(c, ("lowerarm01.L", "wrist.L", "metacarpal", "finger"))
    rest = [g for g in _geoms(c) if g not in arm]
    # down onto the forearm: its seat (pelvis and thighs) on her forearm and palm - its dangling shins and feet would stand on the
    # forearm first
    _move_to_band(
        h, _geoms(c, ("lowerarm01.L", "wrist.L")), (0, 0, 1.0), SEAT_BAND_M, step=0.001, bones=("root", "upperleg01")
    )
    _move_to_band(h, rest, fwd, (SHOULDER_GAP_M, SHOULDER_GAP_M + 0.002), step=0.001)  # and against her chest again
    if free == "R":
        _free_palm_up(c, up)
    else:
        hl = handover.site_defs(c)["geometry.R"]["hand_len"]
        back = float((_pts(h, ("spine01", "spine03")) @ fwd).max())  # the baby's back (away from her)
        sp = h.world_pos("spine01")
        tgt = (
            sp
            + fwd * (back - sp @ fwd + 0.032)
            - side * SHOULDER_BACK_HAND[0] * hl
            - np.array([0.0, 0.0, SHOULDER_BACK_HAND[1]])
        )
        c.reach("R", tgt, pole=(-1.0, -0.6, -0.6))
        handover.orient_palm(c, "R", tuple(-fwd), None, 0.0)
    _carry_done(c, [h])


GLIDER_SHOULDER = (
    0.10,
    0.35,
    12.0,
)  # the baby's mid-line this far to her left, first placed along her thighs (fraction hip->knee), its lean into her (deg; 16-24 slid off)
# astride her left thigh: its legs down either side of it, knees bent back (its legs pointing at her held it on her knees)
GLIDER_SHOULDER_HINGES = {
    "upperleg01.L": dict(flex=20, abd=45, rot=0),
    "upperleg01.R": dict(flex=20, abd=45, rot=0),
    "lowerleg01.L": dict(flex=70),
    "lowerleg01.R": dict(flex=70),
    "foot.L": dict(tc=-10),
    "foot.R": dict(tc=-10),
}


def _pose_lap_shoulder(h, c, up, free=None):
    """The baby h sitting on seated carer c's lap facing her, upright and leaning into her chest, its head at her left shoulder, its
    legs astride her waist; her left hand on its bottom and lower back, her right palm on its upper back (free="R": palm up in front of
    her instead). Placed from clear space: over her knees, down onto her thighs, in against her chest, down again."""
    from . import handover

    fwd, side = up.apply([0.0, -1.0, 0.0]), up.apply([1.0, 0.0, 0.0])
    xin, along, lean = GLIDER_SHOULDER_RX if free == "R" else GLIDER_SHOULDER
    h.set_root(
        pos=[0.0, 0.0, 1.5], rot=up * R.from_euler("z", 180, degrees=True) * R.from_euler("x", lean, degrees=True)
    )
    _set_pose(h, SHOULDER_TRUNK)
    _set_hinges(h, GLIDER_SHOULDER_HINGES)
    h.arms(upper=(0.2, -0.05, -1.0), fore=(0.25, -0.55, -0.4), frame=h.world_rot("spine01"))  # elbows bent (not -4 deg)
    hipL, hipR = c.world_pos("upperleg01.L"), c.world_pos("upperleg01.R")
    kneeL, kneeR = c.world_pos("lowerleg01.L"), c.world_pos("lowerleg01.R")
    mid = (hipL + hipR) / 2 + along * ((kneeL + kneeR) / 2 - (hipL + hipR) / 2) + side * xin
    rad = c.capsules["upperleg01.L"][2]
    q = _root7(h)
    q[:3] += mid - h.world_pos("root")
    h.set_root(pos=q[:3])
    h.rest_on(mid[2] + rad + 0.004, names=["upperleg01", "root", "spine05"])  # as the lap opening: on top of her thighs
    arms = _geoms(c, ("lowerarm01", "wrist", "metacarpal", "finger", "upperarm01"))
    body = [g for g in _geoms(c) if g not in arms and g not in _geoms(c, ("upperleg01",))]
    _move_to_band(
        h,
        body,
        fwd,
        (SHOULDER_GAP_M, SHOULDER_GAP_M + 0.002),
        step=0.002,  # in against her chest (along her thighs)
        bones=("root", "spine", "neck", "head"),
    )
    _move_to_band(h, _geoms(c, ("upperleg01",)), (0, 0, 1.0), SEAT_BAND_M, step=0.001, bones=("root", "upperleg01"))
    hl = handover.site_defs(c)["geometry.L"]["hand_len"]
    back = float((_pts(h, ("spine05", "root")) @ fwd).max())  # its lower back (away from her)
    sp = h.world_pos("spine05")
    tgt = sp + fwd * (back - sp @ fwd + 0.032) + side * 0.35 * hl - np.array([0.0, 0.0, 0.02])
    c.reach("L", tgt, pole=(1.0, -0.6, -0.6))
    handover.orient_palm(c, "L", tuple(-fwd), None, 0.0)
    if free == "R":
        _free_rest_thigh(c, up)
    else:
        back = float((_pts(h, ("spine01", "spine03")) @ fwd).max())
        sp = h.world_pos("spine01")
        tgt = (
            sp
            + fwd * (back - sp @ fwd + 0.032)
            - side * SHOULDER_BACK_HAND[0] * hl
            - np.array([0.0, 0.0, SHOULDER_BACK_HAND[1]])
        )
        c.reach("R", tgt, pole=(-1.0, -0.6, -0.6))
        handover.orient_palm(c, "R", tuple(-fwd), None, 0.0)
    _clamp_rom(c)
    mujoco.mj_kinematics(c.model, c.data)


def _pose_hip_carry(h, c, up, free=None):
    """The baby h on carer c's left hip: her left forearm runs forward along her side at waist height (elbow by her side, palm up),
    the baby sits across it facing her flank (HIP_YAW_DEG), its legs round her front and back, its body against her side; her right
    arm hangs, or (free="R") is palm up in front of her. Placed like standing_shoulder: the forearm first, the baby then brought in
    from clear space (against her side, down onto the forearm). Then the carer is balanced with the baby."""
    from . import handover

    fwd, side = up.apply([0.0, -1.0, 0.0]), up.apply([1.0, 0.0, 0.0])
    shL = c.world_pos("upperarm01.L")
    lu = float(np.linalg.norm(c.world_pos("lowerarm01.L") - shL))
    lf = float(np.linalg.norm(c.world_pos("wrist.L") - c.world_pos("lowerarm01.L")))
    out, back, up_ = HIP_FOREARM
    el = shL + side * out - fwd * back - np.array([0.0, 0.0, np.sqrt(max(lu**2 - out**2 - back**2, 0.0))])
    wr = el + fwd * np.sqrt(max(lf**2 - up_**2, 0.0)) + np.array([0.0, 0.0, up_])
    c.reach("L", wr, pole=(1.0, 0.6, -0.6))
    handover.orient_palm(c, "L", (0.0, 0.0, 1.0), None, 0.0, swivel=False)
    handover.shape_fingers(c, "L", "cupped")
    arm = _geoms(c, ("lowerarm01.L", "wrist.L", "metacarpal", "finger"))
    rest = [g for g in _geoms(c) if g not in arm]
    mid = 0.5 * (c.world_pos("lowerarm01.L") + c.world_pos("wrist.L"))
    h.set_root(pos=[0.0, 0.0, 1.5], rot=up * R.from_euler("z", HIP_YAW_DEG, degrees=True))
    _set_pose(h, HIP_TRUNK)
    _set_hinges(h, HIP_HINGES)
    h.arms(upper=(0.2, -0.05, -1.0), fore=(0.1, -0.3, -0.9), frame=h.world_rot("spine01"))
    Pr = _pts(h, ("root",))
    seat = Pr[int(np.argmin(Pr[:, 2]))]
    q = _root7(h)
    q[:3] += (mid - seat) + side * 0.25 + np.array([0.0, 0.0, 0.06])
    h.set_root(pos=q[:3])
    _move_to_band(h, rest, side, (HIP_GAP_M, HIP_GAP_M + 0.002), step=0.002)
    _move_to_band(h, arm, (0, 0, 1.0), SEAT_BAND_M, step=0.001)
    _move_to_band(h, rest, side, (HIP_GAP_M, HIP_GAP_M + 0.002), step=0.001)
    if free == "R":
        _free_palm_up(c, up)
    _carry_done(c, [h])


def _pose_basket_carry(c, up):
    """S06's laundry basket (the scene's Obj "hamper") carried by its two end handles at her hips: arms hanging a little forward,
    each hand palm up with its fingers through the handle hole and curled round the rail above it (a power grasp: the hand's grasp
    site on the rail), handle_l in her left hand; the basket level, its back wall clear of her thighs; the hands' grip on the handles
    is the held-object grip (4a). Then she is balanced with it."""
    from . import handover

    ob = c._scene_objects["hamper"]
    fwd, side = up.apply([0.0, -1.0, 0.0]), up.apply([1.0, 0.0, 0.0])
    rot = up * R.from_euler("z", 180, degrees=True)  # the basket's -x end (handle_l) at her left
    sh = 0.5 * (c.world_pos("upperarm01.L") + c.world_pos("upperarm01.R"))
    arm = float(
        np.linalg.norm(c.world_pos("lowerarm01.L") - c.world_pos("upperarm01.L"))
        + np.linalg.norm(c.world_pos("wrist.L") - c.world_pos("lowerarm01.L"))
    )
    Pall = _pts(c, ("upperleg01", "root", "spine"))
    rail_z = HAMPER_HOLE[2] + (HAMPER["h"] - HAMPER_HOLE[2]) / 2
    r0 = c.world_pos("root")
    zb = sh[2] - BASKET_ARM_DROP_M - rail_z  # first guess of the basket's underside
    for _ in range(3):
        # its back wall BASKET_GAP_M off her thighs and belly at its height; its handle rails as low as her arms reach (wrist outside
        # the handle by BASKET_WRIST_OUT_M), BASKET_REACH_FRAC of the full arm length
        Pc = Pall[(Pall[:, 2] > zb - 0.02) & (Pall[:, 2] < zb + HAMPER["h"] + 0.02)]
        back = float((Pc @ fwd).max()) + BASKET_GAP_M
        ctr = r0 - fwd * (r0 @ fwd) + fwd * (back + HAMPER["d"] / 2)
        dy = float((ctr - sh) @ fwd)
        dx = HAMPER["w"] / 2 + BASKET_WRIST_OUT_M - abs(float((c.world_pos("upperarm01.L") - sh) @ side))
        dz = np.sqrt(max((BASKET_REACH_FRAC * arm) ** 2 - dx**2 - dy**2, 0.01))
        zb = sh[2] - dz - rail_z
    ctr[2] = zb
    ob.set_root(pos=ctr, rot=rot)
    wall_x = HAMPER["w"] / 2 - HAMPER["t"] / 2
    log = {}
    for s_, hname, sgn in (("L", "handle_l", 1.0), ("R", "handle_r", -1.0)):
        hx = HAMPER_HANDLES[hname]
        tgt_obj = np.array([np.sign(hx[0]) * wall_x, hx[1], rail_z])  # the rail above the handle hole, in the wall
        tgt = ctr + rot.apply(tgt_obj)
        inward = -side * sgn
        wr = tgt - inward * BASKET_WRIST_OUT_M
        for _ in range(4):  # the grasp site onto the rail (the wrist body moves with the arm)
            c.reach(s_, wr, pole=(sgn * 0.8, 0.6, -0.6))
            handover.orient_palm(c, s_, (0.0, 0.0, 1.0), tuple(inward), 0.0, swivel=False)
            handover.shape_fingers(c, s_, "grip")
            mujoco.mj_kinematics(c.model, c.data)
            g = handover.sites(c)[f"grasp.{s_}"]["pos"]
            wr = wr + (tgt - g)
        log[s_] = round(float(np.linalg.norm(tgt - handover.sites(c)[f"grasp.{s_}"]["pos"])) * 1000, 1)
    c._basket_grasp_err_mm = log
    _carry_done(c, [ob])


CHANGING_FRAC = (
    0.55  # at the changing table: leaning lightly on its edge (0.45 fell back off the table, 0.62-0.72 folded over it)
)
# at the changing table her body (all but the forearm and hand on the baby) stands this far from the table's cabinet, pad and raised
# edges (m). The stance alone (pelvis over the ankles, leaned to CHANGING_FRAC) put her toes 63 mm and her belly and thighs 38-43 mm
# inside the cabinet; settle2's pelvis weld held her there against MN contact forces and its release threw her backwards (head 1.3 m
# down under the 4 ms contact; the 5 ms contact had pushed her 10 cm back while welded and she stayed up)
CHANGING_GAP_M = (0.003, 0.006)
CHANGING_FREE_ARM = (
    "lowerarm01",
    "wrist",
    "metacarpal",
    "finger",
)  # her left forearm and hand reach over the pad to the baby


HAND_ON_BABY_GAP_M = (
    0.003  # changing_hand: her hand and forearm this far from the baby when posed (it settles onto the belly)
)


def _hand_on_baby(h, baby, target, pole, side="L"):
    """Reach the wrist to target (on the baby's belly), moved the least (up, and towards the baby's head) until her forearm and
    hand clear the baby by HAND_ON_BABY_GAP_M. A frog-legged baby (hips flexed 45 deg, opened 30) raised its thighs
    beside the belly: at the plain target her fingers stood 20-48 mm inside its left thigh, and settling threw the hip to its
    adduction stop (-20 deg, outside the comfortable range). Returns (up, towards the head) in m."""
    mine = [
        g for g, b in sorted(_geoms_named(h).items()) if b.endswith("." + side) and b.startswith(("lowerarm01",) + HAND)
    ]
    other = _geoms(baby)
    m, d = h.model, h.data
    head = baby.world_pos("head") - baby.world_pos("root")
    head[2] = 0.0
    head /= np.linalg.norm(head)
    cands = sorted(
        ((dz, sh) for dz in np.arange(0.0, 0.0405, 0.005) for sh in np.arange(0.0, 0.0505, 0.01)),
        key=lambda x: (x[0] + x[1], x[0]),
    )
    for dz, sh in cands:
        h.reach(side, np.asarray(target, float) + [0.0, 0.0, dz] + sh * head, pole=pole)
        if _dist(mine, other, m, d) >= HAND_ON_BABY_GAP_M:
            return round(float(dz), 3), round(float(sh), 3)
    h.reach(side, target, pole=pole)
    return None


def _geoms_named(h):
    from . import contact_body

    return contact_body.geoms_of(h.model, h.prefix)


def _clear_of_changing(h, yaw_deg):
    """Move standing h straight back (her yaw) until her body is CHANGING_GAP_M from the changing table's geoms (her left forearm and
    hand, on the baby, excluded). Returns the distance reached (m)."""
    from . import contact_body

    m = h.model
    table = [
        g
        for g in range(m.ngeom)
        if int(m.geom_bodyid[g]) == 0
        and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith("changing_")
    ]
    mine = [
        g
        for g, b in sorted(contact_body.geoms_of(m, h.prefix).items())
        if not (b.startswith(CHANGING_FREE_ARM) and b.endswith(".L"))
    ]
    back = R.from_euler("z", yaw_deg, degrees=True).apply([0.0, 1.0, 0.0])
    return _move_to_band(h, table, back, CHANGING_GAP_M, step=0.001, max_m=0.3, mine=mine)


LAP_CROSS_CLEAR, LAP_CROSS_FWD = (
    0.01,
    0.07,
)  # lap_rx: her left wrist this far outside the baby's right flank and in front of its mid-line
LAP_HAND_CLEAR = 0.045  # the carer's wrists this far outside the baby's flank (2.5 cm put fingers into the baby, 6 cm into the armrest)
BALANCE_FRAC = 0.45  # quiet standing: the centre of mass over the foot about 45% of its length from the heel (it sways about this point)


def _balance_stance(h, yaw_deg, frac=BALANCE_FRAC, iters=8, carry=None):
    """Standing: lean the whole body about the line through both ankles (soles re-levelled after each turn) until the centre of
    mass lies over the feet at frac of the sole length from the heels. A rigid A-pose stands with the centre of mass near the heels
    of some bodies (the adult man topples backwards over his heels without it, under settle2 as well)."""
    carry = list(getattr(h, "_carry_people", []) if carry is None else carry)
    Rz = R.from_euler("z", yaw_deg, degrees=True)
    fwd, ax = Rz.apply([0.0, -1.0, 0.0]), Rz.apply([1.0, 0.0, 0.0])

    def err():
        P = np.vstack([_sole_pads(h, s_) for s_ in "LR"])
        heel, toe = (P @ fwd).min(), (P @ fwd).max()
        return float(_com(h, carry) @ fwd - (heel + frac * (toe - heel)))

    def turn(phi):
        c = 0.5 * (h.world_pos("foot.L") + h.world_pos("foot.R"))
        q = h.data.qpos[h.root_adr : h.root_adr + 7].copy()
        Rr = R.from_rotvec(ax * phi)
        h.set_root(pos=c + Rr.apply(q[:3] - c), rot=Rr * R.from_quat(q[3:], scalar_first=True))
        _level_feet(h, iters=2)
        _follow(h, carry, q)

    e = err()
    for _ in range(iters):
        if abs(e) < 0.002:
            break
        # a small turn about the ankles moves the centre of mass forward by about its height x angle
        hc = float(_com(h, carry)[2] - h.world_pos("foot.L")[2])
        turn(-e / max(hc, 0.2) * np.sign(np.cross(ax, [0, 0, 1.0]) @ fwd))
        e = err()
    return e


def _feet_down(h, floor_z, clear=0.004):
    """Seated: knee flexion of each leg (and the ankle the opposite way, sole level) so the sole comes down to the floor when the
    seat allows (else the foot hangs, as a child's on a dining chair)."""
    for s in "LR":
        lo = f"lowerleg01.{s}"
        q0 = h.jio.get_angles(lo).copy()

        def low(df):
            q = q0.copy()
            q[0] = q0[0] + np.radians(df)
            h.jio.set_angles(lo, q)
            h.mj.mj_kinematics(h.model, h.data)
            return h.lowest_point([f"foot.{s}"])

        a, b = -10.0, 15.0  # a small knee change only (larger ones threw the legs on release)
        best = min(
            np.linspace(a, b, 26),
            key=lambda df: abs(low(df) - (floor_z + clear)) if low(df) >= floor_z + clear - 1e-4 else 1e9,
        )
        low(best)


RX_FOREARM_UP_DEG = 25.0  # "forward": the upper arm this far forward of hanging, the forearm level, held out in front
RX_WRIST_ABOVE_M = 0.022  # palm up on a support: the wrist joint this far above it (adult; scaled by hand length)
RX_ARMREST_IN_M = 0.03  # the wrist this far behind the armrest's front end (the open hand reaches past it)


def _fwd_axes(h):
    """Horizontal forward and outward-left directions of the person (from the root's -y and +x axes)."""
    Rr = R.from_quat(h.data.qpos[h.root_adr + 3 : h.root_adr + 7], scalar_first=True)
    f = Rr.apply([0.0, -1.0, 0.0])
    f[2] = 0.0
    f /= np.linalg.norm(f)
    return f, np.cross([0.0, 0.0, 1.0], f)  # left = z x forward


def _support_box(m, d, names, near, side_dir):
    """The furniture box among geoms named like `names` nearest to `near` on the side side_dir: (centre, half extents along the
    world axes)."""
    best = None
    for g in range(m.ngeom):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
        if not any(nm.startswith(n) for n in names) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_BOX:
            continue
        c = d.geom_xpos[g]
        if (c - near) @ side_dir < 0:
            continue
        dist = np.linalg.norm((c - near)[:2])
        if best is None or dist < best[0]:
            Rg = d.geom_xmat[g].reshape(3, 3)
            best = (dist, c.copy(), np.abs(Rg) @ m.geom_size[g])
    return None if best is None else best[1:]


def receive_arm(h, how, side, sc, posture=None):
    """Pose the receiving arm on top of the base opening and turn the palm up (handover.palm_up):
      forward   upper arm RX_FOREARM_UP_DEG forward of hanging, forearm level and forward (standing; seated without an armrest);
      armrest   forearm on the armrest on that side, the wrist RX_ARMREST_IN_M behind its front end (the open hand past it);
      side      lying: the arm out on the mattress beside the body, about 30 deg from the trunk, elbow a little bent.
    Returns the palm's angle from vertical (deg)."""
    from . import handover

    m, d = h.model, h.data
    sx = 1.0 if side == "L" else -1.0
    sh = h.world_pos(f"upperarm01.{side}")
    up, fo = h.arm_length(side)
    scale = handover.site_defs(h)[f"geometry.{side}"]["hand_len"] / handover.ADULT_HAND_M
    fwd, left = _fwd_axes(h)
    out = sx * left
    if how == "forward":
        a = np.radians(RX_FOREARM_UP_DEG)
        elbow = sh + up * (np.sin(a) * fwd - np.cos(a) * np.array([0, 0, 1.0])) + 0.03 * out
        tgt = elbow + fo * fwd
        pole = tuple(out * 1.0 + np.array([0, 0, -1.0]))
    elif how == "armrest":
        box = _support_box(m, d, ("glider_arm", "sofa_arm", "chair_arm"), sh, out)
        if box is None:
            raise ValueError("no armrest on that side")
        c, half = box
        front = c + fwd * abs(half @ np.abs(fwd))
        tgt = np.array([c[0], c[1], 0.0]) + fwd * ((front - c) @ fwd - RX_ARMREST_IN_M)
        tgt[2] = c[2] + half[2] + RX_WRIST_ABOVE_M * scale
        tgt[:2] = np.array([c[0], c[1]]) + fwd[:2] * ((tgt - c) @ fwd)  # on the armrest's centre line
        pole = tuple(
            -fwd - 0.5 * np.array([0, 0, 1.0]) + 0.15 * out
        )  # the elbow back along the armrest: the forearm lies on it
    elif how == "side":
        Rr = R.from_quat(d.qpos[h.root_adr + 3 : h.root_adr + 7], scalar_first=True)
        lat, feet = Rr.apply([sx, 0.0, 0.0]), Rr.apply([0.0, 0.0, -1.0])
        L = up + fo
        tgt = sh + L * 0.92 * (np.sin(np.radians(30)) * lat + np.cos(np.radians(30)) * feet)
        mat_top = sc["frames"]["bed"][0][2] if "bed" in sc["frames"] else sh[2] - 0.08
        tgt[2] = mat_top + RX_WRIST_ABOVE_M * scale + 0.004
        pole = (0.0, 0.0, -1.0)
    else:
        raise KeyError(how)
    h.reach(side, tgt, pole=pole)
    ang = handover.palm_up(h, side)
    _clamp_rom(h)
    h.mj.mj_kinematics(m, d)
    return ang


PALM_ABOVE = {
    "up": 0.022,
    "down": 0.030,
    "medial": 0.030,
}  # wrist joint above the support it rests on (adult; x hand scale)


def member_arm_target(h, sc, side, place, palm):
    """(wrist target, elbow pole) of a member's arm preset place:
    lap / knee     palm on the thigh (halfway / near the knee);  knee_top  on top of the knee (cross-legged)
    lap_mid        both hands together in the middle of the lap (cupped: a small bowl)
    hook           forearm forward, elbow about 70 deg, hand about level with the hip (a bag handle hooked over the fingers)
    chest          held forward at chest height;  surface   forearm on the table or desk in front
    side_down      lying: the arm along the side on the mattress;  back_out  standing: arms about 20 deg out and back"""
    from . import handover

    m, d = h.model, h.data
    sx = 1.0 if side == "L" else -1.0
    sh = h.world_pos(f"upperarm01.{side}")
    up_, fo_ = h.arm_length(side)
    L = up_ + fo_
    scale = handover.site_defs(h)[f"geometry.{side}"]["hand_len"] / handover.ADULT_HAND_M
    above = PALM_ABOVE[palm] * scale
    f, left = _fwd_axes(h)
    out, z = sx * left, np.array([0.0, 0.0, 1.0])
    pole = out - z
    if place in ("lap", "knee", "lap_mid"):
        hip, knee = h.world_pos(f"upperleg01.{side}"), h.world_pos(f"lowerleg01.{side}")
        t = {"lap": 0.5, "knee": 0.78, "lap_mid": 0.55}[place]
        p = hip + t * (knee - hip)
        top = p[2] + h.capsules[f"upperleg01.{side}"][2]
        if place == "lap_mid":
            mid = 0.5 * (h.world_pos("upperleg01.L") + h.world_pos("upperleg01.R"))
            p = p + out * ((mid - p) @ out + 0.035 * scale)
            top = max(top, p[2] + 0.02)
        else:
            p = p - 0.02 * scale * out
        tgt = np.r_[p[:2], top + above]
    elif place == "knee_top":
        k = h.world_pos(f"lowerleg01.{side}")
        tgt = k + z * (h.capsules[f"lowerleg01.{side}"][2] + above) + 0.03 * f
    elif place == "beside_pad":
        c, yaw = sc["frames"]["changing"]
        Rf = R.from_euler("z", yaw, degrees=True)
        tgt = np.asarray(c, float) + Rf.apply(CHANGING_RX_HAND)
        pole = out - z + 0.3 * f
    elif place == "hook":
        tgt = sh + f * 0.42 * L - z * 0.55 * L
    elif place == "chest":
        tgt = sh + f * 0.45 * L - z * 0.18 * L
    elif place == "surface":
        box = _support_box(m, d, ("study_desk", "dining_top", "desk", "table"), sh, f)
        if box is None:
            raise ValueError("no table or desk in front")
        c, half = box
        tgt = sh + f * 0.42 * L - out * 0.04 * scale
        tgt[2] = c[2] + half[2] + above
        pole = out - z + 0.3 * f
    elif place == "side_down":
        Rr = R.from_quat(d.qpos[h.root_adr + 3 : h.root_adr + 7], scalar_first=True)
        lat, feet = Rr.apply([sx, 0.0, 0.0]), Rr.apply([0.0, 0.0, -1.0])
        tgt = sh + feet * 0.85 * L + lat * 0.10 * L
        mat_top = sc["frames"]["bed"][0][2] if "bed" in sc["frames"] else sh[2] - 0.08
        tgt[2] = mat_top + above + 0.004
        pole = (0.0, 0.0, -1.0)
    elif place == "back_out":
        v = -z + 0.36 * out - 0.18 * f
        tgt = sh + 0.92 * L * v / np.linalg.norm(v)
        pole = out + 0.3 * f
    else:
        raise KeyError(place)
    return np.asarray(tgt, float), tuple(np.asarray(pole, float))


def pose_arms(h, sc, arms):
    """Place each listed arm (member_arm_target), orient the palm (handover.orient_palm), shape the fingers. Returns {side: palm
    angle error (deg)}."""
    from . import handover

    f, left = _fwd_axes(h)
    out = {}
    for side in sorted(arms):
        place, palm, fingers = arms[side]
        sx = 1.0 if side == "L" else -1.0
        tgt, pole = member_arm_target(h, sc, side, place, palm)
        h.reach(side, tgt, pole=pole)
        normal = {"up": (0, 0, 1.0), "down": (0, 0, -1.0), "medial": tuple(-sx * left)}[palm]
        fdir = tuple(-np.array([0, 0, 1.0]) + 0.2 * f) if place == "back_out" else None
        out[side] = round(handover.orient_palm(h, side, normal, fdir), 1)
        handover.shape_fingers(h, side, fingers)
    _clamp_rom(h)
    h.mj.mj_kinematics(h.model, h.data)
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
def small_scene(opening, roles=None, prefixes=("ma_", "mb_"), extra_world=""):
    """Build the small scene of an opening: floor, its furniture, the member(s). Returns dict(model, data, people=[(human, posture)],
    frames={kind: frame}). extra_world: more world XML (review renders: a room around the scene)."""
    from robocare.physics.model import build

    spec = OPENINGS[opening]
    roles = list(roles or (spec["roles"] if spec.get("pair") else spec["roles"][:1]))
    world, frames = (
        FLOOR + '<light pos="0 -2 3" dir="0 1 -1.2" diffuse="0.7 0.7 0.7"/>' + extra_world,
        {"floor": (np.zeros(3), 0.0)},
    )
    for kind, at, yaw in spec["furniture"]:
        x, fr = furniture_xml(kind, at, yaw)
        world += x
        frames[kind] = fr
    for name in spec.get("objects", ()):
        world += object_xml(name)
    hs = [household.make_member(r, prefixes[k], opening=opening) for k, r in enumerate(roles)]
    rx = spec.get("receive")
    for h in hs:  # the receiving member: its Body holds the posed arms (member_body)
        h._receive = rx["side"] if rx and h.role in rx["who"] else None
        mine = spec.get("hold_role") in (None, h.role)
        h._hold = (
            (sorted(rx.get("arms") or {}) or [rx["side"]])
            if h._receive
            else (list(spec.get("hold_arms", ())) if mine else [])
        )
        if rx and rx.get("arms") and spec.get("hold_arms") and mine:
            h._hold = sorted(set(h._hold) | set(spec["hold_arms"]))
        h._carry_arms = list(spec.get("carry_arms", ())) if mine else []
        h._hold_legs = spec.get("hold_legs") or None
    # one inactive pelvis weld per person (settle2 holds the pelvis while the spring zeros are set; never active in a published state)
    eq = "".join(f'<weld name="{WELD}{h.prefix}" body1="world" body2="{h.prefix}root" active="false"/>' for h in hs)
    if spec.get("grip"):
        eq += grip_xml(spec["grip"], {h.role: h.prefix for h in hs})
    assets = '<material name="room_floor" rgba="0.62 0.48 0.36 1"/>' if 'material="room_floor"' in world else ""
    model, data = build(dict(assets=assets, world=world, equality=eq), hs)
    postures = spec["posture"] if isinstance(spec["posture"], tuple) else (spec["posture"],) * len(hs)
    objs = [Obj(model, data, name) for name in spec.get("objects", ())]
    return dict(model=model, data=data, people=list(zip(hs, postures)), frames=frames, opening=opening, objects=objs)


# ---------------------------------------------------------------------------------------------------------------------------------
# settle2: the S01 resident's opening method (as for the S04 room's seated openings):
#   pelvis welded where it was posed; spring zeros = the posed angles; settled under the weld, the supported joints re-zeroed to
#   their settled angles twice; the weld released; two free falls each followed by a re-zero of the supported joints; then until
#   pelvis, chest, head and feet move < 0.5 mm in 2 s; re-zeroed once more and 1 s.
#   Joints held by active tone (HOLD, by posture) keep the posed angle as their zero in every round: re-zeroing them would remove the
#   preload that holds an unsupported segment against gravity, and the posture would sag round after round (the S01 ratchet).
WELD = "hhweld_"
# The held-baby convention (docs/household.md): a carer's grip on the baby she carries is a soft, breakable weld between
# the carrying forearm and the baby's pelvis - the hand and arm holding it, not a hidden pin: compliant (GRIP_SOLREF) and released
# for good (eq_active = 0) when its force exceeds GRIP_BREAK_N (a firm pull by the robot or a fall). It is made at the posed relative
# pose and re-made from the published records (apply_grip). Anyone stepping such a scene calls grips_step(model, data) after each
# physics step (the small scenes' _stepper does).
GRIP = "hhgrip_"
GRIP_SOLREF = "0.02 1"
GRIP_BREAK_N = 50.0
GRIP_BREAK_S = 0.05
ANCHOR_BREAK_N = 200.0
_GRIP_OVER = weakref.WeakKeyDictionary()


def _capture_grips(data):
    return _GRIP_OVER.get(data, {}).copy()


def _restore_grips(data, saved):
    if saved:
        _GRIP_OVER[data] = saved.copy()
    else:
        _GRIP_OVER.pop(data, None)


def grip_xml(grip, prefixes):
    """grip = (holder role, holder bone, held role, held bone), or a list of them; holder role None: the world (a heel resting on
    the rug: floor_cross_sofa). prefixes {role: prefix}."""
    grips = [grip] if isinstance(grip[0], (str, type(None))) else list(grip)
    out = ""
    for cr, cb_, hr, hb in grips:
        b1 = "world" if cr is None else f"{prefixes[cr]}{cb_}"
        if hr.startswith("obj:"):  # a hand holding an object (standing_basket: a hand on each handle)
            on = hr[4:]
            out += (
                f'<weld name="{GRIP}{on}_{cb_}" body1="{b1}" body2="{on}_root" active="false" solref="{GRIP_SOLREF}"/>'
            )
            continue
        out += (
            f'<weld name="{GRIP}{prefixes[hr]}{hb}" body1="{b1}" body2="{prefixes[hr]}{hb}" active="false" '
            f'solref="{GRIP_SOLREF}"/>'
        )
    return out


def apply_grip(model, data):
    """Make every grip of the scene at the current relative pose of its two bodies and switch it on. Returns {name: residual mm}."""
    from robocare.physics import step

    step.register_state("held_grip_ticks", _capture_grips, _restore_grips)
    _GRIP_OVER.pop(data, None)
    mujoco.mj_kinematics(model, data)
    out = {}
    for e in range(model.neq):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or ""
        if not name.startswith(GRIP):
            continue
        b1, b2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        R1 = R.from_quat(data.xquat[b1], scalar_first=True) if b1 else R.identity()
        rel_p = R1.inv().apply(data.xpos[b2] - data.xpos[b1])
        rel_q = (R1.inv() * R.from_quat(data.xquat[b2], scalar_first=True)).as_quat(scalar_first=True)
        model.eq_data[e, :] = 0
        model.eq_data[e, 3:6] = rel_p
        model.eq_data[e, 6:10] = rel_q
        model.eq_data[e, 10] = 1.0
        data.eq_active[e] = 1
    mujoco.mj_forward(model, data)
    for e in range(model.neq):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or ""
        if name.startswith(GRIP):
            rows = [
                i
                for i in range(data.nefc)
                if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and data.efc_id[i] == e
            ]
            out[name] = round(float(np.linalg.norm(data.efc_pos[rows[:3]])) * 1000, 3) if rows else None
    return out


def grips_step(model, data):
    """Release every active grip whose force has stayed above GRIP_BREAK_N for GRIP_BREAK_S (a sustained pull, not a contact
    impulse); for good: a broken grip is not re-made. While a settle weld (hhweld_) holds anyone the grips do not break (settling
    loads the arm against a pinned pelvis). Returns the names released this step."""
    gone = []
    ticks = _GRIP_OVER.setdefault(data, {})
    pinned = any(
        data.eq_active[e] and (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(WELD)
        for e in range(model.neq)
    )
    for e in range(model.neq):
        if not data.eq_active[e]:
            continue
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or ""
        if not name.startswith(GRIP):
            continue
        rows = [
            i
            for i in range(data.nefc)
            if data.efc_type[i] == mujoco.mjtConstraint.mjCNSTR_EQUALITY and data.efc_id[i] == e
        ]
        lim = (
            GRIP_BREAK_N if model.eq_obj1id[e] else ANCHOR_BREAK_N
        )  # a heel resting on the rug (world): a firmer friction hold
        over = (not pinned) and rows and float(np.linalg.norm(data.efc_force[rows[:3]])) > lim
        if not over:
            ticks.pop(name, None)
            continue
        ticks[name] = ticks.get(name, 0) + 1
        if ticks[name] * model.opt.timestep >= GRIP_BREAK_S:
            data.eq_active[e] = 0
            ticks.pop(name)
            gone.append(name)
    return gone


UPRIGHT = ("spine05", "spine03", "spine01", "neck01", "head", "upperleg01")
STAND_TONE = UPRIGHT  # standing: the joints whose spring zeros follow the posture tone (settle2.stand_tone)
HOLD = {
    "m_sit": UPRIGHT,
    "m_sit_sofa": UPRIGHT,
    "m_lap": UPRIGHT,
    # standing: the legs carry the body by tone (knees locked at their extension stop), everything above them too
    "m_stand": UPRIGHT + ("lowerleg01", "foot"),
    "m_kneel": UPRIGHT + ("lowerleg01",),
    "m_lie": (),
}
TRACK = ("root", "spine01", "head", "foot.L", "foot.R")


def rezero_names(body, posture):
    """Joints whose spring zero is reset to the settled angle (supported parts). Kept at their posed zero: the posture's HOLD (the
    S01 resident's own postures: joints.ACTIVE_HOLD), plus body.extra_hold (a receiving arm, handover.hold_bones)."""
    from . import joints

    hold = tuple(HOLD[posture] if posture in HOLD else joints.ACTIVE_HOLD.get(posture, UPRIGHT)) + tuple(
        getattr(body, "extra_hold", ())
    )
    return [n for n in body.joint_names() if not any(n == x or n.startswith(x + ".") for x in hold)]


def settle2(
    m,
    d,
    people,
    bodies,
    advance,
    settle_s=2.0,
    rezero_s=1.0,
    free_s=2.0,
    fall_max_s=12.0,
    tol_m=5e-4,
    stand_yaw=0.0,
    floor_z=0.0,
):
    """Settle the posed people of a small scene (every one at once: the pelvis welds hold them all while their zeros are set).
    Returns a log dict."""
    for h, _ in people:
        _clamp_rom(h)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    eids = []
    for h, _ in people:
        e = resolve(m, "equality", WELD + h.prefix)
        rid = m.body(h.prefix + "root").id
        m.eq_data[e, :] = 0
        m.eq_data[e, 3:6] = d.xpos[rid]
        m.eq_data[e, 6:10] = d.xquat[rid]
        m.eq_data[e, 10] = 1.0
        d.eq_active[e] = 1
        eids.append(e)
    names = [rezero_names(b, posture) for b, (_, posture) in zip(bodies, people)]
    stand = any(posture == "m_stand" for _, posture in people)

    def run(seconds):
        for _ in range(int(round(seconds / m.opt.timestep))):
            advance()

    # Standing posture tone: the held joints of a standing member (STAND_TONE: hips, trunk, neck, head) are posed upright, but their
    # springs alone sag under the trunk's weight (the hips flexed 6.5 deg, the trunk leaned 18-24 deg forward, the head 23 cm ahead of
    # the ankles). Postural muscles hold the posture, not a fixed torque: each re-zero round the spring zeros of these joints move
    # against part of the remaining deflection. Under the pelvis weld the legs do not yet carry the trunk, so the upper
    # body adapts first. The hips join in after release. No controller runs in the published scene.
    tone = [dict() for _ in bodies]

    def stand_tone(*, welded=False):
        for (h, posture), b, off in zip(people, bodies, tone):
            if posture != "m_stand":
                continue
            for name, qi, _, _ in b.hinges:
                if welded and name.startswith("upperleg"):
                    continue
                if any(name == x or name.startswith(x + ".") for x in STAND_TONE):
                    off[name] = off.get(name, np.zeros(len(qi))) - 0.4 * (d.qpos[qi] - b.target[name])

    def rezero():
        for b, nm, off in zip(bodies, names, tone):
            b.retarget(nm)
            b.set_spring(offsets=dict(off))

    for b in bodies:
        b.retarget(None)
        b.set_spring(offsets={})
    for k_, dur in enumerate((settle_s, rezero_s, rezero_s)):
        run(dur)
        stand_tone(welded=True)
        if k_ == 0 and stand:
            # standing: the trunk and hips have taken their deflection under the weld; lean the whole body about the ankles until the
            # centre of mass is over the feet again (joint angles kept, soles re-levelled), move the welds there, keep the feet's zeros
            for (h, posture), b, e in zip(people, bodies, eids):
                if posture != "m_stand":
                    continue
                _balance_stance(h, stand_yaw, getattr(h, "balance_frac", BALANCE_FRAC))
                before = _root7(h)
                h.rest_on(floor_z + 0.002, names=["foot"])
                carried = list(getattr(h, "_carry_people", []))
                _follow(h, carried, before)
                d.qvel[:] = 0
                mujoco.mj_forward(m, d)
                for x in [h] + carried:  # move the pelvis welds of h and of the people h carries
                    ex = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_EQUALITY, WELD + x.prefix)
                    if ex < 0:  # a carried object has no weld (it rests in her hands)
                        continue
                    rid = m.body(x.prefix + "root").id
                    m.eq_data[ex, 3:6] = d.xpos[rid]
                    m.eq_data[ex, 6:10] = d.xquat[rid]
                b.retarget([n for n in b.joint_names() if n.startswith("foot")])
        rezero()
    for e in eids:
        d.eq_active[e] = 0
    d.qvel[:] = 0
    for dur in (free_s, free_s):
        run(dur)
        stand_tone()
        rezero()
    track = [m.body(h.prefix + k).id for h, _ in people for k in TRACK]
    hist = [d.xpos[track].copy()]
    extra = 0
    for extra in range(1, int(fall_max_s) + 1):
        run(1.0)
        hist.append(d.xpos[track].copy())
        if len(hist) >= 3 and float(np.max(np.linalg.norm(hist[-1] - hist[-3], axis=1))) < tol_m:
            break
    for _ in range(2):  # the last re-zero rounds (light fingers come to rest against what they touch)
        stand_tone()
        rezero()
        run(1.0)
    return dict(
        extra_fall_s=extra,
        last_move_mm=round(
            1000 * float(np.max(np.linalg.norm(hist[-1] - hist[-3], axis=1))) if len(hist) >= 3 else -1, 2
        ),
        qvel_max_end=round(float(np.abs(d.qvel).max()), 4),
    )


def _stepper(model, data, bodies):
    from robocare.physics import step as sim_contact

    grips = any(
        (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(GRIP) for e in range(model.neq)
    )

    def advance():
        sim_contact.step(model, data)
        for b in bodies:
            b.step()
        if grips:
            grips_step(model, data)

    return advance


def _pinned(advance, data, others):
    """advance() with the other people's whole qpos and qvel written back after every step (kinematic support while one body is
    calibrated)."""
    keep = [(b.qslice, data.qpos[b.qslice].copy(), b.vslice) for b in others]

    def fn():
        advance()
        for qs, q0, vs in keep:
            data.qpos[qs] = q0
            data.qvel[vs] = 0

    return fn


def _slices(model, h):
    from .opening import Body

    gb = Body(model, h.data, h)
    return gb


def pose_diag(sc):
    """Numbers of a posed scene (pose tuning): key points per person, the smallest distance between people, between each person and
    the furniture/objects, and the nearest pair of shapes."""
    from . import contact_body

    m, d = sc["model"], sc["data"]
    mujoco.mj_forward(m, d)
    out = {}
    names = (
        "root",
        "head",
        "upperleg01.L",
        "lowerleg01.L",
        "foot.L",
        "lowerleg01.R",
        "lowerarm01.L",
        "wrist.L",
        "wrist.R",
    )
    G = {h.prefix: contact_body.geoms_of(m, h.prefix) for h, _ in sc["people"]}
    other = [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0 or not any(g in gs for gs in G.values())]
    ft = np.zeros(6)

    def near(ga, gb):
        best = (1.0, None)
        for g in ga:
            for o in gb:
                if (
                    g == o
                    or np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[o]) > m.geom_rbound[g] + m.geom_rbound[o] + 0.1
                ):
                    continue
                dd = mujoco.mj_geomDistance(m, d, g, o, 0.1, ft)
                if dd < best[0]:
                    best = (
                        dd,
                        (
                            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g),
                            mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o),
                        ),
                    )
        return round(best[0] * 1000, 1), best[1]

    for h, _ in sc["people"]:
        out[h.role] = {n: np.round(h.world_pos(n), 3).tolist() for n in names}
        out[h.role]["near_world_mm"] = near(
            list(G[h.prefix]), [g for g in other if m.geom_contype[g] or m.geom_conaffinity[g]]
        )
    for o in sc.get("objects", []):
        out[o.name] = dict(
            pos=np.round(d.qpos[o.root_adr : o.root_adr + 3], 3).tolist(),
            near_people_mm=near(_geoms(o), [g for gs in G.values() for g in gs]),
        )
    ps = [h for h, _ in sc["people"]]
    if len(ps) == 2:
        out["between_mm"] = near(list(G[ps[0].prefix]), list(G[ps[1].prefix]))
    return out


def make_opening(opening, roles=None, settle_s=6.0, verbose=True, method="settle2", posed_view=None, pose_only=False):
    """Pose -> lower onto the support -> settle2 (default; method="calib": the older spring-offset calibration with the others
    pinned, then release and settle) -> record. Returns (scene dict, records {key: record})."""
    from .body import calibrate_here
    from .opening import lift_out, lower_onto

    sc = small_scene(opening, roles)
    m, d = sc["model"], sc["data"]
    people = sc["people"]
    spec = OPENINGS[opening]
    base = base_of(opening)
    sup = spec["support"]
    frame = sc["frames"][sup] if sup in sc["frames"] else sc["frames"]["floor"]
    if base == "kneel_crib":
        frame = sc["frames"]["floor"]
    t0 = time.time()
    bodies = []
    for slot, (h, posture) in enumerate(people):
        bodies.append(household.member_body(m, d, h, posture, slot=slot))
    # pose
    for h, _ in people:
        h._cross_tilt = spec.get("cross_tilt")
        h._scene_objects = {o.name: o for o in sc.get("objects", [])}
        h._lap_hold = spec.get("lap_hold")
        h._free_hand = spec.get("free_hand") if h.role == spec.get("hold_role") else None
    partner = None
    for h, posture in people[::-1] if base == "changing_hand" else people:
        if base == "lap" and h.role == "baby":
            pose_member(h, "lap", frame, partner=partner)
        elif base == "changing_hand" and h.role == "baby":
            pose_member(h, "changing", sc["frames"]["changing"])
        else:
            pose_member(h, base, sc["frames"][spec["pose_frame"]] if spec.get("pose_frame") else frame, partner=partner)
        if spec.get("back_to"):
            # leaning back against a piece of furniture (floor_cross_sofa): moved back until the back is SEAT_BAND_M off its front
            bk = R.from_euler("z", float(frame[1]), degrees=True).apply([0.0, 1.0, 0.0])
            fg = [
                g
                for g in range(m.ngeom)
                if int(m.geom_bodyid[g]) == 0
                and (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or "").startswith(spec["back_to"] + "_")
            ]
            _move_to_band(h, fg, -bk, SEAT_BAND_M, step=0.002)
        partner = h
    rx = spec.get("receive")
    if rx:
        for h, posture in people:
            if getattr(h, "_receive", None):
                if rx.get("arms"):
                    pose_arms(h, sc, rx["arms"])
                elif rx.get("how"):  # how None: the receiving hand was posed with the opening itself
                    receive_arm(h, rx["how"], rx["side"], sc, posture)
    mujoco.mj_forward(m, d)
    geo = [_slices(m, h) for h, _ in people]
    for b, g in zip(bodies, geo):
        b.qslice, b.vslice = g.q, g.v
    log = dict(opening=opening, roles=[h.role for h, _ in people])
    # place: out of the furniture (and the carer's lap), then down until touching
    for (h, _), b, g in zip(people, bodies, geo):
        b.update_shape(force=True)
        mujoco.mj_forward(m, d)
        if (base in ("lap", "glider_shoulder") and h.role == "baby") or base in CARRY_OPENINGS:
            # placed on the carer by the pose (the carer is no world support); a carrying carer stands exactly on the floor already and
            # must not move without the baby
            lift, low = np.zeros(3), 0.0
        else:
            lift, _l = lift_out(m, d, g, with_cover=False, max_lift=0.06)
            low = lower_onto(m, d, g, max_drop=0.10) if not np.any(lift) else 0.0
        log.setdefault("placed", []).append(
            dict(role=h.role, lift_mm=(np.asarray(lift) * 1000).round(1).tolist(), lowered_mm=round(low * 1000, 1))
        )
        b.retarget()
        b.update_shape(force=True)
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    for h, _ in people:  # a hand to be on a handle: how far its grasp site is from it (posed)
        if getattr(h, "_basket_grasp_err_mm", None):
            log["grasp_err_mm"] = h._basket_grasp_err_mm
    if spec.get("grip"):
        log["grip_mm"] = apply_grip(m, d)
    posed = {h.prefix: (h.world_pos("head"), h.world_pos("root")) for h, _ in people}
    posed_obj = {o.name: d.qpos[o.root_adr : o.root_adr + 3].copy() for o in sc.get("objects", [])}
    leg_idx = {
        h.prefix: np.concatenate(
            [h.jio.qpos_idx(b) for b in h.jio.hinge_bones() if b.startswith(("upperleg01", "lowerleg01"))]
        )
        for h, _ in people
    }
    posed_legs = {k: d.qpos[v].copy() for k, v in leg_idx.items()}
    if posed_view:  # a look at the posed state before any physics (debugging a pose)
        snapshot(m, d, people, posed_view)
    if pose_only:
        print(json.dumps(dict(pose=pose_diag(sc))), flush=True)
        return sc, {}
    advance = _stepper(m, d, bodies)
    if method == "settle2":
        log["settle2"] = settle2(
            m, d, people, bodies, advance, stand_yaw=float(frame[1]), floor_z=float(sc["frames"]["floor"][0][2])
        )
        log["kept"] = {
            h.role: dict(
                head_drop_mm=round(float(posed[h.prefix][0][2] - h.world_pos("head")[2]) * 1000, 1),
                root_shift_mm=round(float(np.linalg.norm(h.world_pos("root") - posed[h.prefix][1])) * 1000, 1),
            )
            for h, _ in people
        }
        for h, _ in people:  # the legs kept their pose (hip and knee angles; a crossed shin must not slide out)
            log["kept"][h.role]["legs_deg"] = round(
                float(np.degrees(np.abs(d.qpos[leg_idx[h.prefix]] - posed_legs[h.prefix]).max())), 1
            )
        for o in sc.get("objects", []):  # a carried object kept in her hands (it must not end on the floor)
            p1 = d.qpos[o.root_adr : o.root_adr + 3]
            log["kept"][o.name] = dict(
                head_drop_mm=round(float(posed_obj[o.name][2] - p1[2]) * 1000, 1),
                root_shift_mm=round(float(np.linalg.norm(p1 - posed_obj[o.name])) * 1000, 1),
            )
        log["seconds"] = round(time.time() - t0, 1)
        recs = {
            f"{h.role}/{opening}": dict(record(m, d, h, b, posture, frame, opening), method="settle2")
            for (h, posture), b in zip(people, bodies)
        }
        if verbose:
            print(json.dumps(log), flush=True)
        sc["bodies"], sc["log"] = bodies, log
        return sc, recs
    # calibrate each body with the others pinned
    for k, b in enumerate(bodies):
        others = [o for j, o in enumerate(bodies) if j != k]
        adv = _pinned(advance, d, others) if others else advance
        # lying: pelvis pinned while calibrating (as the S01 lying opening); every other posture falls freely each round (writing the
        # pinned pelvis back every step against a seat or the floor made the light hands and fingers diverge)
        pin = people[k][1] in ("m_lie", "m_stand")
        _, clog, _c = calibrate_here(
            b, adv, seconds=1.0, iters=5, cache=False, start="zero", extra_rounds=3, good_deg=0.8, pin_root=pin
        )
        log.setdefault("calib", []).append(
            dict(
                role=people[k][0].role,
                last=clog[-1]["max_joint_dev_deg"],
                worst=clog[-1]["worst"],
                free=clog[-1]["free_max_dev_deg"],
                free_worst=clog[-1]["free_worst"],
            )
        )
    # release and settle
    d.qvel[:] = 0
    mujoco.mj_forward(m, d)
    n = int(round(settle_s / m.opt.timestep))
    for _ in range(n):
        advance()
    # keep settling (up to 3 x settle_s more) until every joint of every person is still (|qvel| < 2 mrad/s or 2 mm/s)
    for _ in range(3 * n):
        if np.abs(d.qvel).max() < 0.002:
            break
        advance()
    vmax = float(np.abs(d.qvel).max())
    log["settle_s"], log["qvel_max_end"] = settle_s, round(vmax, 4)
    # the posture kept: how far the head came down and the pelvis moved from the posed opening (a person who slid off the seat or fell
    # over is still once settled, but is not the opening)
    log["kept"] = {
        h.role: dict(
            head_drop_mm=round(float(posed[h.prefix][0][2] - h.world_pos("head")[2]) * 1000, 1),
            root_shift_mm=round(float(np.linalg.norm(h.world_pos("root") - posed[h.prefix][1])) * 1000, 1),
        )
        for h, _ in people
    }
    log["seconds"] = round(time.time() - t0, 1)
    recs = {}
    for (h, posture), b in zip(people, bodies):
        recs[f"{h.role}/{opening}"] = record(m, d, h, b, posture, frame, opening)
    if verbose:
        print(json.dumps(log), flush=True)
    sc["bodies"], sc["log"] = bodies, log
    return sc, recs


def record(m, d, h, b, posture, frame, opening):
    """The published opening of one member: root pose in the support frame, every hinge angle and spring zero (degrees, by bone
    and axis), the body it was made for."""
    from . import contact_body

    io = h.jio
    p, yaw = np.asarray(frame[0], float), float(frame[1])
    Rf = R.from_euler("z", yaw, degrees=True)
    root = d.qpos[h.root_adr : h.root_adr + 7]
    rel_p = Rf.inv().apply(root[:3] - p)
    rel_q = (Rf.inv() * R.from_quat(root[3:7], scalar_first=True)).as_quat(scalar_first=True)
    joints, spring = {}, {}
    for bone in io.hinge_bones():
        names = io.dof_names(bone)
        qi = io.qpos_idx(bone)
        joints[bone] = {n: round(float(np.degrees(v)), 4) for n, v in zip(names, d.qpos[qi])}
        spring[bone] = {n: round(float(np.degrees(v)), 4) for n, v in zip(names, m.qpos_spring[qi])}
    return dict(
        role=h.role,
        opening=opening,
        posture=posture,
        body_qhash=contact_body._skin_qhash(h),
        receive=getattr(h, "_receive", None),
        hold=getattr(h, "_hold", []),
        carry=getattr(h, "_carry_arms", []),
        hold_legs=_hold_legs_rec(getattr(h, "_hold_legs", None)),
        finger_k=getattr(h, "_finger_k", None) or _default_finger_k(),
        rest_finger_k=getattr(h, "_rest_finger_k", None),
        root_rel=[round(float(x), 6) for x in np.r_[rel_p, rel_q]],
        joints_deg=joints,
        spring_deg=spring,
        support=OPENINGS[opening]["support"],
        objects=_object_poses(h, frame) or None,
    )


def _object_poses(h, frame):
    """The free objects h holds in this opening (standing_basket's hamper): pose [x y z qw qx qy qz] in the support frame."""
    out = {}
    p, yaw = np.asarray(frame[0], float), float(frame[1])
    Rf = R.from_euler("z", yaw, degrees=True)
    for name, ob in sorted(getattr(h, "_scene_objects", {}).items()):
        q = ob.data.qpos[ob.root_adr : ob.root_adr + 7]
        rq = (Rf.inv() * R.from_quat(q[3:7], scalar_first=True)).as_quat(scalar_first=True)
        out[name] = [round(float(x), 6) for x in np.r_[Rf.inv().apply(q[:3] - p), rq]]
    return out


def apply_objects(sc, rec, frame):
    """Put the scene's free objects where the record of the person holding them has them (a room does the same with its own copy
    of the object, e.g. its hamper, at that pose)."""
    p, yaw = np.asarray(frame[0], float), float(frame[1])
    Rf = R.from_euler("z", yaw, degrees=True)
    for ob in sc.get("objects", []):
        v = (rec.get("objects") or {}).get(ob.name)
        if v is None:
            continue
        ob.set_root(pos=p + Rf.apply(v[:3]), rot=Rf * R.from_quat(v[3:7], scalar_first=True))
        ob.data.qvel[ob.dof_adr : ob.dof_adr + 6] = 0


def _default_finger_k():
    from .handover import ARM_HOLD_FINGER_K

    return ARM_HOLD_FINGER_K


def load_openings(path=None):
    """The published openings ({key: record}) of a file (default: the household's); {} when it does not exist yet."""
    path = path or OPENINGS_FILE
    if not os.path.exists(path):
        return {}
    with open(path) as f:
        return json.load(f)


def apply_member_opening(h, key, frame=((0.0, 0.0, 0.0), 0.0), rec=None):
    """Put built member h into the published opening key ("<role>/<opening>") with the support's frame at frame = (point, yaw deg)
    in this model; leaves h._opening for member_body (its spring zero points come from the record). Returns the record."""
    from . import contact_body

    rec = rec or load_openings()[key]
    if rec["body_qhash"] != contact_body._skin_qhash(h):
        raise ValueError(f"the opening {key} was made for body {rec['body_qhash']}, not {contact_body._skin_qhash(h)}")
    io = h.jio
    d = h.data
    p, yaw = np.asarray(frame[0], float), float(frame[1])
    Rf = R.from_euler("z", yaw, degrees=True)
    rp, rq = np.asarray(rec["root_rel"][:3]), np.asarray(rec["root_rel"][3:7])
    d.qpos[h.root_adr : h.root_adr + 3] = p + Rf.apply(rp)
    d.qpos[h.root_adr + 3 : h.root_adr + 7] = (Rf * R.from_quat(rq, scalar_first=True)).as_quat(scalar_first=True)
    spring = {}
    for bone, ax in rec["joints_deg"].items():
        names = io.dof_names(bone)
        d.qpos[io.qpos_idx(bone)] = np.radians([ax[n] for n in names])
        spring[bone] = np.radians([rec["spring_deg"][bone][n] for n in names])
    d.qvel[io.vslice] = 0
    h.mj.mj_kinematics(h.model, d)
    h._opening = dict(state=rec["posture"], spring=spring, file=OPENINGS_FILE)
    h._receive = rec.get("receive")
    h._hold = rec.get("hold") or ([rec["receive"]] if rec.get("receive") else [])
    h._finger_k = float(rec.get("finger_k") or 0.0)  # the open hand's finger tone the opening was settled with
    h._rest_finger_k = rec.get("rest_finger_k")  # the resting hands' finger tone floor it was settled with (None: none)
    h._carry_arms = list(rec.get("carry") or [])
    h._hold_legs = rec.get("hold_legs") or None
    return rec


# ---------------------------------------------------------------------------------------------------------------------------------
HAND = ("wrist", "metacarpal", "finger")


def _arm_chain(bone):
    """Bones of the same arm below the elbow (a hand's own chain: not clipping)."""
    return bone.startswith(HAND + ("lowerarm01",))


def check(model, data, people, advance, seconds=5.0, sample_every=10, furniture=None):
    """Release from the current state and run `seconds`: per person the largest hinge change (deg) and the root drift (mm); the
    deepest penetration (mm) of each person's collision shapes into furniture / the floor, into another person, and of the hands
    into anything (furniture, other people, the own trunk and legs) measured with mj_geomDistance on all shapes regardless of
    collision bits. Acceptance (brief): drift <= 1 deg over 5 s, penetration <= 3 mm, no hand clipping (<= 3 mm)."""
    from . import contact_body

    m, d = model, data
    q0 = d.qpos.copy()
    hinge = {}
    for h, _ in people:
        io = h.jio
        hinge[h.prefix] = np.concatenate([io.qpos_idx(b) for b in io.hinge_bones()])
    roots = {h.prefix: h.root_adr for h, _ in people}
    gsets = {h.prefix: contact_body.geoms_of(m, h.prefix) for h, _ in people}
    own = {g: (P, bone) for P, gs in gsets.items() for g, bone in gs.items()}
    # furniture: the static geoms of the small scene (world body), or the given geoms (e.g. a free wheelchair and its cushion)
    furn = (
        list(furniture)
        if furniture is not None
        else [g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0 and (m.geom_contype[g] or m.geom_conaffinity[g])]
    )
    worst = {P: dict(furniture=0.0, person=0.0, hand=0.0, hand_what=None, furn_what=None) for P in gsets}
    drift = {P: 0.0 for P in gsets}
    drift_at = {P: None for P in gsets}
    hinge_names = {}
    for h, _ in people:
        io = h.jio
        hinge_names[h.prefix] = [f"{b}:{n}" for b in io.hinge_bones() for n in io.dof_names(b)]
    root_mm = {P: 0.0 for P in gsets}
    ft = np.zeros(6)

    def sample():
        for i in range(d.ncon):
            c = d.contact[i]
            if c.dist >= 0:
                continue
            a, b = int(c.geom[0]), int(c.geom[1])
            for x, y in ((a, b), (b, a)):
                if x in own:
                    P = own[x][0]
                    if y in own and own[y][0] != P:
                        worst[P]["person"] = min(worst[P]["person"], float(c.dist))
                    elif y not in own:
                        if c.dist < worst[P]["furniture"]:
                            worst[P]["furniture"] = float(c.dist)
                            worst[P]["furn_what"] = (own[x][1], mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, y))
        for P, gs in gsets.items():
            dq = np.abs(d.qpos[hinge[P]] - q0[hinge[P]])
            if float(np.degrees(dq.max())) > drift[P]:
                drift[P] = float(np.degrees(dq.max()))
                drift_at[P] = hinge_names[P][int(dq.argmax())]
            ra = roots[P]
            root_mm[P] = max(root_mm[P], float(np.linalg.norm(d.qpos[ra : ra + 3] - q0[ra : ra + 3]) * 1000))

    def hands():
        for P, gs in gsets.items():
            for g, bone in gs.items():
                if not bone.startswith(HAND):
                    continue
                side = bone[-2:]
                for o in list(own) + furn:
                    if o == g:
                        continue
                    if o in own:
                        P2, b2 = own[o]
                        if P2 == P and (
                            _arm_chain(b2)
                            and b2.endswith(side)
                            or b2.startswith(("upperarm01", "clavicle", "shoulder01"))
                        ):
                            continue
                    if np.linalg.norm(d.geom_xpos[g] - d.geom_xpos[o]) > m.geom_rbound[g] + m.geom_rbound[o] + 0.01:
                        continue
                    dd = mujoco.mj_geomDistance(m, d, g, o, 0.02, ft)
                    if dd < worst[P]["hand"]:
                        worst[P]["hand"] = float(dd)
                        worst[P]["hand_what"] = (
                            bone,
                            own[o][0] + own[o][1] if o in own else mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, o),
                        )

    mujoco.mj_forward(m, d)
    hands()
    n = int(round(seconds / m.opt.timestep))
    for k in range(n):
        advance()
        if k % sample_every == 0:
            sample()
    sample()
    hands()
    stops = at_stops(m, d, people)
    return {
        P: dict(
            drift_deg=round(drift[P], 3),
            drift_at=drift_at[P],
            root_mm=round(root_mm[P], 2),
            pen_furniture_mm=round(-worst[P]["furniture"] * 1000, 2),
            pen_furniture_at=worst[P]["furn_what"],
            pen_person_mm=round(-worst[P]["person"] * 1000, 2),
            hand_clip_mm=round(-worst[P]["hand"] * 1000, 2),
            hand_clip_at=worst[P]["hand_what"],
            at_stop=stops[P],
        )
        for P in gsets
    }


STOP_TOL_DEG = 0.5  # a hinge this close to an end of its range rests on its stop


def stop_kind(angle, limits, finger=False):
    """Angle and limits in radians. A large overshoot is a fault even at a neutral or intended stop."""
    lo, hi = limits
    margin = min(angle - lo, hi - angle)
    tol = np.radians(STOP_TOL_DEG)
    if margin < -tol:
        return "past"
    # Relaxed fingers and fully extended joints such as a straight knee may rest at neutral.
    if not finger and ((lo != 0 and angle - lo < tol) or (hi != 0 and hi - angle < tol)):
        return "at"
    return None


def at_stops(m, d, people):
    """Per person, hinges at a non-neutral stop, plus overshoots on any hinge. An opening may name intentional
    stops (OPENINGS[..]["at_stop"]: {role: ["bone:axis", ...]}). An overshoot never matches that exemption."""
    adr = {int(m.jnt_qposadr[j]): j for j in range(m.njnt)}
    out = {}
    for h, _ in people:
        io, hits = h.jio, []
        for b in io.hinge_bones():
            for qi, n in zip(io.qpos_idx(b), io.dof_names(b)):
                j = adr.get(int(qi))
                if j is None or not m.jnt_limited[j]:
                    continue
                kind = stop_kind(d.qpos[qi], m.jnt_range[j], b.startswith("finger"))
                if kind:
                    hits.append(f"{b}:{n}" + (" (past limit)" if kind == "past" else ""))
        out[h.prefix] = hits
    return out


ACCEPT = dict(drift_deg=1.0, pen_mm=3.0, hand_mm=3.0, object_mm=5.0)


def check_scene(sc, seconds=5.0):
    """check() of a small scene, its free objects (the hamper) counted with the furniture for penetration; returns (report, {object:
    how far it moved in the 5 s, mm})."""
    m, d = sc["model"], sc["data"]
    objs = sc.get("objects", [])
    furn = None
    p0 = {}
    if objs:
        furn = [
            g for g in range(m.ngeom) if int(m.geom_bodyid[g]) == 0 and (m.geom_contype[g] or m.geom_conaffinity[g])
        ]
        furn += [g for o in objs for g in o.geoms() if m.geom_contype[g] or m.geom_conaffinity[g]]
        p0 = {o.name: d.qpos[o.root_adr : o.root_adr + 3].copy() for o in objs}
    rep = check(m, d, sc["people"], sc["advance"], seconds=seconds, furniture=furn)
    moved = {
        o.name: round(float(np.linalg.norm(d.qpos[o.root_adr : o.root_adr + 3] - p0[o.name])) * 1000, 2) for o in objs
    }
    return rep, moved


def objects_kept(moved):
    return all(v <= ACCEPT["object_mm"] for v in moved.values())


KEPT_MM = 90.0  # settling may lower the head and move the pelvis at most this much from the posed opening


# An opening is a true rest, not a balance on a knife edge: run from the record as it is and `runs` more times with every hinge of every
# person moved by a uniform random amount within +-q_rad (seeded); every run must pass with the worst drift <= margin * the drift limit.
ROBUST = dict(runs=5, q_rad=1e-6, margin=0.5)


def robust_check(opening, roles, allrec=None):
    """Per role: dict(ok, worst_deg, at, run, failed=[runs that failed the opening checks])."""
    out = {r: dict(ok=True, worst_deg=-1.0, at=None, run=None, failed=[]) for r in roles}
    for run in range(ROBUST["runs"] + 1):  # run 0: the record as it is
        sc = _scene_from(opening, roles, allrec) if allrec is not None else opening_scene(opening, roles)
        m, d = sc["model"], sc["data"]
        rng = np.random.default_rng(run)
        for h, _ in sc["people"] if run else ():
            qi = np.concatenate([h.jio.qpos_idx(b) for b in h.jio.hinge_bones()])
            d.qpos[qi] += rng.uniform(-ROBUST["q_rad"], ROBUST["q_rad"], len(qi))
        mujoco.mj_forward(m, d)
        rep, moved = check_scene(sc)
        for h, _ in sc["people"]:
            r, o = rep[h.prefix], out[h.role]
            if r["drift_deg"] > o["worst_deg"]:
                o.update(worst_deg=r["drift_deg"], at=r["drift_at"], run=run)
            if not passed({h.prefix: r}) or not objects_kept(moved):
                o["failed"].append(run)
    for o in out.values():
        o["ok"] = not o["failed"] and o["worst_deg"] <= ROBUST["margin"] * ACCEPT["drift_deg"]
    return out


def passed(rep):
    return all(
        r["drift_deg"] <= ACCEPT["drift_deg"]
        and r["pen_furniture_mm"] <= ACCEPT["pen_mm"]
        and r["pen_person_mm"] <= ACCEPT["pen_mm"]
        and r["hand_clip_mm"] <= ACCEPT["hand_mm"]
        for r in rep.values()
    )


def opening_scene(opening, roles=None, extra_world=""):
    """The small scene of a published opening with its members in it and their bodies built from the record (as a room does it).
    Returns dict(model, data, people, bodies, advance, frames)."""
    sc = small_scene(opening, roles, extra_world=extra_world)
    m, d = sc["model"], sc["data"]
    recs = load_openings()
    spec = OPENINGS[opening]
    bodies = []
    for slot, (h, posture) in enumerate(sc["people"]):
        sup = spec["support"]
        frame = sc["frames"].get(sup, sc["frames"]["floor"])
        rec = apply_member_opening(h, f"{h.role}/{opening}", frame, rec=recs[f"{h.role}/{opening}"])
        apply_objects(sc, rec, frame)
        h._scene_objects = {o.name: o for o in sc.get("objects", [])}
    mujoco.mj_forward(m, d)
    if spec.get("grip"):
        apply_grip(m, d)
    for slot, (h, posture) in enumerate(sc["people"]):
        bodies.append(household.member_body(m, d, h, posture, slot=slot))
    sc["bodies"] = bodies
    sc["advance"] = _stepper(m, d, bodies)
    return sc


def publish(recs, checks):
    import fcntl

    with open(OPENINGS_FILE + ".lock", "w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        _publish(recs, checks)


def _publish(recs, checks):
    allrec = load_openings()
    for k, r in recs.items():
        r = dict(r, check=checks.get(k))
        allrec[k] = r
    tmp = OPENINGS_FILE + f".{os.getpid()}.tmp"
    with open(tmp, "w") as f:
        json.dump(dict(sorted(allrec.items())), f, indent=1)
    os.replace(tmp, OPENINGS_FILE)


def _main(argv=None):
    """python -m robocare.resident.household_poses make <opening> [--role R]  (settle, check from the record, publish if it passes)
    python -m robocare.resident.household_poses check <opening> [--role R]
    python -m robocare.resident.household_poses resettle <opening> [--role R]  (settle again from the published record, publish if
    it then passes; for a record that passes but is not robust)"""
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "check", "resettle"])
    ap.add_argument("opening")
    ap.add_argument("--role", action="append")
    ap.add_argument("--force", action="store_true", help="publish even if the check fails")
    ap.add_argument("--dry", action="store_true", help="make and check, do not publish")
    ap.add_argument("--method", default="settle2", choices=["settle2", "calib"])
    ap.add_argument("--view", help="save a MuJoCo snapshot (three views) of the checked state to this png")
    ap.add_argument("--posed-view", help="save a MuJoCo snapshot of the posed state (before any physics) to this png")
    ap.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=JSON",
        help="override a module constant for this run (pose tuning; implies --dry)",
    )
    ap.add_argument(
        "--pose-only", action="store_true", help="pose, print the pose diagnostics and the posed snapshot, no physics"
    )
    a = ap.parse_args(argv)
    for kv in a.set:
        k, v = kv.split("=", 1)
        if k not in globals():
            raise KeyError(k)
        globals()[k] = json.loads(v)
        import importlib  # run as __main__: the package's copy of this module too (household reads CARRY_K)

        setattr(importlib.import_module("robocare.resident.household_poses"), k, json.loads(v))
        a.dry = True
    spec = OPENINGS[a.opening]
    groups = [spec["roles"]] if spec.get("pair") else [[r] for r in (a.role or spec["roles"])]
    for roles in groups:
        if a.cmd == "make":
            sc, recs = make_opening(a.opening, roles, method=a.method, posed_view=a.posed_view, pose_only=a.pose_only)
            if a.pose_only:
                continue
            # check from the record, as a room will use it
            tmp_all = load_openings()
            tmp_all.update(recs)
            sc2 = _scene_from(a.opening, roles, tmp_all)
        elif a.cmd == "resettle":
            tmp_all = load_openings()
            recs = {f"{r}/{a.opening}": tmp_all[f"{r}/{a.opening}"] for r in roles}
            sc2 = _scene_from(a.opening, roles, tmp_all)
        else:
            sc2 = opening_scene(a.opening, roles)
        remake = a.cmd in ("make", "resettle")
        t0 = time.time()
        rep, objm = check_scene(sc2)
        dt = time.time() - t0
        ok = passed(rep) and objects_kept(objm)
        rob = robust_check(a.opening, roles, tmp_all if remake else None) if ok else {}
        ok = ok and all(v["ok"] for v in rob.values())
        # the lesson's "settle by resuming from the published state": when the record drifts once rebuilt, settle the rebuilt scene
        # (no weld: free rounds with re-zero of the supported joints), record it again and check again (at most twice)
        for _ in range(spec.get("resettles", 3) if remake else 0):
            if ok or any(
                r["pen_furniture_mm"] > ACCEPT["pen_mm"] or r["pen_person_mm"] > ACCEPT["pen_mm"] for r in rep.values()
            ):
                break
            sc3 = _scene_from(a.opening, roles, tmp_all)
            resettle(sc3)
            frame = sc3["frames"].get(spec["support"], sc3["frames"]["floor"])
            recs = {
                f"{h.role}/{a.opening}": dict(
                    record(sc3["model"], sc3["data"], h, b, posture, frame, a.opening), method="settle2+resettle"
                )
                for (h, posture), b in zip(sc3["people"], sc3["bodies"])
            }
            tmp_all.update(recs)
            sc2 = _scene_from(a.opening, roles, tmp_all)
            t0 = time.time()
            rep, objm = check_scene(sc2)
            dt = time.time() - t0
            ok = passed(rep) and objects_kept(objm)
            rob = robust_check(a.opening, roles, tmp_all) if ok else {}
            ok = ok and all(v["ok"] for v in rob.values())
            print(
                json.dumps(
                    dict(
                        resettled=True,
                        passed=ok,
                        drift={h.role: rep[h.prefix]["drift_deg"] for h, _ in sc2["people"]},
                        robust={r: (v["worst_deg"], v["at"]) for r, v in rob.items()},
                    )
                ),
                flush=True,
            )
        if a.cmd == "make":
            kmm = spec.get("kept_mm", KEPT_MM)
            omm = spec.get(
                "object_kept_mm", kmm
            )  # a carried object settles into the hands (it must not end on the floor)
            ok = ok and all(
                k["head_drop_mm"] <= (omm if r in spec.get("objects", ()) else kmm)
                and k["root_shift_mm"] <= (omm if r in spec.get("objects", ()) else kmm)
                for r, k in sc["log"]["kept"].items()
            )
            if (
                spec.get("max_grasp_err_mm") is not None
            ):  # the grip welds only where the hands really are on the handles
                ok = ok and all(
                    v <= spec["max_grasp_err_mm"] for v in sc["log"].get("grasp_err_mm", {"-": 1e9}).values()
                )
            if spec.get("legs_kept_deg") is not None:
                ok = ok and all(k.get("legs_deg", 0.0) <= spec["legs_kept_deg"] for k in sc["log"]["kept"].values())
        by_role = {
            h.role: dict(
                rep[h.prefix],
                **(
                    {"robust_worst_deg": rob[h.role]["worst_deg"], "robust_at": rob[h.role]["at"]}
                    if h.role in rob
                    else {}
                ),
            )
            for h, _ in sc2["people"]
        }
        if remake:  # every joint inside its comfortable range (comfort.py)
            from . import comfort

            for r in roles:
                bad = comfort.check(recs[f"{r}/{a.opening}"]["joints_deg"], r) if f"{r}/{a.opening}" in recs else []
                by_role[r] = dict(by_role[r], comfort=[f"{b_}:{x}={v}" for b_, x, v, _ in bad])
                ok = ok and not bad
        if a.view:
            snapshot(sc2["model"], sc2["data"], sc2["people"], a.view.replace(".png", f"_{'_'.join(roles)}.png"))
        if objm:
            by_role = dict(by_role, **{r: dict(by_role[r], objects_moved_mm=objm) for r in roles[:1]})
        print(
            json.dumps(
                dict(
                    opening=a.opening,
                    roles=roles,
                    passed=ok,
                    check=by_role,
                    ms_per_step=round(dt / (5.0 / sc2["model"].opt.timestep) * 1000, 3),
                )
            ),
            flush=True,
        )
        if remake and (ok or a.force) and not a.dry:
            publish(recs, {f"{r}/{a.opening}": dict(by_role[r], passed=ok) for r in roles})


def resettle(sc, free_s=2.0, rounds=3):
    """Settle a scene rebuilt from records (no weld): free rounds, each followed by a re-zero of the supported joints, then 1 s."""
    m, _d = sc["model"], sc["data"]
    names = [rezero_names(b, posture) for b, (_, posture) in zip(sc["bodies"], sc["people"])]
    for _ in range(rounds):
        for _ in range(int(round(free_s / m.opt.timestep))):
            sc["advance"]()
        for b, nm in zip(sc["bodies"], names):
            b.retarget(nm)
            b.set_spring(offsets={})
    for _ in range(int(round(1.0 / m.opt.timestep))):
        sc["advance"]()


def snapshot(model, data, people, path, size=(720, 900)):
    """Three MuJoCo views of a scene (a quick look at an opening, not a review render)."""
    from PIL import Image

    mujoco.mj_forward(model, data)
    r = mujoco.Renderer(model, size[1], size[0])
    c = np.mean([h.world_pos("spine03") for h, _ in people], 0)
    small = all(h.role == "baby" for h, _ in people)
    imgs = []
    for az, el in ((60, -12), (150, -18), (90, -55)):
        cam = mujoco.MjvCamera()
        cam.lookat[:] = c
        cam.distance, cam.elevation, cam.azimuth = (1.1 if small else 2.4), el, az
        r.update_scene(data, cam)
        imgs.append(r.render())
    r.close()
    Image.fromarray(np.concatenate(imgs, 1)).save(path)


def _scene_from(opening, roles, allrec):
    sc = small_scene(opening, roles)
    m, d = sc["model"], sc["data"]
    spec = OPENINGS[opening]
    bodies = []
    for h, posture in sc["people"]:
        frame = sc["frames"].get(spec["support"], sc["frames"]["floor"])
        rec = apply_member_opening(h, f"{h.role}/{opening}", frame, rec=allrec[f"{h.role}/{opening}"])
        apply_objects(sc, rec, frame)
        h._scene_objects = {o.name: o for o in sc.get("objects", [])}
    mujoco.mj_forward(m, d)
    if spec.get("grip"):
        apply_grip(m, d)
    for slot, (h, posture) in enumerate(sc["people"]):
        bodies.append(household.member_body(m, d, h, posture, slot=slot))
    sc["bodies"], sc["advance"] = bodies, _stepper(m, d, bodies)
    return sc


if __name__ == "__main__":
    _main()
