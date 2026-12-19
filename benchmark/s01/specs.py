"""Numbers and small helpers that describe S01's own built assets and that the room needs when it is assembled: the folding walker's
lock (geometry and the contact pairs the scene adds), the nasal cannula as worn, and a few dimensions of the oxygen concentrator, the
blister card and the pill organiser. Those few dimensions are copies of what the asset builders use, checked against the builders
by a test. They move into the assets' own descriptions with the asset pack."""
import math

import numpy as np

from roboaide.behaviors.devices import WALKER_LOCK_SIDES

OXYGEN_KNOB_DEG = 300.0                 # flow knob travel of the oxygen concentrator ...
OXYGEN_FLOW_FULL_LPM = 5.5              # ... and the flow at the end of it
BLISTER_CARD_Z = 0.0464                 # the blister card's origin above the table top
PILLBOX_PITCH_DEG = 51.42857142857143
PILLBOX_FLOOR_Z = 0.011


def pillbox_cell_center(k, r=0.038):
    """Centre of compartment k of the weekly pill organiser with the dial at zero."""
    a = math.radians(270 + k * PILLBOX_PITCH_DEG)
    return (r * math.cos(a), r * math.sin(a), PILLBOX_FLOOR_Z)


def spline3(pts, n=14):
    """Smooth curve through all control points (Catmull-Rom), with n segments between each pair of points. Used for the course of
    power cords on the floor: no straight runs and no corners of equal radius."""
    P_ = [np.asarray(p, float) for p in pts]
    P_ = [P_[0]] + P_ + [P_[-1]]
    out = []
    for i in range(1, len(P_) - 2):
        a, b, c, d = P_[i - 1], P_[i], P_[i + 1], P_[i + 2]
        for k in range(n):
            t = k / n
            out.append(0.5 * ((2 * b) + (-a + c) * t + (2 * a - 5 * b + 4 * c - d) * t * t + (-a + 3 * b - 3 * c + d) * t ** 3))
    out.append(P_[-2])
    return out


# ------------------------------------------------------------------ the folding walker's lock
OPEN_ORDER = ("right", "left")
PIN_RETRACTED_M = 0.020

PIN_RADIUS = 0.0045
PIN_OFFSET = 0.060
PIN_INWARD_DEG = 44.0
PIN_BOTTOM = 0.736
PIN_TOP = 0.816
STRIKE_BOTTOM = 0.744
STRIKE_TOP = 0.754
STRIKE_RADII = (0.050, 0.072)
SLOT_DEG = 6.0
CAP_CENTER_Z = 0.815
CAP_HALF = (0.016, 0.020, 0.005)
CAP_Y_OFFSET = 0.007

# Local polar angles from +Y: the direction of the fixed lock pin on the moving plate as the left side folds. The right plate is
# mirrored. The slot has a wall on both sides; the long arc keeps the pin pressing on the plate face while folding.
STRIKE_PATCHES = ((-20.0, -SLOT_DEG), (SLOT_DEG, 20.0), (20.0, 34.0),
                  (34.0, 48.0), (48.0, 62.0), (62.0, 76.0), (76.0, 90.0))
SIDE_COLLISION_PARTS = tuple(f"{part}_c0_{index}"
                             for part, count in (("frame", 7), ("front_extension", 2), ("rear_extension", 2))
                             for index in range(count))


def _walker_class(body):
    """The contact class of a walker_fold_lock piece from its asset material (materials.contact_of: its "contact" attribute, hard when unset)."""
    from roboaide.physics import materials
    from roboaide.physics.asset import description
    mat = description("walker_fold_lock")["bodies"][body].get("material") or materials.DEFAULT
    return materials.contact_of(mat)


def _mixed_attr(body_a, body_b):
    """solref / solimp of the explicit pair, mixed from the two pieces' classes as the engine mixes two geoms (materials.mixed)."""
    from roboaide.physics import materials
    sref, simp = materials.mixed(_walker_class(body_a), _walker_class(body_b))
    f = lambda v: " ".join(f"{x:.6g}" for x in v)
    return f'solref="{f(sref)}" solimp="{f(simp)}"'


def contact_pairs(prefix="walker"):
    """Explicitly restore pin-plate contact and collision between the left and right side frames; keep the exclusion of mating faces
    on the same side.
    solref / solimp: each pair takes the mix of its two pieces' material classes (materials.mixed, the
    same rule as selfcollide.mix and the engine), read from the walker_fold_lock asset: stainless pin on aluminium sector and aluminium
    frame on aluminium frame are hard + hard = the hard class (was a hand-set 0.006 1 / 0.008 1 with no measurement). Only the friction
    stays per pair (pin on its sector 0.23, frame on frame 0.32)."""
    pins = "".join(
        f'<pair geom1="{prefix}_{side}_lock_pin_prim0" geom2="{prefix}_{side}_lock_sector{i}" '
        f'condim="3" friction="0.23 0.23 0.001 0.0001 0.0001" {_mixed_attr(f"{side}_lock_pin", f"{side}_lock_strike")}/>'
        for side in WALKER_LOCK_SIDES for i in range(len(STRIKE_PATCHES))
    )
    cross_frame = "".join(
        f'<pair geom1="{prefix}_left_{left}" geom2="{prefix}_right_{right}" '
        f'condim="3" friction="0.32 0.32 0.001 0.0001 0.0001" '
        f'{_mixed_attr("left_" + left.rsplit("_c0_", 1)[0], "right_" + right.rsplit("_c0_", 1)[0])}/>'
        for left in SIDE_COLLISION_PARTS for right in SIDE_COLLISION_PARTS
    )
    return pins + cross_frame


# ------------------------------------------------------------------ the nasal cannula as worn in the semi-reclined opening
# Head data are in the coordinates of the head bone.
CANNULA_ASSET = "nasal_cannula_worn"
STOCK = "nasal_cannula"
CONNECTOR = "nasal_cannula_cannula"
HEAD = "worn_cannula_head"
ROUTE = "worn_cannula_tube_"
N_SEGMENTS = 86
TUBE_STEP = 0.026
TUBE_HALF = 0.0135
TUBE_R = 0.0025
FACE_R = 0.0016
PRONG_R = 0.0016
JUNCTION = (0.0, -0.089, -0.150)
PRONG_TIP = (0.0108, -0.1150, -0.0083)
BRIDGE_YZ = (-0.116, -0.016)

# the concentrator's outlet barb, in the connector body's frame. qa set 8 moved the worn cannula's origin to the bottom centre
# of its geometry (c = 0.0405, -0.1615, 0.463 in the old frame); the old values were (0.072, -0.138, 0.488), (0.0405, -0.163, 0.4775).
_BARB_ROOT, _BARB_TIP = (0.0315, 0.0235, 0.025), (0.0, -0.0015, 0.0145)
_OUTLET = np.asarray(_BARB_TIP)
OUTWARD = (_OUTLET - np.asarray(_BARB_ROOT)) / math.dist(_BARB_TIP, _BARB_ROOT)
TAIL = _OUTLET + OUTWARD * 0.012


def head_runs():
    for sign in (-1, 1):
        points = [(0.017, *BRIDGE_YZ), (.035, -.103, -.012), (.0525, -.0945, -.004),
                  (.0695, -.073, .013), (.0825, -.037, .034), (.086, -.017, .049),
                  (.0844, -.008, .0528), (.0860, .003, .052),
                  (.089, .016, .039), (.089, .021, .009),
                  (.084, .003, -.030), (.070, -.032, -.068),
                  (.040, -.066, -.112), (.013, -.086, -.145), JUNCTION]
        pts = np.asarray([(sign * x, y, z) for x, y, z in points])
        yield f"ear_loop_{sign:+}", np.asarray(spline3(pts, 7)), FACE_R
        prong = [(sign * .0108, -.116, -.0160), (sign * .0108, -.116, -.0120),
                 (sign * PRONG_TIP[0], *PRONG_TIP[1:])]
        yield f"prong_{sign:+}", np.array(prong), PRONG_R
    yield "nose_bridge", np.array([(-.017, *BRIDGE_YZ), (.017, *BRIDGE_YZ)]), .0022


def distances(points):
    return np.r_[0.0, np.linalg.norm(np.diff(points, axis=0), axis=1).cumsum()]


def sample(points, spacing):
    """Points at equal arc length, both end points included."""
    arc = distances(points)
    n = max(2, int(math.ceil(arc[-1] / spacing)) + 1)
    return np.column_stack([np.interp(np.linspace(0, arc[-1], n), arc, u) for u in points.T])
