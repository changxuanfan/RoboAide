"""The per-region axis and zero-point algorithms of the resident's single-axis joints, and the region tools that go with them.

Importing this module registers the algorithms in joints.AXIS_ALGOS / ZERO_ALGOS and two hooks (arm: girdle_follow after posing;
trunk: sync_coupling after the spring zero points change); joints.load_spec() imports it once. One section per region, in the order
arm, hand, leg, trunk (the sections of the same names in roboaide/resident/data/joints.yaml). Names that would clash between regions
carry the region: _arm_unit (the arm's own normalisation), _hand_rot / _leg_rot, LEG_NEUTRAL / TRUNK_NEUTRAL, leg_neutral_angles /
trunk_neutral_angles, set_leg_neutral / set_trunk_neutral. _unit is the one of roboaide/resident/joints.py.
"""
import numpy as np

from .joints import (register_axis, register_zero, register_pose_hook as _reg_pose, register_spring_hook as _reg,
                     bone_dir, midline_sign, signed_angle, qaxis, qmul, qconj, qrot, _unit)


# ====================================================================================================
# ARM  (definition table: section arm of roboaide/resident/data/joints.yaml)
#
# Joint algorithms of the arm: elbow, wrist, shoulder (glenohumeral), clavicle and scapula.


def _arm_unit(v):
    return np.asarray(v, float) / np.linalg.norm(v)


def _carry(human, side, p):
    """Elbow geometry: n = upper arm direction (p['parent']), u0 = rest forearm direction (p['child']), l = normal of the (n, u0)
    plane pointing away from the body midline, f_e = extension direction (deviated laterally from the upper arm by the carrying
    angle carry_deg), h = flexion axis."""
    n = bone_dir(human, side, p["parent"])
    u0 = bone_dir(human, side, p["child"])
    l = _arm_unit(np.cross(n, u0))
    if l[0] * midline_sign(side) < 0:
        l = -l
    c = np.radians(p.get("carry_deg", 10.0))
    fe = np.cos(c) * n + np.sin(c) * l
    h = _arm_unit(np.cross(u0 - fe, u0 + n))
    if np.dot(np.cross(fe, u0), h) < 0:               # positive rotation: f_e -> u0 (flexion)
        h = -h
    return h, dict(n=n, u0=u0, l=l, fe=fe)


@register_axis("carry_bisector")
def axis_carry_bisector(human, side, p):
    """Elbow flexion axis: h normal to (u0 - f_e) and to (u0 + n); the cone the forearm sweeps about it passes through three
    directions: extended with the carrying angle, the rest pose, and folded back onto the upper arm."""
    return _carry(human, side, p)[0]


@register_zero("carry_extension")
def zero_carry_extension(human, side, axis_spec, axis):
    """Flexion angle of the rest pose = the angle about the axis from the extension direction f_e to the rest forearm u0."""
    _, g = _carry(human, side, axis_spec)
    return signed_angle(g["fe"], g["u0"], axis)


# ---------------------------------------------------------------- wrist
def _wrist(human, side, p):
    """Anatomical frame of the wrist (rest pose, forearm body frame = world):
    n    = long axis of the hand: head of the middle finger's metacarpal (p['hand']; Anny's metacarpal2 is the middle finger's
           metacarpal) -> middle finger MCP joint;
    r    = radial direction: little finger MCP -> index finger MCP (p['radial']), without its component along n; b = -r points
           ulnar;
    palm = which side of n x r is the palm: the resting middle finger is slightly flexed, so the fingertip (p['tip']) lies toward
           the palm relative to the MCP joint;
    fa   = forearm direction (p['forearm']: elbow -> wrist)."""
    n = bone_dir(human, side, p["hand"])
    r = bone_dir(human, side, p["radial"])
    r = _arm_unit(r - np.dot(r, n) * n)
    palm = _arm_unit(np.cross(n, r))
    tip = bone_dir(human, side, p["tip"])
    if np.dot(tip, palm) < 0:
        palm = -palm
    fa = bone_dir(human, side, p["forearm"])
    return dict(n=n, r=r, b=-r, palm=palm, fa=fa)


@register_axis("wrist_flex")
def axis_wrist_flex(human, side, p):
    """Wrist flexion axis = n x palm (radio-ulnar direction, proximal, fixed on the forearm): positive rotation turns the hand's long
    axis toward the palm (+ = palmar flexion), the same on both sides."""
    g = _wrist(human, side, p)
    return np.cross(g["n"], g["palm"])


@register_axis("wrist_dev")
def axis_wrist_dev(human, side, p):
    """Wrist radial-ulnar deviation axis = n x b (palmar-dorsal direction, distal, turning with flexion): positive rotation turns the
    hand's long axis toward the ulna (+ = ulnar deviation), the same on both sides."""
    g = _wrist(human, side, p)
    return np.cross(g["n"], g["b"])


def _wrist_rest_angles(human, side, p):
    """(Flexion, ulnar deviation) of the rest pose (rad); anatomical 0 = middle finger metacarpal in line with the forearm.
    q = R(F, thf - rf)*R(D, thd - rd); at (0, 0) the hand's long axis must equal the forearm direction fa:
    fa = cos l0 (cos f0 n + sin f0 palm) + sin l0 b, f0 = atan2(fa.palm, fa.n), l0 = asin(fa.b), so rf = -f0, rd = -l0."""
    g = _wrist(human, side, p)
    fa = g["fa"]
    return -np.arctan2(np.dot(fa, g["palm"]), np.dot(fa, g["n"])), -np.arcsin(np.clip(np.dot(fa, g["b"]), -1, 1))


@register_zero("wrist_neutral_flex")
def zero_wrist_neutral_flex(human, side, axis_spec, axis):
    return float(_wrist_rest_angles(human, side, axis_spec)[0])


@register_zero("wrist_neutral_dev")
def zero_wrist_neutral_dev(human, side, axis_spec, axis):
    return float(_wrist_rest_angles(human, side, axis_spec)[1])


# ---------------------------------------------------------------- shoulder (glenohumeral joint)
# The chain of three hinges R(a1)*R(a2)*R(a3) is singular only when the upper arm is parallel to +-a1 (a1 the first axis, fixed on
# the scapula; a3 = the upper arm's long axis). Candidate a1: the MyoArm / ISB "plane of elevation - elevation - axial rotation" has
# a1 vertical, with the singularity right where the arm hangs; a1 horizontal pointing straight back puts the other end of the
# singularity near 90 deg forward flexion; a1 left-right (flexion first, then abduction) is singular at 90 deg abduction. The choice
# is a1 = the normal of the "main elevation plane": the vertical plane turned plane_deg (45 deg) forward from the coronal plane, with
# a1 pointing back-laterally and pressed down by tilt_deg (12 deg). Its two ends are "back-lateral, slightly low" (horizontal
# abduction and further back) and "front-medial, slightly high" (across the chest and up toward the other side), both out of an
# resident's glenohumeral reach. Angular distance from the singularity = min(78 deg + plane, 102 deg - plane) (the plane axis is the
# one that changes the angle to a1): arm hanging 78 deg, the five openings >= 57.5 deg; daily movements with clavicle and scapula
# following: hand on the opposite shoulder 39 deg, back of the hand behind the waist 48 deg, touching the back of the head 64 deg,
# forward flexion 140: 69 deg, abduction 130: 60 deg; nearest at the range boundary are across the chest (30 deg) and back-lateral
# 45 deg (33 deg).
# The three axes: rotation about a1 lifts the hanging arm forward, out and up within the main elevation plane (elev, + = elevation);
# a2 normal to a1 and to the rest upper arm = leaving that plane (plane, + = front-medial: the flexion and across-the-chest side;
# - = back-lateral: the abduction and horizontal abduction side); a3 = the upper arm's long axis (rot, + = internal rotation, the
# same on both sides).
# Anatomical 0 (all three 0) = upper arm straight down, and with the elbow flexed 90 deg the forearm points straight ahead (elbow
# flexion axis horizontal, left-right); the three refs are solved from the geometry (the readings in the rest A pose).
def _gh_geom(human, side, p):
    """Geometric quantities (bones of this side, polar vectors): pole = normal of the main elevation plane (back-lateral, pressed
    down by tilt), u0 = rest upper arm direction (shoulder -> elbow)."""
    s = midline_sign(side)
    a, t = np.radians(p.get("plane_deg", 45.0)), np.radians(p.get("tilt_deg", 12.0))
    pole = np.cos(t) * np.array([s * np.sin(a), np.cos(a), 0.0]) + np.sin(t) * np.array([0, 0, -1.0])
    u0 = bone_dir(human, side, p["humerus"])
    return pole, u0


def _gh_axes(human, side, p):
    """The three axes (child body frame = world at rest), mirrored as axial vectors: right side = (x, -y, -z) of the left. Positive
    directions: elev elevation, plane toward front-medial, rot internal rotation."""
    s = midline_sign(side)
    pole, u0 = _gh_geom(human, side, p)
    a1 = s * pole
    a2 = _arm_unit(np.cross(pole, u0))
    a3 = s * u0
    sg = p.get("signs", [1, 1, 1])
    return [sg[0] * a1, sg[1] * a2, sg[2] * a3]


@register_axis("gh_pole")
def axis_gh_pole(human, side, p):
    """Axis number idx of the glenohumeral joint (0 = elev, 1 = plane, 2 = rot), see the notes above."""
    return _gh_axes(human, side, p)[int(p["idx"])]


def _qswing(a, b):
    from .joints import qaxis
    a, b = _arm_unit(a), _arm_unit(b)
    c = np.cross(a, b)
    sn = np.linalg.norm(c)
    return np.array([1.0, 0, 0, 0]) if sn < 1e-12 else qaxis(c / sn, np.arctan2(sn, np.dot(a, b)))


def gh_neutral(human, side, p):
    """Parent->child quaternion of the anatomical neutral: the rest upper arm u0 turned by the smallest rotation to straight down,
    then turned about the vertical so that the elbow flexion axis (the flex axis of lowerarm01 in the definition table) is
    horizontal, left-right."""
    from .joints import AXIS_ALGOS, load_spec, qmul, qrot, qaxis
    _, u0 = _gh_geom(human, side, p)
    el = next(a for a in load_spec()["bones"]["lowerarm01"]["axes"] if a["name"] == p.get("elbow_axis", "flex"))["axis"]
    helb = _arm_unit(AXIS_ALGOS[el["algo"]](human, side, el))
    down = np.array([0, 0, -1.0])
    sw = _qswing(u0, down)
    hp = qrot(sw, helb)
    hp = _arm_unit(hp - np.dot(hp, down) * down)
    tgt = np.array([1.0, 0, 0]) * (1.0 if hp[0] >= 0 else -1.0)
    return qmul(qaxis(down, signed_angle(hp, tgt, down)), sw)


def _gh_rest_angles(human, side, p):
    """The three anatomical angles of the rest pose (parent->child = identity): solve R(a1, x1)*R(a2, x2)*R(a3, x3) = N0 (neutral);
    the rest reading is -x."""
    from .joints import solve_angles
    axes = _gh_axes(human, side, p)
    x, err = solve_angles(axes, [0.0, 0.0, 0.0], gh_neutral(human, side, p), [[0.0, 0.0, 0.0]])
    if err > 1e-9:
        raise ValueError(f"gh zero point has no solution (error {err})")
    return -x


@register_zero("gh_neutral")
def zero_gh_neutral(human, side, axis_spec, axis):
    return float(_gh_rest_angles(human, side, axis_spec)[int(axis_spec["idx"])])


# ---------------------------------------------------------------- clavicle (sternoclavicular joint), scapula (acromioclavicular joint)
# In this skeleton the clavicle runs from the sternoclavicular joint (beside the top of the sternum) to the lateral end of the
# clavicle, almost straight outward (raised 12 deg at rest, without the anatomical retraction of about 20 deg); shoulder01 runs
# from the lateral end of the clavicle (acromioclavicular joint) to the glenohumeral centre. So rotating clavicle = the
# sternoclavicular joint, rotating shoulder01 = the scapula relative to the clavicle (acromioclavicular joint), and the
# glenohumeral centre moves with the scapula.
# Axes in ISB order (Wu 2005): clavicle protraction/retraction (vertical axis) -> elevation/depression; scapula internal/external
# rotation (vertical axis) -> upward/downward rotation (normal to the scapular plane) -> posterior/anterior tilt (along the spine of
# the scapula). The scapular plane is the coronal plane turned forward by scap_plane_deg (Ludewig 2009: 37 deg internal rotation at
# rest). All are built from cross products of polar vectors of the bones of this side, so left and right mirror as axial vectors.
def _girdle_dirs(human, side, p):
    s = midline_sign(side)
    lat = np.array([s, 0.0, 0.0])
    ant, up = np.array([0, -1.0, 0]), np.array([0, 0, 1.0])
    a = np.radians(p.get("scap_plane_deg", 37.0))
    sp = np.cos(a) * lat + np.sin(a) * ant                    # outward horizontal direction in the scapular plane (where the glenoid faces)
    npost = np.sin(a) * lat - np.cos(a) * ant                 # normal of the scapular plane, pointing back-laterally
    return dict(lat=lat, ant=ant, up=up, sp=sp, npost=npost)


@register_axis("clav_prot")
def axis_clav_prot(human, side, p):
    """Sternoclavicular protraction axis: c x front (c = clavicle direction), + = lateral end of the clavicle forward (protraction),
    - = retraction."""
    c = bone_dir(human, side, p["bone"])
    return np.cross(c, _girdle_dirs(human, side, p)["ant"])


@register_axis("clav_elev")
def axis_clav_elev(human, side, p):
    """Sternoclavicular elevation axis: c x up, + = lateral end of the clavicle up (elevation), - = depression."""
    c = bone_dir(human, side, p["bone"])
    return np.cross(c, _girdle_dirs(human, side, p)["up"])


@register_axis("scap_ir")
def axis_scap_ir(human, side, p):
    """Acromioclavicular internal rotation axis (vertical): glenoid direction sp x front, + = glenoid turns forward (internal
    rotation of the scapula, its medial border leaving the chest wall)."""
    g = _girdle_dirs(human, side, p)
    return np.cross(g["sp"], g["ant"])


@register_axis("scap_ur")
def axis_scap_ur(human, side, p):
    """Acromioclavicular upward rotation axis (normal to the scapular plane): sp x up, + = glenoid turns up (upward rotation, the
    inferior angle moves out)."""
    g = _girdle_dirs(human, side, p)
    return np.cross(g["sp"], g["up"])


@register_axis("scap_tilt")
def axis_scap_tilt(human, side, p):
    """Acromioclavicular posterior tilt axis (along the spine of the scapula, horizontal): up x back, + = upper border of the
    scapula backward (posterior tilt)."""
    g = _girdle_dirs(human, side, p)
    return np.cross(g["up"], g["npost"])


# ---------------------------------------------------------------- for posing: clavicle and scapula to the equilibrium of their couplings
def girdle_follow(jio, sides=(".L", ".R"), spec=None, e0_deg=None):
    """Using the soft couplings in the couplings of the definition table (tendon_spring with "_c_" in the name), put each axis of
    clavicle and scapula where the coupling spring exerts no force: L = sum coef*q = springlength -> that clavicle / scapula joint =
    (springlength - the other terms) / its own coefficient, with the current glenohumeral qpos. Changes only data.qpos, does not call
    mj_kinematics. Called once after the upper arm is set when posing (openings, rendering), so the scapula does not jump when
    the spring pulls it after release. e0_deg: for debugging, a temporary anchor (overrides springlength = -k*E0).
    Returns {joint name: angle (deg)}."""
    from .joints import load_spec
    spec = spec or load_spec()
    m, d, P = jio.model, jio.data, jio.prefix
    out = {}
    for side in sides:
        for it in spec.get("couplings") or []:
            if it.get("type") != "tendon_spring" or "_c_" not in it.get("name", ""):
                continue
            js = {k.replace("{side}", side): float(v) for k, v in it["joints"].items()}
            own = [k for k in js if not k.startswith("upperarm01")]
            if len(own) != 1:
                continue
            y = own[0]
            L0 = np.radians(float(it.get("springlength_deg", 0.0)))
            if e0_deg is not None:
                L0 = js[f"upperarm01{side}_elev"] * np.radians(e0_deg)        # = -k*E0
            rest = 0.0
            for k, c in js.items():
                if k == y:
                    continue
                bone, ax = k.rsplit("_", 1)
                e = jio.bones[bone]
                rest += c * d.qpos[e["qidx"][list(e["names"]).index(ax)]]
            bone, ax = y.rsplit("_", 1)
            e = jio.bones[bone]
            k = list(e["names"]).index(ax)
            val = (L0 - rest) / js[y]
            val = float(np.clip(val, e["ranges"][k, 0], e["ranges"][k, 1]))
            d.qpos[e["qidx"][k]] = val
            out[P + y] = float(np.degrees(val))
    return out


@_reg_pose
def _girdle_hook(jio):
    if any(b.startswith(("clavicle", "shoulder01")) and jio.kind(b) == "hinge" for b in jio.bones):
        girdle_follow(jio)


# ====================================================================================================
# HAND  (definition table: section hand of roboaide/resident/data/joints.yaml)
#
# Joint algorithms of the hand: MCP and interphalangeal joints of fingers 2-5, carpometacarpal joints of the 4th and 5th
# metacarpals, and the thumb's carpometacarpal, MCP and interphalangeal joints.
#
# Bones and anatomy (Anny skeleton, checked): metacarpal1-4 = metacarpals 2-5 (heads at the carpometacarpal joints);
# finger{2..5}-1/2/3 = proximal / middle / distal phalanges (heads at the MCP / proximal interphalangeal / distal interphalangeal
# joints); finger1-1 = 1st metacarpal (head at the thumb carpometacarpal joint), finger1-2 = thumb proximal phalanx (MCP joint),
# finger1-3 = thumb distal phalanx (interphalangeal joint).
#
# Geometric convention (as in joints): in the rest pose all body frames are aligned with the world, so "world direction at rest"
# is the direction in body-local coordinates.
# Left and right: every algorithm uses the bones of its own side, with positive directions set by the anatomical movement (+ =
# flexion / radial deviation / toward opposition), so the axes of the two sides are naturally axial-vector mirrors (x, -y, -z).
#
# Fingers 2-5
#     MCP joint, two axes, flexion first (fixed on the metacarpal) then abduction (turning with flexion):
#       q = R(f, flex - ref)*R(a, abd - ref).
#     f (mcp_flex) = metacarpal direction m x palm normal (palm normal without its component along m): at zero abduction the finger
#       flexes in the "sagittal plane of the metacarpal". The metacarpals fan out in the palm and converge toward the wrist, so the
#       fingertips of a fist converge toward the wrist, which the skeleton geometry gives naturally (checked on the fingertip
#       directions of a fist).
#     a (mcp_abd) = f x rest direction of the proximal phalanx p0, signed so that + = toward the thumb (radial deviation). + =
#       radial deviation on both sides.
#     Zero (mcp_zero): anatomical 0 = proximal phalanx in line with the metacarpal. From the rest pose, R(f, th1)*R(a, th2) turns p0
#       onto m (closed form), ref = -th.
#     Interphalangeal joints (finger_ip_axis): with the finger straight and zero abduction, the axes of the proximal and distal
#       interphalangeal joints are parallel to f (the finger flexes in one plane). In the body frame of the rest pose:
#       axis = R(a, ref_abd)*f. Not the normal of the plane of the two phalanges: at rest the interphalangeal joints bend only
#       2-13 deg and that normal is mostly noise (the two joints of one finger differ by 11-146 deg).
#     Interphalangeal zero (straight): anatomical 0 = this segment in line with its parent, ref = the angle about the axis from the
#       parent's direction to this segment's direction.
# 4th and 5th metacarpals (metacarpal3, metacarpal4): one flexion axis = metacarpal direction x palm normal (as mcp_flex, with this
#   metacarpal's own direction), zero = rest pose.
# Thumb
#     MCP and interphalangeal (pad_flex): flexion axis = bone direction x pad direction. The pad direction is measured from the skin
#       mesh: among the skin vertices dominated by this bone, in the plane normal to the bone, the side the flesh lies on (the bone
#       line is near the nail, the flesh is thicker on the pad side; measured this way on the index distal phalanx it is 16 deg
#       from the palm direction, as expected). Zero straight.
#     Carpometacarpal (thumb_cmc_axis): two oblique axes given as components in the thumb's local anatomical frame (u = rest
#       direction of the 1st metacarpal, v = palm normal without its component along u, w = u x v; w negated on the left so the
#       two frames mirror each other, and the axis then mirrored as an axial vector). The components come from an optimization (see
#       the notes in the hand section of joints.yaml); zero = rest pose.


def _palm(human, side):
    """Palm frame of the rest pose (contact_body._palm_frame): along points to the middle finger MCP joint, nrm out of the palm
    (palmar side), across = along x nrm."""
    from .contact_body import _palm_frame
    _, along, nrm, across, _ = _palm_frame(human, side[-1])
    return along, nrm, across


def _radial(human, side):
    """Unit vector toward the thumb (index MCP - little finger MCP, without the palm-normal component)."""
    _, nrm, _ = _palm(human, side)
    r = human.heads[human.idx("finger2-1" + side)] - human.heads[human.idx("finger5-1" + side)]
    return _unit(r - (r @ nrm) * nrm)


def _flex_axis(human, side, bone):
    """bone direction x palm normal (its component normal to bone): positive rotation about it = flexion toward the palm."""
    m = bone_dir(human, side, [bone, "tail:" + bone])
    _, nrm, _ = _palm(human, side)
    return _unit(np.cross(m, nrm - (nrm @ m) * m)), m


def _mcp(human, side, p):
    """MCP joint geometry: f, a, rest proximal phalanx direction p0, metacarpal direction m, zero (ref_flex, ref_abd).
    p = {mc: metacarpal, prox: proximal phalanx}."""
    f, m = _flex_axis(human, side, p["mc"])
    p0 = bone_dir(human, side, [p["prox"], "tail:" + p["prox"]])
    # alternative (for comparison): the flexion plane spanned by the rest proximal phalanx direction and the palm normal
    if p.get("plane") == "phalanx":
        f = _flex_axis(human, side, p["prox"])[0]
    a = _unit(np.cross(f, p0))
    if np.cross(a, p0) @ _radial(human, side) < 0:          # positive rotation about a moves p0 radially
        a = -a
    # from the rest p0 to m: first about a by th2 to match the component along f (A cos th2 + B sin th2 = C), then about f by th1.
    # Of the two solutions the one with the smaller |th2|
    ap = np.cross(a, p0)
    A, B, C = p0 @ f, ap @ f, m @ f
    base, dev = np.arctan2(B, A), np.arccos(np.clip(C / np.hypot(A, B), -1, 1))
    cands = [(t + np.pi) % (2 * np.pi) - np.pi for t in (base + dev, base - dev)]
    th2 = float(min(cands, key=abs))
    v = np.cos(th2) * p0 + np.sin(th2) * ap
    th1 = signed_angle(v, m, f)
    return dict(f=f, a=a, p0=p0, m=m, ref=(-th1, -th2))


def _hand_rot(axis, ang, v):
    axis = _unit(axis)
    return v * np.cos(ang) + np.cross(axis, v) * np.sin(ang) + axis * (axis @ v) * (1 - np.cos(ang))


@register_axis("mcp_flex")
def axis_mcp_flex(human, side, p):
    """Flexion axis of the MCP joints of fingers 2-5 (fixed on the metacarpal). p = {mc, prox}."""
    return _mcp(human, side, p)["f"]


@register_axis("mcp_abd")
def axis_mcp_abd(human, side, p):
    """Abduction axis of the MCP joints of fingers 2-5 (turning with flexion), + = radial deviation. p = {mc, prox}."""
    return _mcp(human, side, p)["a"]


@register_zero("mcp_zero")
def zero_mcp(human, side, axis_spec, axis):
    """Zero of the two MCP axes: 0 with the proximal phalanx in line with the metacarpal. ref_flex or ref_abd depending on whether
    the given axis is f or a (axis_spec = the axis entry of that axis: mc, prox)."""
    g = _mcp(human, side, axis_spec)
    return float(g["ref"][0] if abs(np.dot(axis, g["f"])) > abs(np.dot(axis, g["a"])) else g["ref"][1])


@register_axis("finger_ip_axis")
def axis_finger_ip(human, side, p):
    """Flexion axis of the proximal and distal interphalangeal joints of fingers 2-5 = the MCP flexion axis f in its "finger
    straight, zero abduction" direction, taken to the rest pose: R(a, ref_abd)*f. p = {mc, prox}."""
    g = _mcp(human, side, p)
    return _hand_rot(g["a"], g["ref"][1], g["f"])


@register_axis("palm_flex")
def axis_palm_flex(human, side, p):
    """Flexion axis of the 4th and 5th metacarpals (carpometacarpal joints) = metacarpal direction x palm normal. p = {bone}."""
    return _flex_axis(human, side, p["bone"])[0]


@register_zero("straight")
def zero_straight(human, side, axis_spec, axis):
    """Anatomical 0 = this segment in line with its parent: ref = the angle about the axis from the parent's direction to this
    segment's direction. axis_spec (this axis's axis entry) gives parent and child (bone names)."""
    par = bone_dir(human, side, [axis_spec["parent"], "tail:" + axis_spec["parent"]])
    ch = bone_dir(human, side, [axis_spec["child"], "tail:" + axis_spec["child"]])
    return signed_angle(par, ch, axis)


def pad_direction(human, side, bone, lo=0.1, hi=0.8):
    """Pad direction of this phalanx (rest, normal to the bone): the mean direction of the offsets from the bone line of the skin
    vertices dominated by this bone (along the lo-hi stretch of the bone)."""
    from .contact_body import skin_surface
    sk = skin_surface(human)
    i = human.idx(bone + side)
    hd, tl = human.heads[i], human.tails[i]
    L = np.linalg.norm(tl - hd)
    ax = (tl - hd) / L
    sel = sk["used"][sk["W"][sk["used"]].argmax(1) == i]
    P = sk["V"][sel] - hd
    t = P @ ax
    P = P[(t > lo * L) & (t < hi * L)]
    Q = P - np.outer(P @ ax, ax)
    return _unit(Q.mean(0)), ax


@register_axis("pad_flex")
def axis_pad_flex(human, side, p):
    """Flexion axis of the thumb MCP and interphalangeal joints = bone direction x pad direction (positive rotation = flexion toward
    the pad). p = {bone}."""
    pad, ax = pad_direction(human, side, p["bone"])
    return _unit(np.cross(ax, pad))


def thumb_frame(human, side):
    """Local anatomical frame (u, v, w) of the thumb carpometacarpal joint: u = rest direction of the 1st metacarpal, v = palm normal
    without its component along u, w = u x v (negated on the left so the two frames mirror each other)."""
    u = bone_dir(human, side, ["finger1-1", "tail:finger1-1"])
    _, nrm, _ = _palm(human, side)
    v = _unit(nrm - (nrm @ u) * u)
    w = np.cross(u, v) * (-1.0 if side == ".L" else 1.0)
    return u, v, w


@register_axis("thumb_cmc_axis")
def axis_thumb_cmc(human, side, p):
    """Oblique axis of the thumb carpometacarpal joint. p = {uvw: [c_u, c_v, c_w]} (components for the right hand; the left hand is
    mirrored: frame mirrored, then negated as a whole = axial-vector mirror)."""
    u, v, w = thumb_frame(human, side)
    c = np.asarray(p["uvw"], float)
    a = c[0] * u + c[1] * v + c[2] * w
    return _unit(a) * (-1.0 if side == ".L" else 1.0)


# ====================================================================================================
# LEG  (definition table: section leg of roboaide/resident/data/joints.yaml)
#
# Joint algorithms of the leg: hip, knee, ankle.
# Conventions (the same on both sides, axes mirrored as axial vectors (x, -y, -z)):
#   hip    flex + = flexion (thigh forward); abd + = abduction; rot + = internal rotation. Anatomical 0 deg = the neutral position with
#          the thigh along the pelvis's vertical axis (root frame -z), the same as the limb frame of the rom table, so the flexion and
#          abduction readings equal the flexion (longitude) and side (latitude) readings of rom. The rest pose (A pose) is flexion
#          4.5 deg, abduction 4.4 deg.
#          The three axes compose flexion -> abduction -> rotation: the flexion axis is fixed on the pelvis (left-right), the
#          abduction axis turns with flexion (front-back in the neutral position), the rotation axis runs along the thigh.
#          Gimbal lock occurs when the thigh turns parallel to the flexion axis, i.e. at 90 deg abduction / adduction, out of the
#          range (abduction 40 / adduction 20).
#   knee   flex + = flexion; anatomical 0 deg = extended (lower leg in line with the thigh within the flexion plane); rot + =
#          internal rotation of the lower leg. Rest pose flexion 8.7 deg.
#          Flexion axis = thigh direction x posterior (normal to the thigh, along the normal of the sagittal plane), the same as
#          the flexion axis of the rom hinge frame. Not the normal of the plane of thigh and lower leg: the resting knee is flexed
#          only 8.7 deg and the lower leg has 0.63 deg of varus relative to the thigh; that plane normal would magnify the 0.63 deg
#          into the flexion plane turning 4.2 deg about the thigh (the lower leg deviating 4 deg inward at 90 deg flexion). With the
#          sagittal normal the 0.63 deg stays a small constant varus (unchanged through flexion), and with the hip neutral the
#          flexion plane is exactly the sagittal plane.
#   ankle  tc (talocrural joint) + = dorsiflexion; anatomical 0 deg = sole normal to the long axis of the lower leg (clinical
#          neutral); the rest pose is about 4.2 deg dorsiflexion (sole horizontal, lower leg leaning forward 4.2 deg).
#          st (subtalar joint) + = inversion; 0 deg = the rest pose (standing, sole on the floor).
#          Axes from the means of Inman 1976: talocrural axis - in the coronal plane spanned by the lower leg's long axis and the
#          line between the malleoli, the lateral end of the transverse axis tilted down 8 deg and back 6 deg; subtalar axis - in
#          a frame of the rest sole (horizontal plane) and the foot's long axis (ankle -> second toe root, projected onto the sole
#          plane), from posterior-lateral-inferior to anterior-medial-superior, inclined 42 deg from the horizontal and deviated
#          23 deg medially from the foot's long axis in horizontal projection. Individual variation +-4-11 deg; the angles are
#          parameters in the definition table.


def _leg_rot(axis, ang, v):
    return qrot(qaxis(_unit(axis), ang), np.asarray(v, float))


# ---------------------------------------------------------------- hip
def _swing(u, n):
    """The smallest rotation (quaternion) taking u to n."""
    u, n = _unit(u), _unit(n)
    c = np.cross(u, n)
    s = np.linalg.norm(c)
    if s < 1e-12:
        return np.array([1.0, 0, 0, 0])
    return qaxis(c / s, np.arctan2(s, np.dot(u, n)))


def _hip(human, side, p):
    """The three hip axes and the three anatomical angles of the rest pose.
    e1 = flexion axis (parent frame, left-right), e2 = abduction axis in the neutral position (front-back), e3 = neutral thigh
    direction x the sign of internal rotation.
    MuJoCo composes R(a1, th1 - r1)*R(a2, th2 - r2)*R(a3, th3 - r3) (a in the body frame at rest), equivalent to the anatomical
    R(e1, th1)*R(e2', th2)*R(e3', th3)*Q0 (Q0 = the pose at anatomical 0 deg), where a1 = e1, a2 = R(e1, r1)*e2, a3 = rest thigh
    direction.
    r1, r2 make Q0 take the rest thigh direction u0 to the neutral direction n; r3 makes Q0 equal "the smallest rotation u0 -> n"
    (the zero of the rotation reading of rom), so both give the same rotation reading in the neutral position."""
    ms = midline_sign(side)
    u0 = bone_dir(human, side, p.get("bone", ["upperleg01", "lowerleg01"]))
    n = _unit(p.get("neutral", [0.0, 0.0, -1.0]))
    fwd = _unit(p.get("forward", [0.0, -1.0, 0.0]))
    lat = np.array([ms, 0.0, 0.0])
    lat = _unit(lat - np.dot(lat, n) * n)
    e1 = _unit(np.cross(n, fwd))                   # positive rotation about it: n turns forward (flexion)
    if np.dot(np.cross(e1, n), fwd) < 0:
        e1 = -e1
    e2 = fwd.copy()                                # front-back; positive rotation about it: n turns laterally (abduction)
    if np.dot(np.cross(e2, n), lat) < 0:
        e2 = -e2
    # r1: forward flexion angle of u0 in the sagittal plane; r2: the remaining abduction angle (R(e1, -r1) u0 keeps only a lateral
    # component)
    r1 = float(np.arctan2(np.dot(u0, fwd), np.dot(u0, n)))
    v = _leg_rot(e1, -r1, u0)
    r2 = float(np.arctan2(np.dot(v, lat), np.dot(v, n)))
    B = qmul(qaxis(e2, -r2), qaxis(e1, -r1))       # Q0 with r3 = 0: u0 -> n
    assert np.linalg.norm(qrot(B, u0) - n) < 1e-9, "hip zero point solved wrong"
    # internal rotation +: the left leg rotating positively about the downward axis turns its front inward (sign measured)
    e3 = ms * n
    a3 = ms * u0
    N = _swing(u0, n)
    D = qmul(N, qconj(B))                          # rotation about n
    tau = 2 * np.arctan2(np.dot(D[1:], n), D[0])
    r3 = float(-tau * ms)                          # R(ms·n, −r3)·B = N
    a2 = _leg_rot(e1, r1, e2)
    return dict(e1=e1, e2=e2, e3=e3, a1=e1, a2=a2, a3=a3, r=(r1, r2, r3), u0=u0, n=n, fwd=fwd, lat=lat)


@register_axis("hip_axes")
def axis_hip(human, side, p):
    """One of the three hip axes: p['which'] = flex | abd | rot (see _hip)."""
    g = _hip(human, side, p)
    return g[dict(flex="a1", abd="a2", rot="a3")[p["which"]]]


@register_zero("hip_neutral")
def zero_hip(human, side, axis_spec, axis):
    """Anatomical angle of this axis in the rest pose: flexion r1, abduction r2, rotation r3 (neutral = the zero of the rom rotation
    reading)."""
    g = _hip(human, side, axis_spec)
    return g["r"][dict(flex=0, abd=1, rot=2)[axis_spec["which"]]]


# ---------------------------------------------------------------- knee
def _knee(human, side, p):
    t = bone_dir(human, side, p.get("thigh", ["upperleg01", "lowerleg01"]))
    s0 = bone_dir(human, side, p.get("shank", ["lowerleg01", "foot"]))
    post = _unit(p.get("posterior", [0.0, 1.0, 0.0]))
    k = _unit(np.cross(t, post))
    if np.dot(np.cross(k, s0), post) < 0:          # positive rotation: lower leg backward (flexion)
        k = -k
    return k, t, s0


@register_axis("knee_sagittal")
def axis_knee(human, side, p):
    """Knee flexion axis: normal to the thigh and to "posterior" (root frame +y at rest), i.e. the normal of the thigh's sagittal
    plane. See the module notes for why not the plane normal."""
    return _knee(human, side, p)[0]


@register_zero("knee_extension")
def zero_knee(human, side, axis_spec, axis):
    """Flexion angle of the rest pose = the angle about the flexion axis from the thigh direction (extended) to the rest lower leg
    direction (8.68 deg in this model)."""
    k, t, s0 = _knee(human, side, axis_spec)
    return signed_angle(t, s0, axis)


# ---------------------------------------------------------------- ankle
def _ankle(human, side, p):
    """Local anatomical frame of the ankle: s0 = long axis of the lower leg (knee -> ankle, pointing distally), el = lateral (the line
    between the ankles projected onto the plane normal to s0), ef = anterior;
    foot: zf = sole normal (up at rest), f = long axis of the foot (ankle -> second toe root, projected onto the sole plane), m =
    medial."""
    ms = midline_sign(side)
    s0 = bone_dir(human, side, p.get("shank", ["lowerleg01", "foot"]))
    a_this = human.heads[human.idx("foot" + side)] if side else None
    other = {".L": ".R", ".R": ".L"}[side]
    lat = human.heads[human.idx(p.get("ankle_bone", "foot") + side)] - human.heads[human.idx(p.get("ankle_bone", "foot") + other)]
    lat = _unit(lat)                                # from the other ankle to this one = lateral on this side
    el = _unit(lat - np.dot(lat, s0) * s0)
    ef = _unit(np.cross(s0, el)) * ms               # left: s0 x el = anterior; mirrored on the right
    if np.dot(ef, [0.0, -1.0, 0.0]) < 0:
        ef = -ef
    zf = _unit(p.get("sole_normal", [0.0, 0.0, 1.0]))
    toe = human.heads[human.idx(p.get("toe_bone", "toe2-1") + side)] - a_this
    f = _unit(toe - np.dot(toe, zf) * zf)
    m = _unit(np.cross(f, zf)) * ms                 # left: f x z = -x = medial
    if np.dot(m, el) > 0:
        m = -m
    return dict(s0=s0, el=el, ef=ef, zf=zf, f=f, m=m)


@register_axis("ankle_talocrural")
def axis_talocrural(human, side, p):
    """Talocrural axis: the transverse axis in the coronal plane (lateral el), its lateral end tilted distally by tilt_deg (Inman
    8 deg) and back by yaw_deg (Inman 6 deg). + = dorsiflexion."""
    g = _ankle(human, side, p)
    ti, ya = np.radians(p.get("tilt_deg", 8.0)), np.radians(p.get("yaw_deg", 6.0))
    ax = np.cos(ti) * (np.cos(ya) * g["el"] - np.sin(ya) * g["ef"]) + np.sin(ti) * g["s0"]
    if np.dot(np.cross(ax, g["f"]), -g["s0"]) < 0:   # positive rotation: toes up (dorsiflexion)
        ax = -ax
    return _unit(ax)


@register_zero("ankle_neutral")
def zero_talocrural(human, side, axis_spec, axis):
    """Dorsiflexion of the rest pose = 90 deg - the angle about the axis from the foot's long axis to the lower leg's upward
    direction (0 with the sole normal to the lower leg)."""
    g = _ankle(human, side, axis_spec)
    return float(np.pi / 2 - signed_angle(g["f"], -g["s0"], axis))


@register_axis("ankle_subtalar")
def axis_subtalar(human, side, p):
    """Subtalar axis (in the foot body): from posterior-lateral-inferior to anterior-medial-superior, inclined incline_deg (Inman
    42 deg) from the sole plane and deviated medial_deg (Inman 23 deg) medially from the foot's long axis in horizontal projection.
    + = inversion."""
    g = _ankle(human, side, p)
    inc, med = np.radians(p.get("incline_deg", 42.0)), np.radians(p.get("medial_deg", 23.0))
    ax = np.cos(inc) * (np.cos(med) * g["f"] + np.sin(med) * g["m"]) + np.sin(inc) * g["zf"]
    if np.dot(np.cross(ax, -g["zf"]), g["m"]) < 0:   # positive rotation: sole turns inward (inversion)
        ax = -ax
    return _unit(ax)


# ------------------------------- neutral postures for standing / sitting (spring zeros), named like the trunk's set_trunk_neutral
# The pelvis's posterior tilt is the root orientation (not a joint) and comes from the trunk's PELVIS_TILT_DEG: standing 7 deg,
# sitting 22 deg (Asai 2017: pelvic tilt of men over 80 is 16-19.7 deg; sitting tilts back 15 deg more, provisional).
# The angles below were solved on this skeleton (anatomical angles, deg):
#   stand: knee flexion 3 deg (about 2-5 deg at 80); hip flexion puts the ankle directly below the hip (sagittal plane) -> hip
#       -5.38 deg (thigh leaning forward 1.62 deg, lower leg back 1.39 deg); the two ankle axes level the sole (pitch and roll 0)
#       -> tc 0.33 deg, st -0.46 deg. Abduction, rotation and knee rotation stay at the rest pose (abduction 4.37 deg is the A
#       pose's stance width).
#   sit: thigh horizontal -> hip flexion 68 deg (= 90 - 22); knee 90 deg (lower leg vertical, 0.02 deg); sole level -> tc
#       -2.92 deg, st -6.81 deg (toes out 8 deg).
#       With another seat height knee and ankle must follow: these are only spring zeros with very low tone (1-2 N*m/rad), and
#       sitting is carried mostly by seat and floor; write set_leg_neutral(angles=...) from rest_fit / the settled result.
#   rest: the rest pose (qpos0 = ref). Lying uses rest: the legs rest on the bed and need nothing else; the mid-section tone is low
#       anyway and needs no factor 0.15 as the trunk does.
LEG_NEUTRAL = {
    "rest": None,
    "stand": {"upperleg01": (-5.38, 4.37, 0.17), "lowerleg01": (3.0, 0.0), "foot": (0.33, -0.46)},
    "sit": {"upperleg01": (68.0, 4.37, 0.17), "lowerleg01": (90.0, 0.0), "foot": (-2.92, -6.81)},
}
LEG_BONES = ("upperleg01", "lowerleg01", "foot")


def pelvis_tilt_deg(posture):
    """Posterior pelvic tilt (deg, the root turned back about the body's transverse axis; the tilt of
    set_root(rot=R.from_euler("x", -tilt, degrees=True))): the trunk's value, rest = 0."""
    if posture == "rest":
        return 0.0
    return float(PELVIS_TILT_DEG[posture])


def leg_neutral_angles(posture="stand", io=None):
    """{bone (without side): anatomical angles (deg)}. rest needs io (for qpos0)."""
    if LEG_NEUTRAL[posture] is not None:
        return {b: tuple(v) for b, v in LEG_NEUTRAL[posture].items()}
    out = {}
    for b in LEG_BONES:
        out[b] = tuple(np.degrees(io.model.qpos0[io.qpos_idx(b + ".L")]))
    return out


def set_leg_neutral(io, posture="stand", angles=None, sides=(".L", ".R"), qpos=False):
    """Write the spring zeros of hip, knee and ankle as a neutral posture (posture = "rest" | "stand" | "sit", or angles={bone:
    (deg, ...)}, bones without side, both sides the same).
    With qpos=True the joints are also posed there (call mj_kinematics / mj_forward yourself afterwards). Only hinges are affected
    (welded bones stay). Returns the number of bones written.
    The posterior pelvic tilt is not here (it is the root orientation), see pelvis_tilt_deg."""
    ang = angles if angles is not None else leg_neutral_angles(posture, io)
    n = 0
    for b, v in ang.items():
        for s in sides:
            bone = b + s
            if bone in io.bones and io.kind(bone) == "hinge":
                io.set_springref(bone, np.radians(v))
                if qpos:
                    io.set_angles(bone, np.radians(v))
                n += 1
    return n


# ---------------------------------------------------------------- lumbopelvic rhythm (a recommendation, not a physical coupling)
def lumbopelvic(total_deg, onset_scale=0.8, lumbar_max_deg=None):
    """How an active forward bend (trunk flexed total_deg degrees from vertical) splits between the lumbar spine and the hips:
    (lumbar total, hip flexion) in degrees.
    Basis (Vazirian 2016 review): in the first 30 deg of flexion lumbar : hip ~ 2 : 1, beyond 60 deg ~ 1 : 2, linear in between;
    split by increments.
    With age the lumbar spine moves less and the transition comes earlier: onset_scale multiplies the 30 / 60 deg corners by
    0.8 (provisional); once the lumbar part reaches lumbar_max_deg (if given, e.g. the sum of the three flexion upper limits in the
    trunk's ranges_deg minus the current flexion) the rest goes to the hips. The lumbar total is then split over the three segments
    with distribute("trunk", "flex", lumbar total, base=...), and each hip's flexion gets hip (minus the pelvis's existing
    posterior tilt); these are targets, reached by moving spring zeros or by active control, not by a hard coupling (that would
    lock trunk and hips together)."""
    a, b = 30.0 * onset_scale, 60.0 * onset_scale
    xs = np.linspace(0.0, abs(total_deg), 400)
    share = np.interp(xs, [0, a, b], [2 / 3, 2 / 3, 1 / 3])          # lumbar share of each increment
    dx = np.diff(xs, prepend=0.0)
    lum = np.cumsum(share * dx)
    if lumbar_max_deg is not None:
        lum = np.minimum(lum, lumbar_max_deg)
    L = float(lum[-1] * np.sign(total_deg))
    return L, float(total_deg - L)


# ====================================================================================================
# TRUNK AND NECK  (definition table: section trunk of roboaide/resident/data/joints.yaml)
#
# Joint algorithms and tools of trunk, head and neck: three spine segments (spine05, spine03, spine01), neck (neck01), head (head).
#
# Bones and vertebral levels (RESIDENT_SHAPE rest pose, height above the floor; body height 1.68 m. Aligned by adult vertebral body and
# disc heights along the arc length of the skeleton polyline, +- half a segment)
#     spine05 joint 0.897 m  inside the pelvis, 2.2 cm above the hip centres (mid sacrum); this body = bones spine05 + spine04,
#                   spine04 head at 0.984 m ~ L5/S1 (centre of the S1 upper endplate); the body holds L5, L4 -> this joint stands
#                   for lumbosacral L5/S1 and half of L4/L5
#     spine03 joint 1.053 m  ~ L3/L4; body = spine03 + spine02 (spine02 head at 1.119 m ~ L1/L2), holding L3-T11 -> stands for half
#                   of L4/L5, L3/L4, L2/L3, L1/L2
#     spine01 joint 1.232 m  ~ T10 (T9/T10-T10/T11); body T9-T1 + rib cage, with clavicles and scapulae attached -> stands for the
#                   whole thoracic spine T12/L1 ... T1/T2 (the thoracolumbar junction is here)
#     neck01  joint 1.435 m  ~ C7/T1; body = neck01 + neck02 + neck03 (C7-C2) -> stands for the lower cervical spine C2/C3 ... C7/T1
#     head    joint 1.523 m  ~ atlanto-occipital and atlanto-axial (C0-C1-C2); body = head -> stands for the upper cervical spine
#     The skeleton's joint points lie about 2.5 cm behind the vertebral body centres (joint point to back skin: lumbar 5.2-5.4,
#     thoracic 3.9-4.4, C7 5.3 cm; in a real person vertebral body centre to the skin over the spinous process is about 6-8 cm);
#     this is only a translation and does not affect angle measurements.
#
# Axes (trunk_frame)
#     All five joints use the "upright frame": flexion axis = left-right axis (line between the hip centres), lateral flexion axis =
#     front-back axis, rotation axis = the floor normal of the rest pose (the rest pose stands on the floor).
#     This is the same as the frame: trunk of the rom table (n = up, a = front, b = left), so the flexion and lateral readings equal
#     those of rom exactly and only rotation differs by second-order terms (rom decomposes swing-twist, here it is the third Euler
#     angle). Order flexion -> lateral -> rotation (the ISB joint coordinate system of the spine: flexion axis fixed proximally,
#     rotation axis distal, lateral flexion the floating axis).
#     + directions: flex = forward flexion, lat = lateral flexion to the left, twist = turning left (face to the left). Zero = rest
#     pose (rest).
#
# Tools for settling and the posture functions:
#     RATIO / CHAINS           the share of each segment (couplings, splitting a total angle by ratio)
#     TRUNK_NEUTRAL            neutral postures for standing and sitting (spring zeros of each segment, anatomical angles, deg)
#     ranges_deg()             ranges of each axis of each segment (from the definition table)
#     distribute(...)          split a total angle over the segments by ratio (given the current angles, clamped to range, the
#                              rest going to the other segments)
#     gravity_springref(io)    gravity-compensating spring zeros (H^-1*qfrc_bias), so standing or sitting settles at the neutral posture
#     set_trunk_neutral(io, ...) write the spring zeros (qpos_spring) and sync the coupling tendon zeros
#     sync_coupling(model, ...)  coupling tendon zero = sum coef*qpos_spring (call after changing spring zeros)
#     posture_metrics(...)     measure thoracic kyphosis, lumbar lordosis, pelvic tilt, C7 forward shift, craniovertebral angle and
#                              head pitch from bone positions

TRUNK = ("spine05", "spine03", "spine01")
NECK = ("neck01", "head")
BONES = TRUNK + NECK
DOFS = ("flex", "lat", "twist")

# ---------------------------------------------------------------- shares (sources in the notes of the trunk section of joints.yaml)
RATIO = {
    "trunk": {"flex": (0.21, 0.48, 0.31), "lat": (0.075, 0.425, 0.50), "twist": (1 / 15, 2 / 15, 12 / 15)},
    "neck": {"flex": (0.72, 0.28), "lat": (0.82, 0.18), "twist": (0.35, 0.65)},
}
CHAINS = {"trunk": TRUNK, "neck": NECK}

# ---------------------------------------------------------------- neutral postures (spring zeros; anatomical deg; (flex, lat, twist))
# Standing: Asai 2017 (PLoS One 12:e0178697, PMC5460860), men <= 49 -> men over 80 in the same study: thoracic kyphosis T2-T12
#   33.5 -> 40.3 (+7), lumbar lordosis L1-S1 47.9 -> 39.3 (-9), posterior pelvic tilt 11.5 -> 19.7 (+7, 18.5 taken), SVA -11 -> 39 mm.
#   The rest pose is taken as the posture of men <= 49 (pelvic tilt measured 11.4 deg, thoracic kyphosis measured on the back skin
#   39 deg). The 9 deg of lost lumbar lordosis go to spine05 / spine03 by the lumbar flexion ratio (0.30 / 0.70); the extra 7.5 deg
#   of thoracic kyphosis all go to spine01 (T10, the only thoracic joint).
#   Neck and head: gaze kept level (head pitch back to the rest pose), craniovertebral angle down from 51.7 deg to about 47 deg (head
#   slightly forward; normal group 57, forward-head group 44, standing). The neck01 / head values are solved from these two
#   conditions (with the standing posture's 7 deg posterior pelvic tilt).
# Sitting: Lord 1997 (Spine 22:2571): sitting has 15 deg less lumbar lordosis than standing (L1-S1 49 -> 34), of which L5-S1 3 less
#   and L4-S1 9 less -> spine05 +6, spine03 +9; thoracic as standing. Sitting upright tilts the pelvis back about 15 deg more than
#   standing (recommended value, provisional); rib cage orientation as standing, neck and head as standing.
TRUNK_NEUTRAL = {
    "rest": {b: (0.0, 0.0, 0.0) for b in BONES},
    "stand": {"spine05": (2.7, 0, 0), "spine03": (6.3, 0, 0), "spine01": (7.5, 0, 0), "neck01": (-2.0, 0, 0), "head": (-7.5, 0, 0)},
    "sit": {"spine05": (8.7, 0, 0), "spine03": (15.3, 0, 0), "spine01": (7.5, 0, 0), "neck01": (-2.0, 0, 0), "head": (-7.5, 0, 0)},
}
# Pelvis (root) recommendation: standing posterior tilt 7 deg (hip extension 7 deg, knee flexion about 3 deg, ankle dorsiflexion to
# match, which belongs to the leg); sitting upright about 15 deg more than standing
PELVIS_TILT_DEG = {"stand": 7.0, "sit": 22.0}


# ---------------------------------------------------------------- axes

def trunk_frame(human, p=None):
    """(left-right axis x, front-back axis y (pointing back), up z): x along the line between the hip centres (right -> left), z the
    floor normal of the rest pose (+z of Anny's rest frame; the person stands on the floor at z = floor_z), y = z x x. The rest pose is
    symmetric, so the result is (1,0,0), (0,1,0), (0,0,1)."""
    p = p or {}
    ml = p.get("ml", ["upperleg01.R", "upperleg01.L"])
    x = human.heads[human.idx(ml[1])] - human.heads[human.idx(ml[0])]
    z = np.array([0.0, 0.0, 1.0])
    x = _unit(x - np.dot(x, z) * z)
    return x, np.cross(z, x), z


@register_axis("trunk_frame")
def axis_trunk_frame(human, side, p):
    """comp: flex -> left-right axis (+ = forward flexion); lat -> front-back axis pointing back (+ = lateral flexion to the left);
    twist -> up (+ = turning left)."""
    x, y, z = trunk_frame(human, p)
    return {"flex": x, "lat": y, "twist": z}[p["comp"]] * float(p.get("sign", 1))


# ---------------------------------------------------------------- splitting by ratio, neutral postures, coupling zeros
def ranges_deg(spec=None):
    """{bone: {axis: (lo, hi)}} (deg), from the definition table."""
    from .joints import load_spec
    spec = spec or load_spec()
    return {b: {a["name"]: tuple(a["range_deg"]) for a in spec["bones"][b]["axes"]} for b in BONES if b in spec["bones"]}


def distribute(chain, dof, total_deg, base=None, spec=None):
    """Split the change total_deg (deg) of the whole chain over the segments by ratio: {bone: deg (change)}. Given base ({bone: the
    current angle of this axis, deg}) it is clamped to range: a segment that reaches its range stops there and the rest is split by
    ratio over the others (if they all reach their ranges it simply turns less)."""
    bones, r = CHAINS[chain], np.asarray(RATIO[chain][dof], float)
    if base is None:
        return {b: float(x) for b, x in zip(bones, r * total_deg)}
    rg = ranges_deg(spec)
    lo = np.array([rg[b][dof][0] - base[b] for b in bones])
    hi = np.array([rg[b][dof][1] - base[b] for b in bones])
    out, free, left = np.zeros(len(bones)), np.ones(len(bones), bool), float(total_deg)
    for _ in range(len(bones)):
        if not free.any() or abs(left) < 1e-12:
            break
        x = left * r * free / r[free].sum()
        cl = np.clip(out + x, lo, hi)
        hit = free & (np.abs(cl - (out + x)) > 1e-12)
        left -= float((cl - out)[free].sum())
        out = cl
        free &= ~hit
        if not hit.any():
            break
    return {b: float(x) for b, x in zip(bones, out)}


def trunk_neutral_angles(posture="stand"):
    """{bone: np.array(flex, lat, twist) rad}."""
    return {b: np.radians(v) for b, v in TRUNK_NEUTRAL[posture].items()}


def sync_coupling(model, prefix="p_"):
    """The coupling tendons of the trunk (named trunk_share_* / neck_share_*); the dead-band springs are left alone. Coupling zero =
    sum coef*qpos_spring. Call after changing spring zeros."""
    import mujoco
    n = 0
    for t in range(model.ntendon):
        nm = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_TENDON, t) or ""
        if not nm.startswith((prefix + "trunk_share_", prefix + "neck_share_")):
            continue
        L = 0.0
        for k in range(model.tendon_adr[t], model.tendon_adr[t] + model.tendon_num[t]):
            j = model.wrap_objid[k]
            L += model.wrap_prm[k] * model.qpos_spring[model.jnt_qposadr[j]]
        model.tendon_lengthspring[t] = [L, L]
        n += 1
    return n


def set_trunk_neutral(io, posture="stand", angles=None):
    """Write the spring zeros of the five segments as a neutral posture (posture a key of TRUNK_NEUTRAL, or angles={bone: (flex,
    lat, twist) deg} directly), then sync the coupling zeros. Only hinges are affected (welded bones stay)."""
    ang = angles if angles is not None else TRUNK_NEUTRAL[posture]
    for b, v in ang.items():
        if b in io.bones and io.kind(b) == "hinge":
            io.set_springref(b, np.radians(v))
    return sync_coupling(io.model, io.prefix)


def gravity_springref(io, bones=BONES):
    """Gravity-compensating spring zeros: in the current pose (posed neutral, after mj_forward), the spring torque each segment needs
    to hold against gravity (qfrc_bias); with the stiffness of these axes (joint tone + coupling tendons, H = K + sum k_t c_t c_t^T)
    solve how far the zeros must move: ds = H^-1*qfrc_bias. Returns {bone: zeros (rad, 3 values)}; nothing is written to the model.
    The per-posture calibrated offsets (posture_offsets) do the same thing; settling a posture calibrates again against the
    supports."""
    import mujoco
    m, d = io.model, io.data
    dof = np.concatenate([io.dof_idx(b) for b in bones])
    qid = np.concatenate([io.qpos_idx(b) for b in bones])
    H = np.diag([m.jnt_stiffness[m.dof_jntid[i]] for i in dof])
    for t in range(m.ntendon):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_TENDON, t) or ""
        if not nm.startswith((io.prefix + "trunk_share_", io.prefix + "neck_share_")):
            continue
        c = np.zeros(len(dof))
        for k in range(m.tendon_adr[t], m.tendon_adr[t] + m.tendon_num[t]):
            j = m.wrap_objid[k]
            c[list(dof).index(m.jnt_dofadr[j])] = m.wrap_prm[k]
        H += m.tendon_stiffness[t] * np.outer(c, c)
    ds = np.linalg.solve(H, d.qfrc_bias[dof])
    s = d.qpos[qid] + ds
    out, i = {}, 0
    for b in bones:
        n = len(io.qpos_idx(b))
        out[b] = s[i:i + n].copy()
        i += n
    return out


# ---------------------------------------------------------------- posture measures
# The rest pose is taken as the posture of men <= 49 (Asai 2017, men <= 49: TK 33.5 deg, LL 47.9 deg, PT 11.5 deg, SVA -11 mm); TK and
# LL are recorded as "reference + joint flexion"; PT, C7 forward shift, craniovertebral angle and head pitch are measured directly
# from the positions of the posed bones and skin points (independent of joint angles).
REF_YOUNG = dict(TK=33.5, LL=47.9, PT=11.5, SVA_mm=-11.0)


def _pt(model, data, prefix, name):
    b = model.body(prefix + name).id
    return data.xpos[b].copy(), data.xmat[b].reshape(3, 3).copy()


def _bone_point(human, model, data, kept, point_rest):
    """The point point_rest in rest coordinates carried with body kept to its current world coordinates."""
    x, Rm = _pt(model, data, human.prefix, kept)
    return x + Rm @ (np.asarray(point_rest, float) - human.heads[human.idx(kept)])


def landmarks(human, model, data):
    """Current world coordinates: midpoint of the hip centres, centre of the S1 upper endplate (head of spine04), C7/T1 (head of
    neck01), C7 spinous process skin point (back midline at the height of the neck01 head), ear point (centre of the outermost ring
    of vertices on the side of the head, approximating the external auditory meatus / tragion), eye (midpoint of the eyes). All are
    fixed points on bodies (skin points are carried rigidly with the nearest body, an approximation)."""
    H = human
    c = getattr(H, "_v2t_lm", None)
    if c is None:
        V = H.V
        n1 = H.heads[H.idx("neck01")]
        mid = V[(np.abs(V[:, 0]) < 0.012) & (np.abs(V[:, 2] - n1[2]) < 0.008)]
        c7skin = np.array([0.0, mid[:, 1].max(), n1[2]])
        hv = V[H.dom == H.idx("head")]
        left = hv[hv[:, 0] > 0]
        band = left[left[:, 0] > left[:, 0].max() - 0.012]
        ear = band.mean(0)
        ear[0] = 0.0                                          # the midsagittal plane through the midpoint of the line between the ears
        eye = (H.heads[H.idx("eye.L")] + H.heads[H.idx("eye.R")]) / 2
        c = H._v2t_lm = dict(c7skin=c7skin, ear=ear, eye=eye)
    hl, hr = H.heads[H.idx("upperleg01.L")], H.heads[H.idx("upperleg01.R")]
    out = dict(hip=(_bone_point(H, model, data, "root", hl) + _bone_point(H, model, data, "root", hr)) / 2,
               # S1 belongs to the pelvis (the spine05 joint is at mid sacrum, so the S1 point moves with the pelvis)
               s1=_bone_point(H, model, data, "root", H.heads[H.idx("spine04")]),
               c7=_bone_point(H, model, data, "neck01", H.heads[H.idx("neck01")]),
               c7skin=_bone_point(H, model, data, "neck01", c["c7skin"]),
               ear=_bone_point(H, model, data, "head", c["ear"]),
               eye=_bone_point(H, model, data, "head", c["eye"]),
               top=_bone_point(H, model, data, "head", H.tails[H.idx("head")]))
    return out


def posture_metrics(human, model, data, angles=None):
    """Posture readings standing or sitting (deg, mm). Front-back is the pelvis's "front" (root -y) projected onto the horizontal.
    PT   = angle between the vertical and the line hip centre midpoint -> centre of the S1 upper endplate, positive with S1 behind the
           hips (Asai's definition; the endplate centre is the head of spine04).
    SVA  = horizontal forward shift of the C7/T1 joint point relative to the centre of the S1 upper endplate (mm; Asai uses C7
           vertebral body centre to the posterior-superior corner of S1, about +20 mm more than here, so report "change from the
           rest pose").
    CVA  = craniovertebral angle: angle between the horizontal and the line C7 spinous process skin point -> ear point (smaller =
           head further forward).
    head_pitch = forward-backward pitch of the head (in the world, relative to the rest pose; + = head down).
    TK, LL = reference (REF_YOUNG) +- the flexion of the corresponding joints: TK = 33.5 + spine01 flexion; LL = 47.9 - (spine05 +
    spine03 flexion). angles = {bone: (flex, lat, twist) deg}; if not given, read from human.jio (hinges)."""
    lm = landmarks(human, model, data)
    Rroot = data.xmat[model.body(human.prefix + "root").id].reshape(3, 3)
    fwd = -Rroot[:, 1]
    fwd[2] = 0
    fwd = _unit(fwd)
    up = np.array([0, 0, 1.0])

    def ap(v):
        return float(np.dot(v, fwd))

    d = lm["s1"] - lm["hip"]
    pt = float(np.degrees(np.arctan2(-ap(d), d[2])))
    sva = 1000 * ap(lm["c7"] - lm["s1"])
    e = lm["ear"] - lm["c7skin"]
    cva = float(np.degrees(np.arctan2(e[2], ap(e))))
    hd = lm["top"] - lm["ear"]
    pitch = float(np.degrees(np.arctan2(ap(hd), hd[2])))
    if angles is None:
        io = human.jio
        angles = {b: np.degrees(io.get_angles(b)) for b in BONES if io.kind(b) == "hinge"}
    out = dict(PT=pt, SVA_mm=sva, CVA=cva, head_axis_pitch=pitch, ear_ahead_of_c7_mm=1000 * ap(lm["ear"] - lm["c7"]),
               ear_ahead_of_hip_mm=1000 * ap(lm["ear"] - lm["hip"]))
    if angles:
        out["TK"] = REF_YOUNG["TK"] + float(angles["spine01"][0])
        out["LL"] = REF_YOUNG["LL"] - float(angles["spine05"][0] + angles["spine03"][0])
    return out
_reg(sync_coupling)
