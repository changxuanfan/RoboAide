"""Hand-over support for every person of the household (the S01 resident "old_person" and the household members): named hand sites,
their world poses and the helpers that pose and hold a receiving arm.

Hand sites (per hand, side L or R; frames on the hand body wrist.<side>):
    palm.<side>      the palm centre on the palm surface (between the thenar and hypothenar eminences, halfway from the wrist
                     crease to the knuckles); z out of the palm, x towards the fingers, y = z x x
    grasp.<side>     the grasp frame: the axis of a cylinder held in a power grasp (at the knuckle line, one grasp radius out
                     of the palm); same axes (y runs across the palm, the held cylinder's axis)
    receive.<side>   the open-hand receive zone: a box on the open palm and fingers (from the wrist crease to the finger tips,
                     1.5 palm widths across, from 12 mm below to 90 mm above the palm surface, scaled by hand length);
                     an object handed over rests with its centre of mass in it
They are computed from the body's own rest anatomy (bone heads and skin, the palm frame of contact_body._palm_frame), so they
scale with every body (infant to adult). Members get them as MJCF sites (install_sites, group 5, invisible) named
<prefix>hand_<kind>.<side>; the S01 resident's model is never changed: for him (and for any body) sites() computes the same
frames from the wrist body's pose.

    site_defs(h)                        -> {"palm.L": dict(bone, pos, quat, size, kind)}   (wrist-local, cached on h)
    install_sites(h)                    MJCF sites on the hand bodies (call before building the model; members only)
    sites(h, data=None)                 -> {"palm.L": dict(pos (3,), mat (3, 3), size (3,))} in world coordinates

Receiving arm:
    palm_up(h, side)                    turn the forearm and wrist (within range) so the palm faces up, fingers level
    hold_arm(model, data, body, side, scale)   active tone on the receiving arm's joints (shoulder, elbow, forearm, wrist) of a
                                        built Body; returns the bone names held (their spring zero keeps the posed angle)
"""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

SIDES = ("L", "R")
KINDS = ("palm", "grasp", "receive")
ADULT_HAND_M = 0.19  # wrist crease to middle finger tip of an adult man (sizes scale by the body's own hand length)
ZONE_BELOW_M, ZONE_ABOVE_M = 0.012, 0.090  # receive zone extent below / above the palm surface (adult; scaled)
GRASP_RADIUS_FRAC = (
    0.30  # grasp site: this fraction of the palm width out of the palm (an adult's ~2 cm: a 4 cm cylinder)
)
PALM_BONES = ("wrist", "metacarpal", "finger1-1")


# ---------------------------------------------------------------------------------------------------------------------------------
# site definitions
def _hand_geometry(h, side):
    """Rest-pose geometry of one hand: wrist head, palm frame, palm surface level, sizes."""
    from .contact_body import _palm_frame

    w, along, nrm, across, L = _palm_frame(h, side)
    H = lambda n: np.asarray(h.heads[h.idx(f"{n}.{side}")], float)
    v2, v5 = (H("finger2-1") - w) @ across, (H("finger5-1") - w) @ across
    mid, half = (v2 + v5) / 2, abs(v5 - v2) / 2
    width = float(np.linalg.norm(H("finger2-1") - H("finger5-1")))
    tip = np.asarray(h.tails[h.idx(f"finger3-3.{side}")], float)
    hand_len = float((tip - w) @ along)
    V = np.asarray(h.V, float)
    palm_ids = [h.idx(n) for n in h.labels if n.endswith("." + side) and n.startswith(PALM_BONES)]
    sel = np.isin(h.dom, palm_ids)
    P = V[sel] - w
    u, v, s = P @ along / L, (P @ across - mid) / half, P @ nrm
    patch = (u > 0.35) & (u < 0.80) & (np.abs(v) < 0.7)
    # the palm surface: the level of the eminences and the distal palm (the centre of the palm is hollow): 75th percentile of the
    # palmward heights of the palm skin over the central patch
    s_palm = float(np.percentile(s[patch], 75)) if patch.sum() >= 10 else float(np.max(s))
    return dict(
        w=w,
        along=along,
        nrm=nrm,
        across=across,
        L=float(L),
        mid=float(mid),
        width=width,
        hand_len=hand_len,
        s_palm=s_palm,
    )


def _frame_quat(along, nrm):
    x = along - (along @ nrm) * nrm
    x /= np.linalg.norm(x)
    z = nrm / np.linalg.norm(nrm)
    y = np.cross(z, x)
    return R.from_matrix(np.stack([x, y, z], 1)).as_quat(scalar_first=True)


def site_defs(h):
    """{"<kind>.<side>": dict(bone, pos, quat, size, kind)}: positions and orientations in the wrist body's frame (= the rest pose's
    world axes about the wrist bone head, as every body frame of the rest pose is aligned with the world). size: sphere radius for
    palm and grasp, box half extents (x along the fingers, y across, z out of the palm) for the receive zone. Cached on h."""
    got = getattr(h, "_hand_site_defs", None)
    if got is not None:
        return got
    out = {}
    for side in SIDES:
        g = _hand_geometry(h, side)
        sc = g["hand_len"] / ADULT_HAND_M
        q = _frame_quat(g["along"], g["nrm"])
        base = g["w"] + g["across"] * g["mid"]
        palm = base + g["along"] * 0.55 * g["L"] + g["nrm"] * g["s_palm"]
        grasp = base + g["along"] * 0.95 * g["L"] + g["nrm"] * (g["s_palm"] + GRASP_RADIUS_FRAC * g["width"])
        u0, u1 = 0.20 * g["L"], g["hand_len"]
        lo, hi = g["s_palm"] - ZONE_BELOW_M * sc, g["s_palm"] + ZONE_ABOVE_M * sc
        zone_c = base + g["along"] * (u0 + u1) / 2 + g["nrm"] * (lo + hi) / 2
        half = np.array([(u1 - u0) / 2, 0.75 * g["width"], (hi - lo) / 2])
        hd = np.asarray(h.heads[h.idx(f"wrist.{side}")], float)
        for kind, p, size in (
            ("palm", palm, np.full(3, 0.006 * sc)),
            ("grasp", grasp, np.full(3, GRASP_RADIUS_FRAC * g["width"])),
            ("receive", zone_c, half),
        ):
            out[f"{kind}.{side}"] = dict(
                bone=f"wrist.{side}", kind=kind, pos=(p - hd).tolist(), quat=q.tolist(), size=size.tolist()
            )
        out[f"geometry.{side}"] = dict(hand_len=g["hand_len"], palm_width=g["width"], palm_len=g["L"])
    h._hand_site_defs = out
    return out


def site_name(prefix, key):
    return f"{prefix}hand_{key}"


def install_sites(h):
    """Add the hand sites to h's MJCF (sites on wrist.L / wrist.R, group 5, invisible; no mass, no contact). Call before the
    model is built, after contact_body.install. Never used on the S01 resident (sites() computes his frames without them)."""
    if getattr(h, "_hand_sites_xml", False):
        return
    defs = site_defs(h)
    original = h.body_xml

    def body_xml(*a, **k):
        xml = original(*a, **k)
        for key, d in defs.items():
            if key.startswith("geometry"):
                continue
            tag = f'<body name="{h.prefix}{d["bone"]}" '
            i = xml.index(tag)
            j = xml.index(">", i) + 1
            p, q, s = d["pos"], d["quat"], d["size"]
            typ = "box" if d["kind"] == "receive" else "sphere"
            xml = (
                xml[:j]
                + (
                    f'<site name="{site_name(h.prefix, key)}" type="{typ}" pos="{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" '
                    f'quat="{q[0]:.6f} {q[1]:.6f} {q[2]:.6f} {q[3]:.6f}" size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" '
                    f'group="5" rgba="0.1 0.8 0.3 0"/>'
                )
                + xml[j:]
            )
        return xml

    h.body_xml = body_xml
    h._hand_sites_xml = True


def sites(h, data=None):
    """World frames of the hand sites: {"palm.L": dict(pos, mat, size, kind)} from the wrist bodies' current poses (h must be
    bound to its model; data defaults to h.data). Works for every body, with or without MJCF sites."""
    d = data if data is not None else h.data
    out = {}
    for key, s in site_defs(h).items():
        if key.startswith("geometry"):
            continue
        b = h.bid(s["bone"])
        Rb = d.xmat[b].reshape(3, 3)
        out[key] = dict(
            kind=s["kind"],
            pos=d.xpos[b] + Rb @ np.asarray(s["pos"]),
            mat=Rb @ R.from_quat(s["quat"], scalar_first=True).as_matrix(),
            size=np.asarray(s["size"], float),
        )
    return out


# ---------------------------------------------------------------------------------------------------------------------------------
# contact geometry for opening poses
def hand_geoms(model, h, side):
    """(palm geoms, finger geoms) of one hand: palm = wrist, metacarpals and the thumb's carpometacarpal block (the palm pads hang
    on these); fingers = the phalanges."""
    from .contact_body import geoms_of

    gs = geoms_of(model, h.prefix)
    palm = {g for g, b in gs.items() if b.endswith("." + side) and b.startswith(PALM_BONES)}
    fing = {
        g for g, b in gs.items() if b.endswith("." + side) and b.startswith("finger") and not b.startswith("finger1-1")
    }
    return palm, fing


# the receiving arm
def palm_normal(h, side, data=None):
    """World direction out of the palm (and towards the fingers) from the wrist body's pose."""
    d = data if data is not None else h.data
    s = site_defs(h)[f"palm.{side}"]
    Rm = d.xmat[h.bid(s["bone"])].reshape(3, 3) @ R.from_quat(s["quat"], scalar_first=True).as_matrix()
    return Rm[:, 2], Rm[:, 0]


def orient_palm(h, side, normal=(0.0, 0.0, 1.0), fingers=None, fingers_down_deg=8.0, swivel=True, swivel_deg=70.0):
    """Turn the forearm (pronation axis) and the wrist (flexion, deviation), and with swivel the whole arm about the shoulder-wrist
    line (the elbow moves, the wrist stays), all within range, so the palm normal points along `normal` (world) and the fingers
    along `fingers` (world; None: level, fingers_down_deg below horizontal). Returns the angle between the palm normal and
    `normal` (deg)."""
    from scipy.optimize import minimize

    io = h.jio
    up, fa, wr = f"upperarm01.{side}", f"lowerarm01.{side}", f"wrist.{side}"
    nf = list(io.dof_names(fa))
    q_up, q_fa, q_wr = io.get_angles(up).copy(), io.get_angles(fa).copy(), io.get_angles(wr).copy()
    eu, ef, ew = io.bones[up], io.bones[fa], io.bones[wr]
    ip = nf.index("pron")
    nt = np.asarray(normal, float) / np.linalg.norm(normal)
    ft = None if fingers is None else np.asarray(fingers, float) / np.linalg.norm(fingers)
    want = -np.sin(np.radians(fingers_down_deg))
    w0 = h.world_pos(wr)
    sh = h.world_pos(up)
    axis = (w0 - sh) / np.linalg.norm(w0 - sh)
    Wu0, Wp = h.world_rot(up), h.parent_rot(up)
    e0 = h.world_pos(fa)
    fa_rng = np.array(ef["ranges"][ip], float)
    wr_rng = np.array(ew["ranges"][:2], float)
    up_rng = np.array(eu["ranges"], float)
    if getattr(h, "member", None):  # household members turn forearm and wrist only within their comfortable range
        from . import comfort

        wn = list(io.dof_names(wr))
        m_ = np.array([4.0, -4.0])  # in from the ends, as comfort.clamp
        c = comfort.comfort_range("lowerarm01", "pron", getattr(h, "role", None))
        fa_rng = np.clip(np.radians(np.array(c) + m_), fa_rng[0], fa_rng[1])
        for k in range(2):
            c = comfort.comfort_range("wrist", wn[k], getattr(h, "role", None))
            if c is not None:
                wr_rng[k] = np.clip(np.radians(np.array(c) + m_), wr_rng[k][0], wr_rng[k][1])
        # the swivel turns the upper arm about its own axis too: keep that rotation inside its comfortable range (changing_rx's palm
        # up beside the pad swivelled the upper arm to 76 deg of rotation; the clamp then cut it to 70 and the palm turned away)
        for k, n_ in enumerate(io.dof_names(up)):
            c = comfort.comfort_range("upperarm01", n_, getattr(h, "role", None))
            if c is not None and ("upperarm01", n_) in comfort.COMFORT:
                up_rng[k] = np.clip(np.radians(np.array(c) + m_), up_rng[k][0], up_rng[k][1])

    def setx(x):
        if swivel:
            io.set_angles(up, q_up)
            h.set_joint(up, Wp.inv() * R.from_rotvec(axis * x[3]) * Wu0)
        a, b = q_fa.copy(), q_wr.copy()
        a[ip] = np.clip(x[0], *fa_rng)
        b[:2] = np.clip(x[1:3], wr_rng[:, 0], wr_rng[:, 1])
        io.set_angles(fa, a)
        io.set_angles(wr, b)
        h.mj.mj_kinematics(h.model, h.data)

    def cost(x):
        setx(x)
        n, al = palm_normal(h, side)
        c = 1.0 - n @ nt
        c += 0.5 * (al[2] - want) ** 2 if ft is None else 0.5 * (1.0 - al @ ft)
        c += 0.02 * float(np.sum(np.asarray(x[1:3]) ** 2))
        if swivel:
            qa = io.get_angles(up)
            c += 20.0 * float(np.sum(np.maximum(0, up_rng[:, 0] - qa) + np.maximum(0, qa - up_rng[:, 1])))
            c += 1e4 * float(np.sum((h.world_pos(wr) - w0) ** 2))
            c += 1e3 * max(0.0, e0[2] - h.world_pos(fa)[2] - 0.01) ** 2  # the elbow not pushed down into a support
            c += 0.01 * x[3] ** 2
        return c

    best = None
    starts = [
        np.r_[p0, q_wr[:2], ph]
        for p0 in np.radians([-80.0, -40.0, 0.0, 40.0, 75.0])
        for ph in (np.radians([0.0, -35.0, 35.0]) if swivel else [0.0])
    ]
    for x0 in starts:
        r = minimize(cost, x0, method="Nelder-Mead", options=dict(xatol=1e-4, fatol=1e-8, maxiter=800))
        if best is None or r.fun < best.fun:
            best = r
    if swivel:
        best.x[3] = float(np.clip(best.x[3], -np.radians(swivel_deg), np.radians(swivel_deg)))
    setx(best.x)
    h._pose_hooks()
    n, _ = palm_normal(h, side)
    return float(np.degrees(np.arccos(np.clip(n @ nt, -1, 1))))


def palm_up(h, side, fingers_down_deg=8.0):
    """orient_palm with the palm facing up and the fingers about level. Returns the palm's angle from vertical (deg). A household
    member's palm turns only as far as is comfortable (comfort.py), so it stays tilted by up to about 20 deg; its fingers are then
    raised into a shallow cup (FINGER_SHAPES "receive", about 20-30 deg) that holds a towel or cloth on the tilted palm."""
    member = getattr(h, "member", None)
    # a member's fingertips are raised a little (the cloth slid off over the fingertips of a palm tilted fingertips-down)
    fdd = MEMBER_FINGERS_UP_DEG if member else fingers_down_deg
    ang = orient_palm(h, side, (0.0, 0.0, 1.0), None, fdd)
    # the optimiser can stop in a local minimum with the forearm unturned (the child's palm stayed 67 deg from up, the forearm at 0):
    # refine from where it stopped while the palm is still well off up (the second pass found 4 deg, the forearm at 68)
    for _ in range(3):
        if ang <= PALM_UP_REFINE_DEG:
            break
        a2 = orient_palm(h, side, (0.0, 0.0, 1.0), None, fdd)
        if a2 >= ang - 0.5:
            break
        ang = a2
    if member:
        shape_fingers(h, side, "receive")
    return ang


MEMBER_FINGERS_UP_DEG = -10.0  # palm_up for a member: fingers 10 deg above level
PALM_UP_REFINE_DEG = 15.0  # palm_up refines the orientation while the palm is further than this from up


# finger shapes (deg of flexion per joint; thumb carpometacarpal abd and flex, thumb MCP and interphalangeal flexion, both default
# thumb_flex): relaxed keeps the opening's hand; cupped holds pills or water in the palm; grip is an open C for a glass about 7 cm across,
# the thumb opposed. The thumb carpometacarpal axes (joints.yaml): abd + = palmar abduction, out of the palm plane towards the palm
# side (range -55..+8), flex - = radial abduction, away from the index in the palm plane. A hand held out palm up to take something
# has its thumb opened to the side and lying about level with the palm; a "receive" shape with abd +20 (clipped to the +8 stop)
# leaves the thumb 40-50 mm above the palm, and a cloth set on the hand rests on the thumb alone and slides off. Opened (abd -10, flex
# -15, MCP and interphalangeal 8) the thumb's top is 11-13 mm above the palm surface, its tip 67-81 mm out from the palm centre.
FINGER_SHAPES = {
    # the thumb along the cup's side, not standing in it (abd -5 / flex -10: the child's paired cupped hands pushed his forearm to 80.5
    # deg; -10 / -5 / 5 and -5 / 0 left the cloth on his cupped hands 40-47 % carried by them)
    "cupped": dict(mcp=25.0, pip=35.0, dip=20.0, thumb_abd=-8.0, thumb_flex=-5.0, thumb_mcp=8.0, thumb_ip=8.0),
    "grip": dict(mcp=40.0, pip=35.0, dip=25.0, thumb_abd=5.0, thumb_flex=11.0, thumb_mcp=12.0, thumb_ip=8.0),
    "flat": dict(mcp=4.0, pip=6.0, dip=4.0, thumb_abd=0.0, thumb_flex=0.0),  # a hand laid flat on a surface
    # a palm-up hand cradling a mug from below: fingers and thumb curled up round a body about 8 cm across (a passive hand cannot hold a
    # mug in an upright C grip: nothing closes it, and the mug slid through the C)
    "mug": dict(mcp=18.0, pip=28.0, dip=14.0, thumb_abd=8.0, thumb_flex=20.0, thumb_mcp=10.0, thumb_ip=10.0),
    "receive": dict(
        mcp=22.0, pip=20.0, dip=10.0, thumb_abd=-10.0, thumb_flex=-15.0, thumb_mcp=8.0, thumb_ip=8.0
    ),  # a member's
    # receiving palm: a shallow cup, the thumb opened
}


def shape_fingers(h, side, shape):
    """Set the finger joints of one hand to a FINGER_SHAPES shape (within range). None and "relaxed" select the resting curl."""
    from . import hands

    sp = FINGER_SHAPES[shape] if shape and shape != "relaxed" else None
    hands.relax(h, side)
    if sp is None:
        return
    io = h.jio
    for i in range(1, 6):
        for k, key in ((1, "mcp"), (2, "pip"), (3, "dip")):
            bone = f"finger{i}-{k}.{side}"
            if bone not in io.bones or io.kind(bone) != "hinge":
                continue
            names = list(io.dof_names(bone))
            q = io.get_angles(bone).copy()
            e = io.bones[bone]
            if i == 1:
                if k == 1:
                    if "abd" in names:
                        q[names.index("abd")] = np.radians(sp["thumb_abd"])
                    q[names.index("flex")] = np.radians(sp["thumb_flex"])
                else:
                    q[names.index("flex")] = np.radians(sp.get("thumb_mcp" if k == 2 else "thumb_ip", sp["thumb_flex"]))
            else:
                q[names.index("flex")] = np.radians(sp[key])
            io.set_angles(bone, np.clip(q, e["ranges"][:, 0], e["ranges"][:, 1]))
    h.mj.mj_kinematics(h.model, h.data)


ARM_HOLD_BONES = ("clavicle", "shoulder01", "upperarm01", "lowerarm01", "wrist")
# active tone of a receiving arm (N*m/rad, for the S01 resident's size: 70 kg, 1.676 m; members scale by household.tone_scale):
# about 20 x the gravity torque of the arm plus a 0.3 kg object at the hand at each joint (sag about 3 deg under the arm's own weight,
# about 1 deg more with the object); forearm rotation and wrist hold the palm-up orientation
ARM_HOLD_K = {"clavicle": 150.0, "shoulder01": 150.0, "upperarm01": 150.0, "lowerarm01": 60.0, "wrist": 15.0}
ARM_HOLD_PRON_K = 10.0
ARM_HOLD_FINGER_K = (
    0.6  # the open receiving hand: a little tone in fingers and metacarpals (their zero is still re-set to the
)
#                                  settled angle: this only slows the creep of an unsupported open hand, 1.2-1.5 deg in 5 s without it)


def hold_bones(side):
    return [f"{b}.{side}" for b in ARM_HOLD_BONES]


def hold_arm(model, data, body, side, scale=1.0, finger_k=None):
    """Active tone on the receiving arm of a built Body (robocare.resident.body.Body): stiffness of its shoulder girdle, shoulder,
    elbow, forearm and wrist joints set to ARM_HOLD_K x scale (forearm rotation ARM_HOLD_PRON_K x scale), damping recomputed.
    The joints' spring zeros stay where Body put them (the opening's). finger_k: tone floor of the open hand's fingers (N*m/rad at
    the old person's size; None = ARM_HOLD_FINGER_K); an opening records the value it was settled with ("finger_k") and is applied with it.
    Returns the bone names held."""
    held_b = set(hold_bones(side))
    new = []
    for name, qi, di, k in body.hinges:
        fk = ARM_HOLD_FINGER_K if finger_k is None else finger_k
        if fk and name.endswith("." + side) and name.startswith(("finger", "metacarpal")):
            kk = np.maximum(np.asarray(k, float), fk * scale)
            model.jnt_stiffness[model.dof_jntid[di]] = kk
            new.append((name, qi, di, kk))
            continue
        if name in held_b:
            base = name[:-2]
            names = list(body.jio.dof_names(name))
            kk = (
                np.array(
                    [ARM_HOLD_PRON_K if (base == "lowerarm01" and n == "pron") else ARM_HOLD_K[base] for n in names]
                )
                * scale
            )
            jids = model.dof_jntid[di]
            model.jnt_stiffness[jids] = kk
            new.append((name, qi, di, kk))
        else:
            new.append((name, qi, di, k))
    body.hinges = new
    mujoco.mj_forward(model, data)
    body._damping()
    return sorted(n for n, *_ in new if n in held_b)
