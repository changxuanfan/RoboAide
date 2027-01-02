"""Hand-over support for every person of the household (the S01 resident "old_person" and the household members): named hand sites,
their world poses and the tone that holds a receiving arm.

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
    hold_arm(model, data, body, side, scale)   active tone on the receiving arm's joints (shoulder, elbow, forearm, wrist) of a
                                        built Body; returns the bone names held (their spring zero keeps the posed angle)
"""

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

SIDES = ("L", "R")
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
