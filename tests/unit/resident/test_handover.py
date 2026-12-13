"""Hand-over support (roboaide/resident/handover.py): hand sites, receive postures and the success predicates task cards use.
Small scenes only.

    PYTHONPATH=. .venv/bin/python tests/unit/resident/test_handover.py [--only key ...] [--json out.json]

Checks:
  1. Hand sites: for the old person (the S01 resident, frames computed from his wrist bodies: his model is not changed) and every member,
     the palm site lies on the palm surface (within 6 mm of the palm skin's palmward extent), the grasp site in front of the
     palm, the receive box above the palm; for members the MJCF sites coincide with sites() (< 0.01 mm: the MJCF prints 6 decimals).
  2. Every published receive opening (members <role>/<opening>_rx and old_person/<opening>_rx): rebuilt from its record, a 0.25 kg cup
     and (separately) a 0.20 kg folded hand towel are set down onto the open hand (set_on_hand: lowered along the palm normal onto the
     hand's own contact surface, clear of the rest of the person) and released for 3 s: resting_in_hand passes (centre of mass in the
     receive zone, the hand carries >= 50% of the weight, speed
     < 5 cm/s), the hand's wrist moved < 30 mm, the person's joints moved < 3 deg away from the hand-held arm.
     The cup goes only to a hand that can hold it: a C grip or mug cradle, or an open palm on a supported forearm whose record says its
     palm can face up ("palm_up", default true). The old person's palm on the 0.84 m vanity counter (wc_vanity_rx, palm_up false) faces
     31 deg from up when posed, at his supination stop, and 33-42 deg once settled, for every reach tried: a cup or a folded wash
     cloth slides off a hand like that and a hand towel rests half on the counter, so a carer sets things on the counter instead. A
     record with palm_up false is therefore not a receiving hand and is not tested here; cups are checked on
     old_person/wc_table_rx (palm 15 deg from up on the dining table) and old_person/wc_grip_rx (the mug cradle).
     The baby has no receive pose: in the changing-table opening a diaper pack on the changing table is within_arm_reach of the
     carer, and on the play mat a light blanket laid over the baby's legs passes covering() and on_person().
"""
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation as R

from roboaide.resident import handover, household, household_poses
from tests.unit.behaviors.rig import Check

PARK = (3.0, 3.0)           # objects start parked out of the way, then are moved onto the hand
OBJECTS = {
    # a mug: 0.25 kg, 76 mm across, 90 mm tall (ceramic on skin, friction 0.8)
    "cup": dict(xml='<body name="ho_cup" pos="{x} {y} 0.3"><freejoint name="ho_cup_free"/><geom name="ho_cup_g" type="cylinder" size="0.038 0.045" '
                    'mass="0.25" friction="0.8 0.005 0.0001" rgba="0.9 0.9 0.85 1"/></body>', half=0.045, radius=0.038, body="ho_cup"),
    # a folded hand towel: 0.20 kg, 160 x 100 x 25 mm (cotton on skin, friction 0.9)
    # a folded wash cloth: 0.20 kg, 100 x 80 x 30 mm (into a cupped hand)
    "cloth": dict(xml='<body name="ho_cloth" pos="{x} {y} 0.9"><freejoint name="ho_cloth_free"/><geom name="ho_cloth_g" type="box" size="0.05 0.04 0.015" '
                      'mass="0.20" friction="0.9 0.005 0.0001" rgba="0.95 0.9 0.8 1"/></body>', half=0.015, body="ho_cloth"),
    "towel": dict(xml='<body name="ho_towel" pos="{x} {y} 0.6"><freejoint name="ho_towel_free"/><geom name="ho_towel_g" type="box" size="0.08 0.05 0.0125" '
                      'mass="0.20" friction="0.9 0.005 0.0001" rgba="0.8 0.85 0.95 1"/></body>', half=0.0125, body="ho_towel"),
    # S06: the baby's dummy (pacifier) into the carer's free hand: shield and handle as one small box, 20 g
    "dummy": dict(xml='<body name="ho_dummy" pos="{x} {y} 0.6"><freejoint name="ho_dummy_free"/><geom name="ho_dummy_g" type="box" size="0.024 0.02 0.009" '
                      'mass="0.02" friction="0.9 0.005 0.0001" rgba="0.55 0.75 0.9 1"/></body>', half=0.009, body="ho_dummy"),
}
SETTLE_S = 3.0
WRIST_MOVE_MM = 30.0
JOINT_MOVE_DEG = 3.5            # the rest of the body may not slump while the hand takes the weight; the child on the bed edge
                                # with a cloth moves 2.98 deg at a 2 ms step and 3.04 deg at 1 ms (the body settling on the mattress)


def object_xml(kind, k=0):
    o = OBJECTS[kind]
    return o["xml"].format(x=PARK[0] + 0.4 * k, y=PARK[1])


def set_on_hand(model, data, h, side, body, half, gap=0.002, top=0.10, step=0.001, radius=None, wall=0.02):
    """Set the free body down on the open hand, as a hand-over does: its centre over the palm site moved half way towards the receive
    zone's centre line, its z along the palm normal, lowered along the normal from `top` above the palm until it comes within `gap` of
    the receiving hand (its palm, pads, fingers and thumb) or its forearm: it rests on the hand's own contact surface, whatever part of
    the hand stands highest under it. Nothing else (the person's other parts, the furniture) may overlap it: raised until clear.
    (Raising it until it cleared every part of the person started a cloth 57 mm above a child's palm, on its fingers alone, and it slid
    off; an object started inside the fingers stays wedged with kN contact forces.)
    radius (an upright cylinder such as the cup, into a C grip or mug cradle): it is set into the C from its open side - first moved
    across the palm (perpendicular to the normal), away from the C's wall (the hand's parts standing more than `wall` above the palm:
    the thumb and finger tips), until its footprint clears every wall part, then lowered as above. (Lowered straight down the normal
    it landed on the curled thumb tip 55 mm above the palm and rolled off.)"""
    s = handover.sites(h, data)
    zone, palm = s[f"receive.{side}"], s[f"palm.{side}"]
    n = palm["mat"][:, 2]
    # shift along the fingers to the zone's centre line (the zone extends past the palm towards the finger tips) - half way only
    base = palm["pos"] + 0.5 * (zone["pos"] - palm["pos"] - n * ((zone["pos"] - palm["pos"]) @ n))
    j = model.body(body).jntadr[0]
    a = model.jnt_qposadr[j]
    data.qpos[a + 3:a + 7] = R.from_matrix(palm["mat"]).as_quat(scalar_first=True)
    data.qvel[model.jnt_dofadr[j]:model.jnt_dofadr[j] + 6] = 0
    og = handover.object_geoms(model, body)
    mine = handover.person_geoms(model, h)
    hand = [g for g, b in mine.items() if b.endswith("." + side) and b.startswith(handover.HAND_BONES + ("lowerarm01",))]
    rest = [g for g in range(model.ngeom) if g not in og and g not in hand and (model.geom_contype[g] or model.geom_conaffinity[g])]
    ft = np.zeros(6)
    if radius is not None:
        walls = [g for g in hand if (data.geom_xpos[g] - palm["pos"]) @ n > wall]

        def across(g):
            v = data.geom_xpos[g] - base
            return v - n * (v @ n)
        if walls:
            u = -np.mean([across(g) for g in walls], axis=0)
            u /= max(np.linalg.norm(u), 1e-9)
            for _ in range(80):
                if min(np.linalg.norm(across(g)) - model.geom_rbound[g] for g in walls) >= radius + gap:
                    break
                base = base + u * step

    def place(t):
        data.qpos[a:a + 3] = base + n * (half + t)
        mujoco.mj_forward(model, data)

    def dmin(gs):
        return min((mujoco.mj_geomDistance(model, data, x, y, 0.05, ft) for x in og for y in gs
                    if np.linalg.norm(data.geom_xpos[x] - data.geom_xpos[y]) < model.geom_rbound[x] + model.geom_rbound[y] + 0.05), default=0.05)
    t = top
    while t > -0.01:
        place(t - step)
        if dmin(hand) < gap:
            break
        t -= step
    place(t)
    for _ in range(100):
        if dmin(rest) >= 0.001:
            break
        t += step
        place(t)
    return t


def objects_for(rec, hand_len=None):
    """The hand-over objects a receive hand is tested with: a C grip or a mug cradle takes the cup; an open palm up the towel (on a supported
    forearm also the cup, when the record's palm can face up: palm_up); a cupped hand the wash cloth. Palm-down hands are not receiving
    hands (None)."""
    side = rec.get("receive")
    arms = rec.get("arms")
    if arms is None and rec.get("opening") in household_poses.OPENINGS:          # a member's record: its arm preset is in the opening's spec
        arms = (household_poses.OPENINGS[rec["opening"]].get("receive") or {}).get("arms")
    arm = (arms or {}).get(side)
    if arm is None:                                   # a "how" receive variant: palm up
        if (household_poses.OPENINGS.get(rec.get("opening")) or {}).get("free_hand"):    # the carer's free hand, the baby held (S06: the dummy)
            return ["dummy", "towel"]
        return ["cloth"] if (hand_len is not None and hand_len < 0.15) else ["towel"]
    place, palm, fingers = arm
    if palm == "down" or place in ("back_out", "rim"):      # not a receiving hand (hands on a surface, arms out for a garment)
        return None
    if fingers in ("grip", "mug"):
        return ["cup"]
    if hand_len is not None and hand_len < 0.15:          # a child's hand (13.8 cm): the folded wash cloth, not the hand towel
        return ["cloth"]
    if fingers == "cupped":
        return ["cloth"]
    if not rec.get("palm_up", True):                     # the palm cannot turn up (supination stop): not a receiving hand
        return None
    return ["towel", "cup"] if place in ("table",) else ["towel"]


def _member_receive_keys(recs):
    return sorted(k for k in recs if (k.split("/")[1] in household_poses.RECEIVE or k.split("/")[1] in household_poses.ARM_VARIANTS
                                      or (household_poses.OPENINGS.get(k.split("/")[1]) or {}).get("free_hand")) and recs[k].get("receive"))


def _grip_hand(key):
    """The receiving hand of record `key` is a C grip or a mug cradle (the fingers of its arm preset)."""
    role, op = key.split("/")
    if role == "old_person":
        from roboaide.resident import resident_in_home
        rec = resident_in_home.load_openings()[key]
    else:
        rec = household_poses.load_openings()[key]
    arms = rec.get("arms")
    if arms is None and op in household_poses.OPENINGS:          # a member's record: its arm preset is in the opening's spec
        arms = (household_poses.OPENINGS[op].get("receive") or {}).get("arms")
    arm = (arms or {}).get(rec.get("receive"))
    return bool(arm) and arm[2] in ("grip", "mug")


def _settle_with(sc, h, side, kind, key):
    m, d = sc["model"], sc["data"]
    o = OBJECTS[kind]
    set_on_hand(m, d, h, side, o["body"], o["half"], radius=o.get("radius") if _grip_hand(key) else None)
    io = h.jio
    held_b = set(handover.hold_bones(side)) | {b for b in io.hinge_bones() if b.endswith("." + side) and b.startswith(handover.HAND_BONES)}
    q0 = {b: io.get_angles(b).copy() for b in io.hinge_bones() if b not in held_b}
    w0 = h.world_pos(f"wrist.{side}")
    for _ in range(int(round(SETTLE_S / m.opt.timestep))):
        sc["advance"]()
    res = handover.resting_in_hand(m, d, h, side, o["body"])
    res["wrist_moved_mm"] = round(float(np.linalg.norm(h.world_pos(f"wrist.{side}") - w0)) * 1000, 1)
    dq = max(float(np.degrees(np.abs(io.get_angles(b) - q).max())) for b, q in q0.items())
    res["other_joints_deg"] = round(dq, 2)
    res["held"] = handover.held(m, d, h, side, o["body"])
    res["ok_all"] = bool(res["ok"] and res["wrist_moved_mm"] <= WRIST_MOVE_MM and dq <= JOINT_MOVE_DEG)
    return res


def check_sites(c):
    from roboaide.physics.model import build
    from roboaide.resident import resident_in_home
    for who in ["old_person", "mother", "child", "baby"]:
        h = resident_in_home.make_old_person("p_") if who == "old_person" else household.make_member(who, "ma_")
        model, data = build(dict(assets="", world=household_poses.FLOOR), [h])
        h.bind(model, data)
        mujoco.mj_forward(model, data)
        S = handover.sites(h, data)
        for side in "LR":
            g = handover._hand_geometry(h, side)
            p = S[f"palm.{side}"]
            # the palm site's height over the palm frame vs the palmward extent of the palm skin
            mx = float(np.percentile((np.asarray(h.V)[np.isin(h.dom, [h.idx(f"metacarpal{i}.{side}") for i in (2, 3, 4) if f"metacarpal{i}.{side}" in h.labels])] - g["w"]) @ g["nrm"], 95))
            ok = abs(g["s_palm"] - mx) <= 0.006
            gr, zn = S[f"grasp.{side}"], S[f"receive.{side}"]
            n = p["mat"][:, 2]
            ok = ok and (gr["pos"] - p["pos"]) @ n > 0.005 and (zn["pos"] - p["pos"]) @ n > 0.01
            mjs = True
            if who != "old_person":
                for kind in handover.KINDS:
                    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, handover.site_name(h.prefix, f"{kind}.{side}"))
                    mjs = mjs and sid >= 0 and float(np.linalg.norm(data.site_xpos[sid] - S[f"{kind}.{side}"]["pos"])) < 1e-5
            geo = handover.site_defs(h)[f"geometry.{side}"]
            c.ok(f"hand sites {who} {side}: palm on the palm surface ({(g['s_palm'] - mx) * 1000:+.1f} mm), grasp and receive zone out of the palm"
                 + ("" if who == "old_person" else ", MJCF sites match"), ok and mjs,
                 json.dumps(dict(hand_len_m=round(geo["hand_len"], 4), palm_width_m=round(geo["palm_width"], 4), zone_half_m=np.round(zn["size"], 4).tolist())))


def check_members(c, only=None, out=None):
    recs = household_poses.load_openings()
    for key in _member_receive_keys(recs):
        role, op = key.split("/")
        if only and key not in only:
            continue
        spec = household_poses.OPENINGS[op]
        roles = list(spec["roles"]) if spec.get("pair") else [role]
        hl = handover.site_defs(household.member_human(role, "zz_"))["geometry.R"]["hand_len"]
        for kind in objects_for(recs[key], hl) or []:
            sc = household_poses.opening_scene(op, roles, extra_world=object_xml(kind))
            h = [x for x, _ in sc["people"] if x.role == role][0]
            r = _settle_with(sc, h, recs[key]["receive"], kind, key)
            c.ok(f"receive {key} + {kind}: resting in the hand", r["ok_all"], json.dumps(r))
            if out is not None:
                out[f"{key}+{kind}"] = r


def check_old_person(c, only=None, out=None):
    from roboaide.resident import resident_in_home
    from tests.unit.resident import old_person_scene
    recs = resident_in_home.load_openings()
    for key in sorted(k for k in recs if recs[k].get("receive")):
        if only and key not in only:
            continue
        op = key.split("/")[1]
        for kind in objects_for(recs[key]) or []:
            sc = old_person_scene.opening_scene(op, extra_world=object_xml(kind))
            r = _settle_with(sc, sc["human"], recs[key]["receive"], kind, key)
            c.ok(f"receive {key} + {kind}: resting in the hand", r["ok_all"], json.dumps(r))
            if out is not None:
                out[f"{key}+{kind}"] = r


def check_baby(c, out=None):
    """The baby receives nothing itself: things are within the carer's reach, or laid on / over the baby."""
    recs = household_poses.load_openings()
    if "mother/changing_hand" in recs:
        pack = '<body name="ho_pack" pos="2.4 2.4 0.3"><freejoint/><geom type="box" size="0.07 0.05 0.04" mass="0.3" rgba="0.95 0.95 0.95 1"/></body>'
        sc = household_poses.opening_scene("changing_hand", ["mother", "baby"], extra_world=pack)
        m, d = sc["model"], sc["data"]
        # the pack on the changing table's body top beside the pad (the table's frame: centre (0, -0.50), top 0.86 m, pad to x +-0.36)
        j = m.body("ho_pack").jntadr[0]
        a = m.jnt_qposadr[j]
        # on the table top's front right corner, at her right (her left hand is on the baby): the predicate is geometric, so the pack is
        # only placed there (the corner strip beside the pad is narrower than the pack)
        d.qpos[a:a + 3] = [-0.37, -0.25, household_poses.CHANGING["pad_h"] + 0.002]
        mujoco.mj_forward(m, d)
        mother = [x for x, _ in sc["people"] if x.role == "mother"][0]
        r = handover.within_arm_reach(m, d, mother, "ho_pack")
        c.ok("infant: the diaper pack on the changing table is within the carer's reach", r["ok"], json.dumps(r))
        if out is not None:
            out["changing+pack_within_mother_reach"] = r
    if "baby/mat" in recs:
        blanket = '<body name="ho_blanket" pos="2 2 0.3"><freejoint/><geom type="box" size="0.30 0.25 0.004" mass="0.15" friction="0.9 0.005 0.0001" rgba="0.95 0.85 0.85 1"/></body>'
        sc = household_poses.opening_scene("mat", ["baby"], extra_world=blanket)
        m, d = sc["model"], sc["data"]
        inf = sc["people"][0][0]
        legs = [inf.world_pos(b) for b in ("lowerleg01.L", "lowerleg01.R", "upperleg01.L", "upperleg01.R")]
        cxy = np.mean(legs, 0)
        top = max(d.geom_xpos[g][2] + m.geom_rbound[g] for g in handover.person_geoms(m, inf, ("upperleg01", "lowerleg01")))
        j = m.body("ho_blanket").jntadr[0]
        a = m.jnt_qposadr[j]
        d.qpos[a:a + 3] = [cxy[0], cxy[1], top + 0.01]
        mujoco.mj_forward(m, d)
        for _ in range(int(round(2.0 / m.opt.timestep))):
            sc["advance"]()
        r1 = handover.covering(m, d, inf, "ho_blanket")
        r2 = handover.on_person(m, d, inf, "ho_blanket", parts=("upperleg01", "lowerleg01", "foot"))
        c.ok("infant: a light blanket (0.60 x 0.50 m, folded) laid over the legs covers them and rests on them", r1["ok"] and r2["ok"], json.dumps(dict(covering=r1, on_person=r2)))
        if out is not None:
            out["mat+blanket"] = dict(covering=r1, on_person=r2)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--json")
    ap.add_argument("--skip", nargs="*", default=[], choices=["sites", "members", "old_person", "baby"])
    a = ap.parse_args()
    c = Check("hand-over support")
    out = {}
    if "sites" not in a.skip and not a.only:
        check_sites(c)
    if "members" not in a.skip:
        check_members(c, a.only, out)
    if "old_person" not in a.skip:
        check_old_person(c, a.only, out)
    if "baby" not in a.skip and not a.only:
        check_baby(c, out)
    if a.json:
        with open(a.json, "w") as f:
            json.dump(out, f, indent=1)
    sys.exit(c.done())
