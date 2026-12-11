"""Stretch 3 gripper SG3: conversion between command and opening, maximum opening, grip force limit, the manufacturer's overload
protection. Small model, about 30 seconds.

    .venv/bin/python tests/unit/robots/test_stretch3_gripper.py

Without the patches: the gripper actuator has no force limit (about 101 N with the slide against its limit, about 25 N on one finger
face); the command is the slide position, unrelated to the manufacturer's percentage; the pad collision box is 3.3 mm thicker than the
visual.
"""
import json
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from roboaide.robots import stretch3
from roboaide.robots.stretch3 import native as N
from roboaide.robots.stretch3 import params as P
from tests.unit.behaviors import rig as testkit
from tests.unit.robots import rig_stretch3 as bench

PFX = "robot/"
OUT = os.path.join(tempfile.gettempdir(), "roboaide-tests", "robots/stretch3")
REC = {}


def arm_pose(m, d):
    q = lambda n: m.jnt_qposadr[m.joint(PFX + n).id]
    d.qpos[q("joint_lift")] = 0.6
    for n in ("joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"):
        d.qpos[q(n)] = 0.05
    d.qpos[q("joint_wrist_yaw")] = 0.0
    mujoco.mj_forward(m, d)


def fresh(world_xml="", pct=0.0):
    m, d = bench.scene(world_xml=world_xml)
    stretch3.place(m, d, PFX, (0, 0, 0), gripper_pct=pct)
    arm_pose(m, d)
    drv = stretch3.Driver(m, d, PFX)
    bench.settle(m, d, drv, 0.3)
    return m, d, drv


def tips(m, d):
    out = []
    for side in ("left", "right"):
        out.append([g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == PFX + f"rubber_tip_{side}" and m.geom_contype[g]][0])
    return out


def pad_set(m, side):
    b = m.body(PFX + f"rubber_tip_{side}").id
    return [g for g in range(m.ngeom) if m.geom_bodyid[g] == b and (m.geom_contype[g] or m.geom_conaffinity[g])]


def gap(m, d):
    """Distance between the inner faces of the two pads: the smallest distance between any piece of the left pad set and any of the
    right (the pads are fitted sets of pieces, collision_pieces.json)."""
    return min(float(mujoco.mj_geomDistance(m, d, a, b, 1.0, np.zeros(6))) for a in pad_set(m, "left") for b in pad_set(m, "right"))


def aperture(c):
    m, d, drv = fresh()
    n = drv.native
    g = n.end_of_arm.get_joint("stretch_gripper")
    rows = []
    for pct in (0, 20, 50, 70, 100):
        n.end_of_arm.move_to("stretch_gripper", pct)
        bench.run(m, d, drv, 1.5)
        rows.append((pct, P.gripper_pct_to_aperture(pct), gap(m, d), drv.state()["grippers"]["right"]["opening_m"]))
    err = max(abs(r[1] - r[2]) for r in rows)
    c.ok("command percentage → distance between the inner pad faces = 0.09 / 70 × command (stretch_body GripperConversion), error < 2 mm; the opening reported by state() is right too", err < 0.002 and max(abs(r[2] - r[3]) for r in rows) < 0.002,
         "; ".join(f"{p}→{a * 1000:.1f}/{gm * 1000:.1f} mm" for p, a, gm, _ in rows))
    REC["pct_to_gap_mm"] = {str(p): round(gm * 1000, 1) for p, a, gm, _ in rows}
    n.end_of_arm.pose("stretch_gripper", "open")
    bench.run(m, d, drv, 2.0)
    full = gap(m, d)
    c.ok("the manufacturer's 'open' pose = the widest the model can open: about 155 mm between the inner pad faces (extrapolating the manufacturer's calibration line to pct_max_open 177.6 gives 228 mm; 90 mm is only the calibration point)",
         abs(full - N.MODEL_MAX_APERTURE) < 0.004, f"{full * 1000:.1f} mm, pct {g.pct_max_open:.1f}")
    REC["max_gap_mm"] = round(full * 1000, 1)
    n.end_of_arm.move_to("stretch_gripper", -100)
    bench.run(m, d, drv, 1.5)
    c.ok("-100 (fully closed): the two pads press against each other without passing through (penetration < 1 mm)", gap(m, d) > -0.001, f"{gap(m, d) * 1000:.2f} mm")


def grip_force(c):
    # grip a fixed rigid block and measure the normal force on one finger face. Widths 2 / 10 / 40 / 70 / 110 mm
    m0, d0, drv0 = fresh(pct=110)
    drv0.native.end_of_arm.move_to("stretch_gripper", 110)
    bench.run(m0, d0, drv0, 1.5)
    tl, tr = tips(m0, d0)
    pl, pr = d0.geom_xpos[tl].copy(), d0.geom_xpos[tr].copy()
    center, axis = (pl + pr) / 2, (pl - pr) / np.linalg.norm(pl - pr)
    z = np.array([0, 0, 1.0]) - axis * axis[2]
    z /= np.linalg.norm(z)
    quat = Rotation.from_matrix(np.c_[axis, np.cross(z, axis), z]).as_quat(scalar_first=True)
    forces = {}
    for w in (0.01, 0.04, 0.07, 0.11):          # a 2 mm sheet cannot be gripped: the edges of the two pads touch first (the pads are 40 mm square and mounted at an angle)
        box = (f'<body name="blk" pos="{center[0]} {center[1]} {center[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}">'
               f'<geom name="blk" type="box" size="{w / 2} 0.03 0.03"/></body>')
        m, d, drv = fresh(box, pct=110)
        n = drv.native
        g = n.end_of_arm.get_joint("stretch_gripper")
        g.overload_sentry = False
        r = drv.gripper("right", 0.0, None)
        blk = m.geom("blk").id
        bench.run(m, d, drv, 1.5)
        f = np.zeros(6)
        per = {"left": 0.0, "right": 0.0}
        for i in range(d.ncon):
            cc = d.contact[i]
            if blk in (cc.geom1, cc.geom2):
                other = cc.geom2 if cc.geom1 == blk else cc.geom1
                mujoco.mj_contactForce(m, d, i, f)
                side = "left" if "left" in m.body(m.geom_bodyid[other]).name else "right"
                per[side] += f[0]
        forces[w] = per
    avg = {w: (p["left"] + p["right"]) / 2 for w, p in forces.items()}
    c.ok("fully closed (-100, force limit at the specified 33 N) on a fixed rigid block: mean finger face force of both sides 12-36 N, the larger side at most 36 N (the variation with width is the finger lever geometry; unequal sides come from the wrist yaw servo being pushed aside)",
         min(avg.values()) > 12 and max(max(p.values()) for p in forces.values()) < 36,
         "; ".join(f"{w * 1000:.0f} mm: {p['left']:.1f}/{p['right']:.1f} N" for w, p in forces.items()))
    REC["grip_force_n_by_width_mm"] = {f"{w * 1000:.0f}": round((p["left"] + p["right"]) / 2, 1) for w, p in forces.items()}
    # force_n interface: calibration table lookup by opening (grip_table.json). 5 widths × 3 force levels, one-side finger face force error ≤ 5%
    import tests.unit.robots.rig_stretch3 as grip_cal
    errs, cells = [], []
    for w in (0.025, 0.07, 0.09, 0.11, 0.13):
        for F in (6.0, 12.0, 20.0):
            got = grip_cal.squeeze(w, force_n=F)[0]
            errs.append(abs(got - F) / F)
            cells.append(f"{w * 1000:.0f}mm/{F:.0f}N→{got:.2f}")
    c.ok("gripper(force_n): 5 widths (25/70/90/110/130 mm, points of the calibration table) × 3 force levels (6/12/20 N), one-side finger face force error ≤ 5%", max(errs) <= 0.05,
         f"largest error {max(errs) * 100:.1f}%; " + ", ".join(cells))
    REC["force_n_calibrated"] = dict(max_err_pct=round(max(errs) * 100, 2), cells=cells)
    off = []
    for w in (0.075, 0.087, 0.112):
        for F in (6.0, 12.0, 20.0):
            got = grip_cal.squeeze(w, force_n=F)[0]
            off.append((w, F, round(got, 2)))
    oerr = max(abs(g - F) / F for _, F, g in off)
    c.ok("between the grid points of the calibration table (75/87/112 mm, the smooth range at openings ≥ 65 mm) interpolation error ≤ 5%", oerr <= 0.05, f"{oerr * 100:.1f}%: {off}")
    REC["force_n_offgrid"] = dict(max_err_pct=round(oerr * 100, 2), cells=off)
    # the range 30-65 mm (the table has a row every 2.5 mm here): between grid points
    mid = []
    for w in (0.0335, 0.0435, 0.0535, 0.0635):
        for F in (6.0, 12.0, 20.0):
            got = grip_cal.squeeze(w, force_n=F)[0]
            mid.append((w, F, round(got, 2)))
    merr = max(abs(g - F) / F for _, F, g in mid)
    # This range is judged at ≤ 10%: at narrow openings the two pads press on the object at an angle and wedge it by friction, and the
    # wedging changes slowly over time (asking 20 N at 32 mm: 22.6 / 24.3 / 26.5 N at 1.5 / 2.5 / 4 s); this is a structural property of
    # the hand and an opening lookup table cannot get it below 5%; the real robot's grip force is itself only derived from the servo output
    c.ok("range 30-65 mm between grid points (33.5/43.5/53.5/63.5 mm) × 3 force levels, error ≤ 10% (the pads wedge here and drift, see the comment)", merr <= 0.10, f"{merr * 100:.1f}%: {mid}")
    REC["force_n_30_65mm"] = dict(max_err_pct=round(merr * 100, 2), cells=mid)
    # manufacturer overload protection: after 0.5 s of holding still it backs off until the effort is < 20%
    w = 0.04
    box = (f'<body name="blk" pos="{center[0]} {center[1]} {center[2]}" quat="{quat[0]} {quat[1]} {quat[2]} {quat[3]}">'
           f'<geom name="blk" type="box" size="{w / 2} 0.03 0.03"/></body>')
    m, d, drv = fresh(box, pct=110)
    blk = m.geom("blk").id
    f = np.zeros(6)
    n = drv.native
    n.set_sentry("stretch_gripper_overload", True)        # off by default in this project; this item checks the manufacturer's overload protection, so it is switched on explicitly
    r = drv.gripper("right", 0.0, None)
    log = []
    bench.run(m, d, drv, 12.0, lambda: log.append((d.time, drv.native.end_of_arm.get_joint("stretch_gripper").status["effort"])))
    tot = []
    for i in range(d.ncon):
        cc = d.contact[i]
        if blk in (cc.geom1, cc.geom2):
            mujoco.mj_contactForce(m, d, i, f)
            tot.append(f[0])
    per_sentry = sum(tot) / 2
    g = n.end_of_arm.get_joint("stretch_gripper")
    c.ok("manufacturer gripper overload protection (on by default for the manufacturer, off by default in this project, switched on here): after 0.5 s holding it backs off, the effort returns to about 20% of full scale, the sustained one-side grip force is about a fifth of full force (±25%)",
         g.status["backoffs"] > 0 and abs(abs(g.status["effort"]) - 20) < 3 and abs(per_sentry - 0.2 * avg[0.04]) < 0.25 * 0.2 * avg[0.04] + 1.0,
         f"backed off {g.status['backoffs']} times, effort {g.status['effort']:.1f}%, one side {per_sentry:.2f} N; sustained_force_n={r['applied']['sustained_force_n']}")
    REC["sentry"] = dict(backoffs=g.status["backoffs"], effort_pct=round(g.status["effort"], 1), force_per_side_n=round(per_sentry, 2))


def hold(c):
    # grip a free cylinder of 40 mm diameter and lift it: can 2 kg be held (overload protection on / off)
    m0, d0, drv0 = fresh(pct=60)
    drv0.native.end_of_arm.move_to("stretch_gripper", 60)
    bench.run(m0, d0, drv0, 1.5)
    tl, tr = tips(m0, d0)
    center = (d0.geom_xpos[tl] + d0.geom_xpos[tr]) / 2
    palm = d0.xpos[m0.body(PFX + "link_SG3_gripper_body").id]
    inward = (palm - center) / np.linalg.norm(palm - center)
    center = center + 0.015 * inward           # grip 15 mm from the pad centre towards the palm (gripping a box squarely at the pad centres, the angled pads squeeze it out)
    out = {}
    for kg in (0.5, 1.0, 2.0):
        for sentry in (True, False):
            obj = (f'<body name="obj" pos="{center[0]} {center[1]} {center[2]}"><freejoint name="obj"/>'
                   f'<geom name="obj" type="cylinder" size="0.02 0.05" mass="{kg}" friction="0.6 0.005 0.0001"/></body>'
                   f'<geom name="stand" type="box" size="0.03 0.03 {(center[2] - 0.05) / 2}" pos="{center[0]} {center[1]} {(center[2] - 0.05) / 2}"/>')
            m, d, drv = fresh(obj, pct=60)
            n = drv.native
            n.end_of_arm.get_joint("stretch_gripper").overload_sentry = sentry
            drv.gripper("right", 0.0, None)
            bench.run(m, d, drv, 12.0 if sentry else 2.0)          # with the overload protection on, it has loosened to a fifth within this time
            z0 = d.xpos[m.body("obj").id][2]
            drv.joints("torso", [0.75], None)
            bench.run(m, d, drv, 4.0)
            lift = d.xpos[m.body("obj").id][2] - z0
            out[(kg, sentry)] = lift
    ok = all(out[(kg, False)] > 0.1 for kg in (0.5, 1.0, 2.0))
    c.ok("overload protection off: cylinders of 0.5 / 1 / 2 kg (friction the larger of pad silicone 0.9 and object 0.6) can all be lifted (lift raised 0.15 m, object follows > 0.1 m)", ok,
         "; ".join(f"{kg} kg {'protection on' if s else 'protection off'}: {v * 100:.1f} cm" for (kg, s), v in out.items()))
    c.ok("overload protection on: 0.5 kg can be lifted (sustained grip force about 5 N × 2 × 0.9 > 4.9 N)", out[(0.5, True)] > 0.1, f"{out[(0.5, True)] * 100:.1f} cm")
    REC["hold_cm"] = {f"{kg}kg_sentry_{'on' if s else 'off'}": round(v * 100, 1) for (kg, s), v in out.items()}


def main():
    c = testkit.Check("Stretch 3: gripper")
    aperture(c)
    grip_force(c)
    hold(c)
    os.makedirs(OUT, exist_ok=True)
    json.dump(REC, open(os.path.join(OUT, "gripper.json"), "w"), ensure_ascii=False, indent=1)
    c.done()


if __name__ == "__main__":
    main()
