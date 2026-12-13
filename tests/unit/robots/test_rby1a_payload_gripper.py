"""RB-Y1 rated load at full extension, gripper grip force range, rear swivel casters.

    MUJOCO_GL=egl .venv/bin/python tests/unit/robots/test_rby1a_payload_gripper.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.robots.rby1a import patch
from tests.unit.behaviors.rig import Check
from tests.unit.robots import rig_rby1a

P = rig_rby1a.PREFIX
EXTENDED = dict(right_arm_0=-1.5708, right_arm_1=-0.35, right_arm_2=0.0, right_arm_3=0.0, right_arm_4=0.0, right_arm_5=0.0, right_arm_6=0.0,
                left_arm_0=-1.5708, left_arm_1=0.35, left_arm_2=0.0, left_arm_3=0.0, left_arm_4=0.0, left_arm_5=0.0, left_arm_6=0.0)


def payload_tests(c, kg=3.0):
    """Rated load of 3 kg hung at the tool centre (an external force the controller's gravity compensation does not know about), both
    arms stretched fully forward horizontally, held for 3 s."""
    m, d, drv = rig_rby1a.scene(home=False)
    drv.set_pose(dict(patch.HOME, **EXTENDED))
    rig_rby1a.run(m, d, drv, 0.5)
    sides = ("right", "left")
    p0 = {s: d.site_xpos[drv.site["ee_" + s]].copy() for s in sides}
    reach = np.linalg.norm(p0["right"][:2] - d.xpos[m.body(P + "link_right_arm_0").id][:2])
    tilt0 = np.degrees(np.arccos(d.xmat[drv.base_body][8]))
    sat = 0.0

    def load():
        for s in sides:
            b = m.body(P + f"EE_BODY_{s[0].upper()}").id
            F = np.array([0, 0, -kg * 9.81])
            d.xfrc_applied[b, :3] = F
            d.xfrc_applied[b, 3:] = np.cross(d.site_xpos[drv.site["ee_" + s]] - d.xipos[b], F)
    for _ in range(int(3.0 / m.opt.timestep)):
        load()
        drv.step()
        mujoco.mj_step(m, d)
        sat = max(sat, max(abs(d.qfrc_actuator[drv.vadr[n]]) / patch.JOINTS[n]["effort"] for n in patch.GROUPS["arm_right"] + patch.GROUPS["arm_left"]))
    drop = {s: float(p0[s][2] - d.site_xpos[drv.site["ee_" + s]][2]) for s in sides}
    tilt = np.degrees(np.arccos(d.xmat[drv.base_body][8]))
    tau = {n: round(float(d.qfrc_actuator[drv.vadr[n]]), 1) for n in ("right_arm_0", "right_arm_1", "right_arm_3", "right_arm_5")}
    c.ok(f"both arms fully stretched forward horizontally (shoulder to end effector {reach:.2f} m) with {kg:g} kg each: end effector sinks < 5 mm after 3 s (the PID position loop removes the static error)", max(drop.values()) < 0.005, f"{ {k: round(v * 1000, 1) for k, v in drop.items()} } mm")
    c.ok("all joint torques within the URDF limits (largest fraction < 1)", sat < 0.999, f"largest {sat:.2f}; {tau}")
    c.ok("the robot does not tip (tilt change < 1°)", abs(tilt - tilt0) < 1.0, f"{tilt0:.2f}° → {tilt:.2f}°")
    return sat


def gripper_tests(c):
    arm = dict(right_arm_0=-1.5708, right_arm_1=-0.2, right_arm_2=0.0, right_arm_3=0.0, right_arm_4=0.0, right_arm_5=0.0, right_arm_6=0.0)
    pose = dict(patch.HOME, **arm)
    m, d, drv = rig_rby1a.scene(home=False)
    drv.set_pose(pose)
    sid = drv.site["ee_right"]
    p, Rm = d.site_xpos[sid].copy(), d.site_xmat[sid].reshape(3, 3).copy()
    q = np.zeros(4)
    mujoco.mju_mat2Quat(q, Rm.flatten())
    # gripper speed when opening fully and closing
    r = drv.gripper("right", 0.0, 20)
    vmax = 0.0
    for _ in range(int(1.5 / m.opt.timestep)):
        drv.step()
        mujoco.mj_step(m, d)
        vmax = max(vmax, abs(d.qvel[drv.finger_v["right"]]))
    c.ok("finger speed at most 50 mm/s (URDF; the official gripper drawing says 40 mm/s)", vmax <= patch.FINGER_SPEED * 1.05, f"{vmax * 1000:.1f} mm/s")
    c.ok("closing fully on nothing: opening < 1 mm", drv.state()["grippers"]["right"]["opening_m"] < 0.001)

    def block(width, mass, free, gravcomp=1):
        joint = '<freejoint name="blk_free"/>' if free else '<joint name="blk_slide" type="slide" axis="1 0 0" damping="2"/>'
        return (f'<body name="blk" pos="{p[0]} {p[1]} {p[2]}" quat="{q[0]} {q[1]} {q[2]} {q[3]}" gravcomp="{gravcomp}">{joint}'
                f'<geom name="blkg" type="box" size="{width / 2} 0.02 0.015" mass="{mass}" friction="0.3 0.005 0.0001"/></body>')
    # grip force: grip a 50 mm wide block, measure the normal force on both finger faces
    for F in (5.0, 20.0, 49.0, 80.0):
        m, d, drv = rig_rby1a.scene(extra_world=block(0.05, 0.2, free=False), home=False)
        drv.set_pose(pose)
        rig_rby1a.run(m, d, drv, 0.2)
        r = drv.gripper("right", 0.0, F)
        rig_rby1a.run(m, d, drv, 1.5)
        g = m.geom("blkg").id
        side = {}
        for i in range(d.ncon):
            cc = d.contact[i]
            if g in (cc.geom1, cc.geom2):
                f = np.zeros(6)
                mujoco.mj_contactForce(m, d, i, f)
                b = m.body(m.geom_bodyid[cc.geom2 if cc.geom1 == g else cc.geom1]).name
                side[b] = side.get(b, 0.0) + f[0]
        want = min(F, patch.GRIP_FORCE[1])
        ok = len(side) == 2 and all(abs(v - want) < 0.03 * want for v in side.values())
        c.ok(f"grip force command {F:g} N → {want:g} N on each finger face (±3%)" + (", out of range: clipped" if F > 49 else ""), ok and (r["status"] == "clipped") == (F > 49),
             f"{ {k.replace(P, ''): round(v, 2) for k, v in side.items()} }")
    # gripping a 3 kg block: 49 N holds it, 10 N lets it slip (rubber pads μ 0.9: 2 × 10 × 0.9 = 18 N < 29.4 N)
    for F, should_hold in ((49.0, True), (10.0, False)):
        m, d, drv = rig_rby1a.scene(extra_world=block(0.05, 3.0, free=True), home=False)
        drv.set_pose(pose)
        rig_rby1a.run(m, d, drv, 0.2)
        drv.gripper("right", 0.0, F)
        rig_rby1a.run(m, d, drv, 1.5)
        b = m.body("blk").id
        sid = drv.site["ee_right"]
        z0 = d.xpos[b][2] - d.site_xpos[sid][2]               # block position relative to the gripper (the arm sinking under 3 kg does not count as slipping)
        m.body_gravcomp[b] = 0.0
        rig_rby1a.run(m, d, drv, 1.5)
        fall = z0 - (d.xpos[b][2] - d.site_xpos[sid][2])
        c.ok(f"grip force {F:g} N on a 3 kg block: " + ("holds it (slides < 3 mm in 1.5 s)" if should_hold else "cannot hold it (slips out)"),
             (fall < 0.003) if should_hold else (fall > 0.02), f"slid {fall * 1000:.1f} mm")


def caster_tests(c):
    m, d, drv = rig_rby1a.scene()
    rig_rby1a.run(m, d, drv, 0.3)
    sw = [m.jnt_qposadr[m.joint(P + f"caster_{s}_swivel").id] for s in "lr"]
    drv.base_velocity(0.5, 0, 0, 2.0)
    rig_rby1a.run(m, d, drv, 4.0)
    before = [float(d.qpos[a]) for a in sw]
    # rolling resistance coefficient from the wheel motor output at a constant 0.5 m/s
    drv.base_velocity(0.5, 0, 0, 8.0)
    rig_rby1a.run(m, d, drv, 3.5)
    tq = []
    for _ in range(500):
        drv.step()
        mujoco.mj_step(m, d)
        tq.append(sum(d.actuator_force[a] for a in drv.wheel_act))
    mass = float(m.body_subtreemass[drv.base_body])
    crr = float(np.mean(tq)) / patch.WHEEL_R / (mass * 9.81)
    lo, hi = 0.015, 0.035
    c.ok(f"rolling resistance coefficient of the robot at constant speed within [{lo}, {hi}] (drive wheels + casters)", lo <= crr <= hi, f"{crr:.4f}")
    drv.base_velocity(0.0, 0, 0, 0.0)
    rig_rby1a.run(m, d, drv, 2.0)
    drv.base_velocity(-0.5, 0, 0, 6.0)
    vs = []
    for k in range(int(6.0 / m.opt.timestep)):
        drv.step()
        mujoco.mj_step(m, d)
        if 2.5 < k * m.opt.timestep < 4.5:
            vs.append(drv.state()["base"]["vx"])
    after = [float(d.qpos[a]) for a in sw]
    turned = [abs(np.degrees(np.arctan2(np.sin(a - b), np.cos(a - b)))) for a, b in zip(after, before)]
    c.ok("reversing, both casters swivel about 180° (real swivel casters, not dragged)", all(150 < t <= 180 for t in turned), f"{[round(t) for t in turned]}°")
    c.ok("reversing at 0.5 m/s measured 0.48-0.52", 0.48 <= -np.mean(vs) <= 0.52, f"{-np.mean(vs):.3f} m/s")


def accel_tests(c):
    """Physics of hard acceleration and braking (a minimal regression of tests/unit/robots/rig_rby1a_accel.py, which writes the full table)."""
    from tests.unit.robots import rig_rby1a_accel
    r = rig_rby1a_accel.case("home", "brake", 5.0)
    c.ok("tucked posture, hard braking with a 5 m/s² command: no wheel lift, no slip, no fall (the motors limit it to about 2.4 m/s²)", not r["lifted"] and not r["slipped"] and not r["fell"],
         f"actual {r['achieved_lin_acc_m_s2']} m/s², minimum wheel load {r['min_load_n']}, slip {r['slip_peak_m_s']}")
    r = rig_rby1a_accel.case("home", "accelerate", 1.0)
    c.ok("tucked posture, accelerating at 1 m/s²: no wheel lift, no slip", not r["lifted"] and not r["slipped"], f"slip {r['slip_peak_m_s']} m/s")
    r = rig_rby1a_accel.case("arms_forward_3kg", "brake", 1.0)
    c.ok("both arms forward with 3 kg each, braking at 1 m/s²: no wheel lift, no slip", not r["lifted"] and not r["slipped"], f"minimum caster load {r['min_load_n']['caster_l']} N")


def main():
    c = Check("RB-Y1 rated load, gripper, casters")
    payload_tests(c)
    gripper_tests(c)
    caster_tests(c)
    accel_tests(c)
    c.done()


if __name__ == "__main__":
    main()
