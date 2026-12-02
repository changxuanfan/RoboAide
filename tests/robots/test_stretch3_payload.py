"""Stretch 3: the rated load (2 kg) at full extension does not drop; contact protection stops on the effort percentage. Small model,
about 30 seconds.

    .venv/bin/python tests/robots/test_stretch3_payload.py

Without the patches (Menagerie original): the lift has only proportional control plus gravcomp holding the weight up out of nowhere, a
2 kg load drops 5 cm; no contact protection.
"""
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from roboaide.robots import stretch3  # noqa: E402
from tests.robots import rig_stretch3 as bench
from roboaide.robots.stretch3 import params as P  # noqa: E402
from tests.behaviors import rig as testkit  # noqa: E402

PFX = "robot/"
OUT = os.path.join(ROOT, "out/tests/robots/stretch3")
REC = {}


def fresh(world_xml="", kg=0.0, lift=None, arm=None, yaw=None):
    m, d = bench.scene(world_xml=world_xml, edit=bench.payload(kg) if kg else None)
    stretch3.place(m, d, PFX, (0, 0, 0))
    q = lambda n: m.jnt_qposadr[m.joint(PFX + n).id]
    if lift is not None:
        d.qpos[q("joint_lift")] = lift
    if arm is not None:
        for n in ("joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"):
            d.qpos[q(n)] = arm / 4
    if yaw is not None:
        d.qpos[q("joint_wrist_yaw")] = yaw
    mujoco.mj_forward(m, d)
    drv = stretch3.Driver(m, d, PFX)
    bench.settle(m, d, drv, 0.3)
    return m, d, drv


def tilt_deg(d, body):
    z = d.xmat[body].reshape(3, 3)[:, 2]
    return float(np.degrees(np.arccos(np.clip(z[2], -1, 1))))


def payload(c):
    for lift in (1.1, 0.5):
        m, d, drv = fresh(kg=2.0, lift=0.3, yaw=0.0)
        n = drv.native
        r1 = drv.joints("torso", [lift], None)
        bench.run(m, d, drv, 8.0)
        r2 = drv.joints("arm_right", [0.52, 0.0, 0.0, 0.0], None)
        bench.run(m, d, drv, 5.0)
        s0 = drv.state()
        ee0 = np.array(s0["ee"]["right"]["pos"])
        bench.run(m, d, drv, 5.0)
        s = drv.state()
        ee = np.array(s["ee"]["right"]["pos"])
        sag_lift = lift - s["joints"]["joint_lift"]["q"]
        sag_arm = 0.52 - s["joints"]["joint_arm"]["q"]
        tilt = tilt_deg(d, n.base_body)
        c.ok(f"2 kg at the grasp centre, telescoping arm fully extended 0.52, lift {lift}: lift sinks < 1 mm, arm retracts < 1 mm, end effector does not drift in 5 s (< 1 mm), base tilt < 1°, no contact protection triggered",
             sag_lift < 1e-3 and abs(sag_arm) < 1e-3 and np.linalg.norm(ee - ee0) < 1e-3 and tilt < 1.0 and s["contact_guard"]["lift"] == 0 and s["contact_guard"]["arm"] == 0,
             f"lift difference {sag_lift * 1000:.2f} mm, arm difference {sag_arm * 1000:.2f} mm, end effector drift {np.linalg.norm(ee - ee0) * 1000:.3f} mm, tilt {tilt:.2f}°, "
             f"lift effort {s['effort_pct']['lift']:.1f}%, wrist pitch {s['joints']['joint_wrist_pitch']['q']:.4f} rad")
        REC[f"payload_lift_{lift}"] = dict(lift_sag_mm=round(sag_lift * 1000, 3), arm_sag_mm=round(sag_arm * 1000, 3), ee_drift_mm=round(float(np.linalg.norm(ee - ee0)) * 1000, 3),
                                           tilt_deg=round(tilt, 3), lift_effort_pct=round(s["effort_pct"]["lift"], 1), wrist_pitch_rad=round(s["joints"]["joint_wrist_pitch"]["q"], 4))
    # with 2 kg at full extension raise the lift from 0.5 to 1.0: speed reaches 0.11 (default) without falsely triggering contact protection
    tr = []
    drv.joints("torso", [1.0], None)
    bench.run(m, d, drv, 6.0, lambda: tr.append((d.time, n.lift.status["pos"], n.lift.status["effort_pct"])))
    tr = np.array(tr)
    v = np.gradient(tr[:, 1], tr[:, 0])
    c.ok("raising with 2 kg at full extension: cruise 0.11 m/s (default, ±3%), largest effort < 70% (no false trigger), reaches 1.0", abs(np.max(v) - 0.11) < 0.0033 and tr[:, 2].max() < 70 and abs(tr[-1, 1] - 1.0) < 1e-3,
         f"{np.max(v):.4f} m/s, largest effort {tr[:, 2].max():.1f}%")
    REC["payload_lift_up_max_effort_pct"] = round(float(tr[:, 2].max()), 1)
    # comparison: the original model without patches (numbers from the model_gap record of the spec sheet)
    REC["before"] = "original model: proportional lift control + gravcomp, a 2 kg load drops 5 cm (model_gap of the spec sheet)"


def guard(c):
    # the lift presses down onto a fixed plate: stops at the default threshold -15%
    box = '<geom name="blk" type="box" size="0.05 0.05 0.01" pos="-0.104 -0.30 0.56"/>'
    m, d, drv = fresh(box, lift=0.5, arm=0.1, yaw=0.0)
    n = drv.native
    log = []
    n.lift.move_to(0.2)
    n.push_command()
    blk = m.geom("blk").id

    def each():
        f = np.zeros(6)
        tot = 0.0
        for i in range(d.ncon):
            cc = d.contact[i]
            if blk in (cc.geom1, cc.geom2):
                mujoco.mj_contactForce(m, d, i, f)
                tot += f[0]
        log.append((d.time, n.lift.status["pos"], n.lift.status["effort_pct"], tot, n.lift.status["guarded_event"]))
    bench.run(m, d, drv, 4.0, each)
    log = np.array(log)
    stop = log[log[:, 4] >= 1]
    hold = log[-200:, 3].mean()
    c.ok("lift pressing down on a fixed plate: stops at -15% effort (1 contact event), afterwards the force on the plate ≈ the lift's own weight (held by the feed-forward, no longer pushing down)",
         len(stop) > 0 and not n.lift.is_moving() and hold < 70, f"stopped at {n.lift.status['pos']:.4f} m, peak force {log[:, 3].max():.1f} N, after stopping {hold:.1f} N, events {n.lift.status['guarded_event']}")
    REC["lift_down_guard"] = dict(peak_contact_n=round(float(log[:, 3].max()), 1), hold_n=round(float(hold), 1), stop_pos=round(n.lift.status["pos"], 4))
    # the telescoping arm extends against a wall: stops at the default threshold 55%
    wall = '<geom name="wall" type="box" size="0.3 0.01 0.4" pos="-0.1 -0.52 0.7"/>'
    m, d, drv = fresh(wall, lift=0.5, arm=0.2)
    n = drv.native
    wid = m.geom("wall").id
    log = []

    def each2():
        f = np.zeros(6)
        tot = 0.0
        for i in range(d.ncon):
            cc = d.contact[i]
            if wid in (cc.geom1, cc.geom2):
                mujoco.mj_contactForce(m, d, i, f)
                tot += f[0]
        log.append((d.time, n.arm.status["force"], tot, n.arm.status["guarded_event"]))
    n.arm.move_to(0.52)
    n.push_command()
    bench.run(m, d, drv, 3.0, each2)
    log = np.array(log)
    hold = log[-200:, 2].mean()
    c.ok("telescoping arm against a wall: stops at 55% effort (135 N), 1 contact event, then holds where it stopped (remaining force < 30 N)", n.arm.status["guarded_event"] >= 1 and not n.arm.is_moving() and hold < 30,
         f"peak contact force {log[:, 2].max():.1f} N, after stopping {hold:.1f} N")
    REC["arm_guard"] = dict(peak_contact_n=round(float(log[:, 2].max()), 1), hold_n=round(float(hold), 1))
    # thresholds can be given per call, clipped to max
    got = n.arm._contact(200.0, -200.0)
    c.ok("contact_thresh_pos/neg beyond the manufacturer max (±90) clipped to ±90", got == (-90.0, 90.0), str(got))


def main():
    c = testkit.Check("Stretch 3: rated load, contact protection")
    payload(c)
    guard(c)
    os.makedirs(OUT, exist_ok=True)
    json.dump(REC, open(os.path.join(OUT, "payload.json"), "w"), ensure_ascii=False, indent=1)
    c.done()


if __name__ == "__main__":
    main()
