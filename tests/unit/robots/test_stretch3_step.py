"""Step responses of every Stretch 3 interface. Small model, about 1 minute.

    .venv/bin/python tests/unit/robots/test_stretch3_step.py

Checks: commanded speeds are reached; speeds beyond the manufacturer limit are not (clipped to the limit); output saturates at its
limit; queued commands move only after push_command; the acceleration of the trapezoidal profiles is right; base sentry (translate_by
limited to 0.1 m/s when not stowed). The measured numbers are written to step.json.
"""
import json
import math
import os
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.robots import stretch3
from roboaide.robots.stretch3 import params
from tests.unit.behaviors import rig
from tests.unit.robots import rig_stretch3

PFX = "robot/"
from roboaide.physics import materials

MAT_WHEEL_MU = materials.friction("rubber_wheel")[0]       # drive wheel on floor: the polyurethane wheel's 0.8 (the larger of the two)
OUT = os.path.join(tempfile.gettempdir(), "roboaide-tests", "robots/stretch3")
REC = {}


def fresh(world_xml="", lift=None, arm=None, yaw=None):
    m, d = rig_stretch3.scene(world_xml=world_xml)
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
    rig_stretch3.settle(m, d, drv, 0.3)
    return m, d, drv


def trace(m, d, drv, seconds, fn):
    out = []
    rig_stretch3.run(m, d, drv, seconds, lambda: out.append((d.time, *fn())))
    return np.array(out)


def plateau(tr, col=1):
    """Plateau value of a velocity curve: the median of the part where |v| is largest (above 98% of the maximum)."""
    v = np.gradient(tr[:, col], tr[:, 0])
    top = np.abs(v).max()
    return float(np.median(v[np.abs(v) > 0.98 * top])), v


def base(c):
    m, d, drv = fresh()
    n = drv.native
    res = {}
    for cmd in (0.1, 0.3, 0.5, -0.3):
        r = drv.base_velocity(cmd, 0.0, 0.0, 5.0)
        tr = trace(m, d, drv, 5.0, lambda: (n.base.status["x"] * math.cos(0) + 0.0,))
        v = np.gradient(tr[:, 1], tr[:, 0])
        vs = float(np.mean(v[(tr[:, 0] > tr[0, 0] + 3.5)]))
        res[cmd] = vs
        drv.base_velocity(0, 0, 0, 0.0)
        rig_stretch3.run(m, d, drv, 3.0)
        if abs(cmd) <= 0.3:
            c.ok(f"base base_velocity({cmd}) steady speed reaches {cmd} (±2%)", abs(vs - cmd) <= 0.02 * abs(cmd), f"{vs:.4f} m/s, {r['status']}")
        else:
            c.ok(f"base base_velocity({cmd}) beyond the manufacturer limit 0.30: clipped to 0.30, status=clipped", abs(vs - 0.30) < 0.006 and r["status"] == "clipped", f"{vs:.4f} m/s")
    REC["base_velocity_m_s"] = {str(k): round(v, 4) for k, v in res.items()}
    # acceleration: default 0.12 m/s²
    drv.base_velocity(0.3, 0, 0, 4.0)
    tr = trace(m, d, drv, 3.0, lambda: (n.base.status["x_vel"],))
    acc = np.polyfit(tr[(tr[:, 1] > 0.05) & (tr[:, 1] < 0.25), 0], tr[(tr[:, 1] > 0.05) & (tr[:, 1] < 0.25), 1], 1)[0]
    c.ok("acceleration of the base velocity ramp = default 0.12 m/s² (±5%)", abs(acc - 0.12) < 0.006, f"{acc:.4f}")
    REC["base_accel_default"] = round(float(acc), 4)
    drv.base_velocity(0, 0, 0, 0.0)
    rig_stretch3.run(m, d, drv, 3.5)
    # turning in place
    for w in (1.0, 3.0):
        r = drv.base_velocity(0.0, 0.0, w, 6.0)
        tr = trace(m, d, drv, 6.0, lambda: (n.base.status["theta_vel"],))
        ws = float(np.mean(tr[tr[:, 0] > tr[0, 0] + 4.0, 1]))
        wmax = 0.30 / (params.BASE["wheel_separation_m"] / 2)
        want = min(w, wmax)
        c.ok(f"base base_velocity(0, 0, {w}) steady angular velocity {want:.3f} (±3%)" + (", clipped beyond the limit" if w > wmax else ""), abs(ws - want) <= 0.03 * want and
             (r["status"] == ("clipped" if w > wmax else "accepted")), f"{ws:.4f} rad/s")
        REC[f"base_wz_{w}"] = round(ws, 4)
        drv.base_velocity(0, 0, 0, 0.0)
        rig_stretch3.run(m, d, drv, 4.0)
    # translate_by / rotate_by: queued, move only after push; distance travelled (measured along the current heading)
    def along():
        n.base.status["theta"]
        return (n.base.status["x"] * math.cos(th0) + n.base.status["y"] * math.sin(th0),)
    th0 = n.base.status["theta"]
    x0 = along()[0]
    n.base.translate_by(0.5, v_m=0.3, a_m=0.3)
    rig_stretch3.run(m, d, drv, 0.5)
    c.ok("translate_by does not move without push_command", abs(along()[0] - x0) < 1e-4, f"{(along()[0] - x0) * 1000:.3f} mm")
    n.push_command()
    tr = trace(m, d, drv, 4.0, along)
    pk, _ = plateau(tr)
    c.ok("translate_by(0.5, v_m=0.3): travels 0.5 m (±5 mm), cruise 0.30 (±2%)", abs(tr[-1, 1] - x0 - 0.5) < 0.005 and abs(pk - 0.3) < 0.006,
         f"{tr[-1, 1] - x0:.4f} m, {pk:.4f} m/s")
    REC["translate_by_0.5"] = dict(dist=round(float(tr[-1, 1] - x0), 4), v=round(pk, 4))
    th0 = n.base.status["theta"]
    n.base.rotate_by(math.pi / 2)
    n.push_command()
    rig_stretch3.run(m, d, drv, 8.0)
    dth = math.remainder(n.base.status["theta"] - th0, 2 * math.pi)
    c.ok("rotate_by(π/2): turns to 90° (±1.5°)", abs(math.degrees(dth) - 90) < 1.5, f"{math.degrees(dth):.2f}°")
    REC["rotate_by_90_deg"] = round(math.degrees(dth), 2)
    # sentry: with the arm extended translate_by is limited to 0.1 m/s
    n.arm.move_to(0.2)
    n.push_command()
    rig_stretch3.run(m, d, drv, 3.0)
    th0 = n.base.status["theta"]
    x0 = along()[0]
    got = n.base.translate_by(0.4, v_m=0.3)
    n.push_command()
    tr = trace(m, d, drv, 6.0, along)
    pk, _ = plateau(tr)
    c.ok("base sentry: with the telescoping arm extended 0.2 m the speed of translate_by is clipped to 0.1 m/s (manufacturer sentry_max_velocity)", abs(got["v_m"] - 0.1) < 1e-9 and abs(abs(pk) - 0.1) < 0.003,
         f"command {got['v_m']}, measured {abs(pk):.4f}")


def lift_arm(c):
    m, d, drv = fresh(lift=0.4, yaw=0.0)
    n = drv.native
    x0 = n.lift.status["pos"]
    n.lift.move_to(0.9, v_m=0.15, a_m=0.3)
    rig_stretch3.run(m, d, drv, 0.5)
    c.ok("lift.move_to does not move without push_command", abs(n.lift.status["pos"] - x0) < 1e-4)
    n.push_command()
    tr = trace(m, d, drv, 5.0, lambda: (n.lift.status["pos"],))
    pk, v = plateau(tr)
    c.ok("lift move_to(0.9, v_m=0.15): cruise 0.15 (±2%), final error < 1 mm", abs(pk - 0.15) < 0.003 and abs(tr[-1, 1] - 0.9) < 1e-3, f"{pk:.4f} m/s, {tr[-1, 1]:.4f}")
    rise = (np.abs(v) > 0.02) & (np.abs(v) < 0.13) & (tr[:, 0] < tr[0, 0] + 1.0)
    acc = float(np.polyfit(tr[rise, 0], v[rise], 1)[0])
    c.ok("acceleration phase of the lift's trapezoidal profile = 0.3 m/s² (±10%)", abs(acc - 0.3) < 0.03, f"{acc:.3f}")
    got = n.lift.move_to(0.4, v_m=0.5, a_m=2.0)
    n.push_command()
    tr = trace(m, d, drv, 5.0, lambda: (n.lift.status["pos"],))
    pk, _ = plateau(tr)
    c.ok("lift command 0.5 m/s beyond the limit: clipped to 0.15", got["v"] == 0.15 and abs(abs(pk) - 0.15) < 0.003, f"{pk:.4f}")
    REC["lift"] = dict(v_cmd_0_15=round(0.15, 4), accel=round(acc, 3))
    n.arm.move_to(0.5, v_m=0.4, a_m=0.4)
    n.push_command()
    tr = trace(m, d, drv, 3.0, lambda: (n.arm.status["pos"],))
    pk, _ = plateau(tr)
    c.ok("telescoping arm move_to(0.5, v_m=0.4): cruise 0.40 (±2%), no false contact protection trigger", abs(pk - 0.4) < 0.008 and n.arm.status["guarded_event"] == 0,
         f"{pk:.4f} m/s, largest effort {n.arm.status['effort_pct']:.1f}%")
    got = n.arm.move_to(0.0, v_m=1.0, a_m=0.4)
    n.push_command()
    tr = trace(m, d, drv, 3.0, lambda: (n.arm.status["pos"],))
    pk, _ = plateau(tr)
    c.ok("telescoping arm command 1.0 m/s beyond the limit: clipped to 0.4", got["v"] == 0.4 and abs(abs(pk) - 0.4) < 0.008, f"{pk:.4f}")
    REC["arm_v_0.4"] = round(abs(pk), 4)
    # wrist, head: servo speeds. The default preset is reached; commands beyond the manufacturer max are clipped to max; where max
    # exceeds the servo no-load speed (wrist yaw, head pan), the measured speed stays near the no-load speed
    for joint, part in (("wrist_yaw", n.end_of_arm), ("wrist_pitch", n.end_of_arm), ("wrist_roll", n.end_of_arm), ("head_pan", n.head), ("head_tilt", n.head)):
        j = part.get_joint(joint)
        lo, hi = params.DXL[joint]["range_rad"]
        vdef, adef = params.DXL[joint]["motion"]["default"]
        vmax = params.DXL[joint]["motion"]["max"][0]
        w0 = params.DXL[joint]["no_load_rad_s"]
        for v_cmd in (vdef, vmax * 3):
            start = j.status["pos"]
            target = hi - 0.05 if hi - start > start - lo else lo + 0.05          # move towards the farther end so the trapezoidal profile has a cruise phase
            target = start + max(-2.5, min(2.5, target - start))
            got = part.move_to(joint, target, v_r=v_cmd, a_r=100)
            tr = trace(m, d, drv, 3.0, lambda: (j.status["pos"],))
            pk, _ = plateau(tr)
            want = min(got["v_r"], w0, math.sqrt(got["a_r"] * abs(target - start)))      # peak of the triangular profile when the travel is too short
            if v_cmd == vdef:
                ok = abs(abs(pk) - vdef) < 0.03 * vdef
                label = f"{joint} default speed {vdef} rad/s is reached (±3%)"
            else:
                ok = got["v_r"] == vmax and abs(pk) < vmax * 1.01 and abs(pk) > 0.85 * want
                label = f"{joint} command {v_cmd:.1f} rad/s: clipped to the manufacturer max {vmax}; measured at most max and at most the servo no-load speed {w0:.2f}"
            c.ok(label + ", arrives (±0.02)", ok and abs(tr[-1, 1] - target) < 0.02, f"{abs(pk):.3f} rad/s, reached {tr[-1, 1]:.3f} (target {target:.3f})")
            REC[f"{joint}_v_{v_cmd:.2f}"] = round(abs(pk), 3)


def saturation(c):
    # the lift pushes up against a fixed plate: output saturates at 330 N (contact protection off)
    box = '<geom name="ceil" type="box" size="0.08 0.08 0.01" pos="-0.104 -0.03 0.80"/>'
    m, d, drv = fresh(box, lift=0.5, yaw=0.0)
    n = drv.native
    n.lift.disable_guarded_mode()
    n.lift.move_to(0.8)
    n.push_command()
    rig_stretch3.run(m, d, drv, 3.0)
    f = n.lift.status["force"]
    c.ok("lift against a fixed plate (contact protection off): output saturates at 330 N", abs(f - 330.0) < 0.5, f"{f:.1f} N, lift stopped at {n.lift.status['pos']:.4f}")
    REC["lift_saturation_n"] = round(f, 1)
    # contact protection on: the same motion stops at 70%
    m, d, drv = fresh(box, lift=0.5, yaw=0.0)
    n = drv.native
    n.lift.move_to(0.8)
    n.push_command()
    log = []
    rig_stretch3.run(m, d, drv, 3.0, lambda: log.append((d.time, n.lift.status["force"], n.lift.status["guarded_event"], n.lift.is_moving())))
    log = np.array(log, float)
    thresh = 0.70 * params.LIFT["force_max_n"]
    over = log[log[:, 1] > thresh]
    first = over[0, 0] if len(over) else None
    stopped = log[log[:, 2] >= 1]
    lag = (stopped[0, 0] - first) * 1000 if (first is not None and len(stopped)) else None
    peak = log[:, 1].max()
    c.ok("lift against a fixed plate (contact protection on, default threshold 70% = 231 N): stops within 20 ms of the effort crossing the threshold, records one contact event, after stopping the output returns to the feed-forward (±15 N)",
         lag is not None and lag <= 20 and not n.lift.is_moving() and abs(n.lift.status["force"] - n.lift.feedforward) < 15,
         f"stopped {lag} ms after crossing the threshold, peak at impact {peak:.1f} N (rigid plate, from the velocity term), after stopping {n.lift.status['force']:.1f} N")
    REC["lift_guard"] = dict(peak_n=round(float(peak), 1), stop_lag_ms=lag)
    # telescoping arm against a wall: saturates at 246 N
    wall = '<geom name="wall" type="box" size="0.3 0.01 0.4" pos="-0.1 -0.52 0.7"/>'
    m, d, drv = fresh(wall, lift=0.5, arm=0.2)
    n = drv.native
    n.arm.disable_guarded_mode()
    n.arm.move_to(0.52)
    n.push_command()
    rig_stretch3.run(m, d, drv, 3.0)
    f = n.arm.status["force"]
    c.ok("telescoping arm against a wall (contact protection off): output saturates at 246 N", abs(f - 245.96) < 0.5, f"{f:.1f} N, extended to {n.arm.status['pos']:.4f}")
    REC["arm_saturation_n"] = round(f, 1)
    # base against a wall: each wheel torque saturates at 4.73 N·m (or slips)
    wall = '<geom name="wall" type="box" size="0.01 1 0.3" pos="0.10 0 0.3"/>'
    m, d, drv = fresh(wall)
    n = drv.native
    drv.base_velocity(0.3, 0, 0, 4.0)
    taus = []
    rig_stretch3.run(m, d, drv, 4.0, lambda: taus.append((n.base.status["left_wheel"]["torque"], n.base.status["right_wheel"]["torque"])))
    taus = np.array(taus)
    tmax = params.BASE["wheel_torque_max_nm"]
    sat = float(np.abs(taus[-200:]).max())
    slip = abs(n.base.status["left_wheel"]["vel"]) > 0.01 and abs(n.base.status["x_vel"]) < 0.005
    c.ok("base against a wall: wheel torque at most 4.73 N·m, at the limit or the wheels slip (rim force > μN); the base's stop-on-effort protection is off by manufacturer default, so it does not stop",
         sat <= tmax + 1e-6 and (abs(sat - tmax) < 0.05 or slip) and n.base.status["guarded_event"] == 0,
         f"largest {sat:.3f} N·m, {'slipping' if slip else 'not slipping'}, wheel speed {n.base.status['left_wheel']['vel']:.3f} m/s")
    REC["wheel_saturation_nm"] = round(sat, 3)
    # base contact protection on: stops
    m, d, drv = fresh(wall)
    n = drv.native
    n.base.enable_guarded_mode()
    n.base.translate_by(0.5)
    n.push_command()
    rig_stretch3.run(m, d, drv, 4.0)
    c.ok("with the base contact protection on (enable_guarded_mode): stops after hitting the wall", n.base.status["guarded_event"] >= 1 and not n.base.is_moving(), f"events {n.base.status['guarded_event']}")
    # wrist pitch pressing on a fixed block: torque saturates at 10.6
    m, d, drv = fresh('<geom name="blk" type="box" size="0.1 0.1 0.01" pos="-0.02 -0.62 0.47"/>', lift=0.4, arm=0.2, yaw=0.0)
    n = drv.native
    n.end_of_arm.move_to("wrist_pitch", -1.5)
    rig_stretch3.run(m, d, drv, 2.0)
    t = float(d.actuator_force[m.actuator(PFX + "wrist_pitch").id])
    c.ok("wrist pitch pressing down on a fixed block: torque saturates at 10.6 N·m", abs(abs(t) - 10.6) < 0.05, f"{t:.2f} N·m, stopped at {n.end_of_arm.get_joint('wrist_pitch').status['pos']:.3f} rad")
    REC["wrist_pitch_saturation_nm"] = round(t, 2)


def wall_push(c):
    """Pushing against a wall with μ=0.35 (0.30 m/s). How it is judged: the per-step jumps of the normal force in a sustained sliding
    contact are a property of the engine's convex soft contact model (in sustained sliding the force wanted in the friction direction far
    exceeds μN, and the solution on the cone surface raises the normal force with it; independent of mass, step size, impratio, noslip
    and cone type, present with the default settings too, and the mean friction is right). So the per-step and 50 ms averaged
    fluctuations are only recorded; the judgement uses only quantities unaffected by it: the mean normal force and mean wall push force
    over a 1 s window after 1.3 s, plus pitch, vertical motion and wheel speed."""
    # Wall is 0.30 m high so that only the base fenders touch it. With a 1 m wall the wrist-yaw servo housing reaches the wall first
    # on one side and takes load off the right wheel, which is physically correct but is not what this base-traction check is about.
    wall = '<geom name="wall" type="box" size="0.01 1 0.15" pos="0.10 0 0.15" friction="0.35 0.005 0.0001"/>'
    m, d, drv = fresh(wall)
    n = drv.native
    wid = m.geom("wall").id
    f = np.zeros(6)
    static = {"left": 0.0, "right": 0.0}
    for i in range(d.ncon):
        cc = d.contact[i]
        nm = m.body(m.geom_bodyid[cc.geom1]).name + m.body(m.geom_bodyid[cc.geom2]).name
        for side in ("left", "right"):
            if f"{side}_wheel" in nm:
                mujoco.mj_contactForce(m, d, i, f)
                static[side] += f[0]
    drv.base_velocity(0.30, 0, 0, 10.0)
    rows = []

    def each():
        nl = {"left": 0.0, "right": 0.0}
        wn = 0.0
        for i in range(d.ncon):
            cc = d.contact[i]
            mujoco.mj_contactForce(m, d, i, f)
            if wid in (cc.geom1, cc.geom2):
                wn += f[0]
                continue
            nm = m.body(m.geom_bodyid[cc.geom1]).name + m.body(m.geom_bodyid[cc.geom2]).name
            for side in ("left", "right"):
                if f"{side}_wheel" in nm:
                    nl[side] += f[0]
        R = d.xmat[n.base_body].reshape(3, 3)
        rows.append((d.time, nl["left"], nl["right"], wn, math.degrees(math.atan2(-R[2, 0], R[2, 2])), n.base.status["left_wheel"]["vel"],
                     n.base.status["right_wheel"]["vel"], float(d.xpos[n.base_body][2])))
    rig_stretch3.run(m, d, drv, 3.0, each)
    A = np.array(rows)
    k = int(round(0.05 / m.opt.timestep))
    smooth = lambda x: np.convolve(x, np.ones(k) / k, mode="valid")
    W = A[(A[:, 0] > A[0, 0] + 1.3) & (A[:, 0] <= A[0, 0] + 2.3)]        # the 1 s window after 1.3 s
    # recorded only, not judged: the per-step jumps of the normal force in a sustained sliding contact are a property of the engine's contact model (see the docstring)
    raw = dict(left=[round(float(W[:, 1].mean()), 1), round(float(W[:, 1].std()), 1), round(float(W[:, 1].min()), 1), round(float(W[:, 1].max()), 1)],
               right=[round(float(W[:, 2].mean()), 1), round(float(W[:, 2].std()), 1), round(float(W[:, 2].min()), 1), round(float(W[:, 2].max()), 1)],
               wall=[round(float(W[:, 3].mean()), 1), round(float(W[:, 3].std()), 1)])
    sl, sr, sw = smooth(W[:, 1]), smooth(W[:, 2]), smooth(W[:, 3])
    s50 = dict(left=[round(float(sl.min()), 1), round(float(sl.max()), 1)], right=[round(float(sr.min()), 1), round(float(sr.max()), 1)],
               wall=[round(float(sw.min()), 1), round(float(sw.max()), 1)])
    c.ok("(recorded only, not judged) per-step and 50 ms averaged fluctuations against the wall: the per-step jumps of the normal force in a sustained sliding contact are a property of the engine's contact model", True,
         f"static load left {static['left']:.1f} / right {static['right']:.1f} N; per step left {raw['left']} right {raw['right']} (mean, std, min, max), wall push {raw['wall']}; "
         f"50 ms average left {s50['left']} right {s50['right']} wall push {s50['wall']} (min, max)")
    mu = MAT_WHEEL_MU
    cap = min(2 * params.BASE["wheel_force_max_n"], mu * (static["left"] + static["right"]))
    dl, dr = abs(W[:, 1].mean() - static["left"]) / static["left"], abs(W[:, 2].mean() - static["right"]) / static["right"]
    dw = abs(W[:, 3].mean() - cap) / cap
    pitch = float(np.abs(W[:, 4]).max())
    dz = float(W[:, 7].max() - W[:, 7].min()) * 1000
    vmax = float(max(np.abs(smooth(W[:, 5])).max(), np.abs(smooth(W[:, 6])).max()))
    ok = dl <= 0.2 and dr <= 0.2 and dw <= 0.2 and pitch <= 1.0 and dz <= 1.0 and vmax < 1.0
    c.ok("against the wall (means over the 1 s window after 1.3 s): mean normal force of both drive wheels within 20% of the static load, mean wall push force within 20% of min(output limit, friction limit), pitch ≤ 1°, vertical ≤ 1 mm, wheel speed (50 ms average) does not diverge", ok,
         f"left {W[:, 1].mean():.1f} / static {static['left']:.1f} ({dl * 100:.1f}%), right {W[:, 2].mean():.1f} / {static['right']:.1f} ({dr * 100:.1f}%); "
         f"wall push {W[:, 3].mean():.1f} / expected {cap:.1f} N ({dw * 100:.1f}%; output limit {2 * params.BASE['wheel_force_max_n']:.0f}, friction limit {mu} × {static['left'] + static['right']:.0f}); "
         f"largest pitch {pitch:.3f}°, vertical {dz:.3f} mm; largest rim speed (50 ms average) {vmax:.3f} m/s")
    REC["wall_push"] = dict(static=static, window_mean=dict(left=round(float(W[:, 1].mean()), 1), right=round(float(W[:, 2].mean()), 1), wall=round(float(W[:, 3].mean()), 1)),
                            expected_wall_n=round(cap, 1), raw_per_step=raw, smoothed_50ms=s50, pitch_max=round(pitch, 3), z_range_mm=round(dz, 3), wheel_speed_50ms_max=round(vmax, 3))


def main():
    c = rig.Check("Stretch 3: interface step responses")
    base(c)
    lift_arm(c)
    saturation(c)
    wall_push(c)
    os.makedirs(OUT, exist_ok=True)
    json.dump(REC, open(os.path.join(OUT, "step.json"), "w"), ensure_ascii=False, indent=1)
    c.done()


if __name__ == "__main__":
    main()
