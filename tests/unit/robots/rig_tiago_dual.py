"""Speed deviation of omnidirectional driving of the whole robot: 8 directions × 3 speeds + turning in place, a new robot for every
case (tucked posture, level floor, room engine settings), the mean over 3 s once at speed. Writes the results as base_sweep.json.

    .venv/bin/python -m tests.unit.robots.rig_tiago_dual
"""
import json
import math
import os
import tempfile

import mujoco
import numpy as np

from roboaide.robots.tiago_dual import WHEELS, Driver, scene


def case(cmd, limit=1.5, run=6.0, settle=3.0):
    m, d = scene()
    dr = Driver(m, d, prefix="robot/")
    dr.home()
    dr.run(0.5)
    dr.base_ctrl.set_parameters(max_linear=limit)
    r = dr.base_velocity(*cmd, run)
    a = r["applied"]
    want = np.array([a["vx"], a["vy"], a["wz"]])
    vs, odo, z, ramp = [], [], [], []
    t0 = d.time

    def rec():
        ramp.append((d.time - t0, *d.qvel[dr.free_v:dr.free_v + 2] @ np.eye(2)))
        if d.time > t0 + settle:
            s = dr.state()["base"]
            vs.append(s["vel"])
            odo.append(s["odom_vel"])
            z.append(s["pos"][2])
    dr.run(run, after=rec)
    got = np.mean(vs, axis=0)
    lin = float(np.linalg.norm(want[:2]))
    # mean acceleration of each axis in the acceleration phase (the official acceleration limits are per axis): line fit of this axis's speed against time between 20% and 80% of the target
    ts = np.array(ramp)
    slopes = []
    yaw = float(np.arctan2(d.xmat[dr.base_body][3], d.xmat[dr.base_body][0]))
    vb = ts[:, 1:3] @ np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])     # world -> body (the heading hardly changes during this time)
    for k in range(2):
        if abs(want[k]) > 0.1:
            frac = vb[:, k] / want[k]
            i80 = int(np.argmax(frac >= 0.8))
            seg = np.flatnonzero(frac[:i80 + 1] >= 0.2)
            if len(seg) > 2:
                slopes.append(abs(float(np.polyfit(ts[seg, 0], vb[seg, k], 1)[0])))
    return dict(cmd=[round(x, 4) for x in cmd], status=r["status"], applied=want.round(4).tolist(), got=got.round(4).tolist(),
                odom=np.mean(odo, axis=0).round(4).tolist(),
                speed_err_pct=round(float((np.linalg.norm(got[:2]) - lin) / lin * 100), 2) if lin > 0 else None,
                heading_err_deg=round(float(math.degrees(math.atan2(got[1], got[0]) - math.atan2(want[1], want[0]))), 2) if lin > 0 else None,
                yaw_rate_err=round(float(got[2] - want[2]), 4),
                vec_err_pct=round(float(np.linalg.norm(got - want) / max(np.linalg.norm(want), 1e-9) * 100), 2),
                ramp_accel=round(max(slopes), 3) if slopes else None,
                bounce_mm=round(float(np.ptp(z)) * 1000, 2))


def wheel_loads(m, d):
    """Normal forces of the four wheels (rollers) on the floor, N."""
    buf = np.zeros(6)
    out = {}
    for i in range(d.ncon):
        c = d.contact[i]
        mujoco.mj_contactForce(m, d, i, buf)
        for g in (c.geom1, c.geom2):
            name = m.body(m.body_parentid[m.geom_bodyid[g]]).name
            if "wheel_" in name and name.endswith("_link"):
                key = name.split("wheel_")[1][:-5]
                out[key] = out.get(key, 0.0) + float(buf[0])
    return {k: round(v, 1) for k, v in sorted(out.items())}


def static_loads():
    m, d = scene()
    dr = Driver(m, d, prefix="robot/")
    dr.home()
    dr.run(2.0)
    b = dr.base_body
    loads = wheel_loads(m, d)
    front = loads.get("front_left", 0) + loads.get("front_right", 0)
    rear = loads.get("rear_left", 0) + loads.get("rear_right", 0)
    sus = {w: round(float(d.qpos[m.jnt_qposadr[m.joint(f"robot/suspension_{w}_joint").id]]) * 1000, 2) for w in WHEELS}
    return dict(loads_n=loads, front_minus_rear_n=round(front - rear, 1), front_share=round(front / (front + rear), 3),
                com_in_base_m=np.round((d.subtree_com[b] - d.xpos[b]) @ d.xmat[b].reshape(3, 3), 4).tolist(), suspension_mm=sus)


def stop_pitch(v0=1.5, mode="controller"):
    """Maximum base pitch when stopping from v0. controller: zero velocity commanded, the controller decelerates at 1.0 m/s²; brake: the
    four wheel speed commands set straight to 0 (motors braking with full force, 6 N·m); estop: emergency stop (motors powered off, no
    brake; the wheels have gearbox back-drive dry friction of 2.0 N·m, see tiago_dual.ESTOP_WHEEL_DRAG)."""
    m, d = scene()
    dr = Driver(m, d, prefix="robot/")
    dr.home()
    dr.run(0.5)
    dr.base_ctrl.set_parameters(max_linear=1.5)
    dr.base_velocity(v0, 0, 0, 3.0)
    dr.run(2.5)
    tilt, dist0 = 0.0, d.xpos[dr.base_body].copy()
    if mode == "controller":
        dr.base_velocity(0, 0, 0, 3.0)
    elif mode == "estop":
        dr.emergency_stop(True)
    speeds = []
    for _ in range(int(3.0 / m.opt.timestep)):
        if mode == "brake":
            dr.base_ctrl.current[:] = 0
            dr.base_ctrl.target[:] = 0
        dr.step()
        if mode == "brake":
            d.ctrl[dr.wheel_act] = 0.0
        mujoco.mj_step(m, d)
        rot = d.xmat[dr.base_body].reshape(3, 3)
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1)))))
        speeds.append(float(np.linalg.norm(d.qvel[dr.free_v:dr.free_v + 2])))
    if mode == "estop":
        dr.emergency_stop(False)
    stop_t = next((i * m.opt.timestep for i, v in enumerate(speeds) if v < 0.02), None)
    return dict(mode=mode, v0=v0, max_tilt_deg=round(tilt, 2), stop_time_s=None if stop_t is None else round(stop_t, 2),
                stop_distance_m=round(float(np.linalg.norm(d.xpos[dr.base_body][:2] - dist0[:2])), 3), speed_after_3s=round(speeds[-1], 3))


def bar_crossing(height=0.010, v=0.5):
    """Drives straight over a bar height high and 3 cm wide (like a threshold or cable duct) at v, measuring the peak roller forces on
    floor and bar, the maximum base tilt and whether it got over."""
    xml = f'<geom name="bar" type="box" size="0.015 0.6 {height / 2}" pos="0.8 0 {height / 2}"/>'
    m, d = scene(extra_world=xml)
    dr = Driver(m, d, prefix="robot/")
    dr.home()
    dr.run(0.5)
    bar = m.geom("bar").id
    peak, tilt = 0.0, 0.0
    buf = np.zeros(6)
    dr.base_velocity(v, 0, 0, 5.0)
    for _ in range(int(5.0 / m.opt.timestep)):
        dr.step()
        mujoco.mj_step(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            if bar in (c.geom1, c.geom2):
                mujoco.mj_contactForce(m, d, i, buf)
                peak = max(peak, float(buf[0]))
        rot = d.xmat[dr.base_body].reshape(3, 3)
        tilt = max(tilt, float(np.degrees(np.arccos(np.clip(rot[2, 2], -1, 1)))))
    return dict(height_m=height, speed=v, crossed=bool(d.xpos[dr.base_body][0] > 0.8 + 0.6), peak_bar_force_n=round(peak, 1), max_tilt_deg=round(tilt, 2),
                final_x=round(float(d.xpos[dr.base_body][0]), 3))


def main():
    extra = dict(static=static_loads(), stops=[stop_pitch(1.5, k) for k in ("controller", "brake")] + [stop_pitch(1.0, "brake")]
                 + [stop_pitch(v, "estop") for v in (0.5, 1.0, 1.5)],
                 bars=[bar_crossing(0.003), bar_crossing(0.010), bar_crossing(0.020)])
    print(extra, flush=True)
    rows = []
    for speed in (0.5, 1.0, 1.5):
        for ang in range(0, 360, 45):
            cmd = (speed * math.cos(math.radians(ang)), speed * math.sin(math.radians(ang)), 0.0)
            row = case(cmd)
            row["dir_deg"], row["speed"] = ang, speed
            rows.append(row)
            print(row, flush=True)
    for wz in (1.0, 2.09):
        row = case((0.0, 0.0, wz))
        rows.append(row)
        print(row, flush=True)
    out = os.path.join(tempfile.gettempdir(), "roboaide-tests", "robots/tiago_dual/base_sweep.json")
    json.dump(dict(extra=extra, note="limit opened to the hardware 1.5 m/s; the official combined space limit (xy 0.7) applies as usual, so diagonal commands are clipped and applied holds the clipped values. A new robot per case, mean over 3 s after accelerating",
                   rows=rows), open(out, "w"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
