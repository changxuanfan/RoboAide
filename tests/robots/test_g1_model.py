"""G1 model compared with the spec sheet item by item (regression for items 1-4 of model_gap). Only compiles, no simulation, a few seconds.

    .venv/bin/python tests/robots/test_g1_model.py
"""
import os
import sys

import mujoco
import numpy as np
import yaml

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)

from tests.behaviors.rig import Check  # noqa: E402
from roboaide.robots import g1  # noqa: E402
from roboaide.robots.g1 import model as M  # noqa: E402


def main():
    c = Check("G1 model vs spec sheet")
    _s = yaml.safe_load(open(os.path.join(ROOT, "roboaide/robots/g1/specs.yaml")))
    spec, grip = _s["robot"], _s["gripper"]
    m, d = g1.standalone()

    # whole robot
    c.ok("root body named base, with a free joint", m.body(1).name == "base" and m.jnt_type[m.body_jntadr[1]] == mujoco.mjtJoint.mjJNT_FREE)
    mass = float(m.body_subtreemass[1])
    c.ok("total mass within 5% of the spec sheet's 35 kg", abs(mass - spec["mass_kg"]["value"]) / spec["mass_kg"]["value"] < 0.05, f"{mass:.2f} kg")
    c.ok("29 body motors + 14 finger motors", m.nu == 43, m.nu)
    c.ok("no keyframes (the original keyframes are written for position actuators and are removed)", m.nkey == 0)

    # model_gap 1: the actuators are torque motors, torque limits kept
    motor = all(m.actuator_gaintype[a] == mujoco.mjtGain.mjGAIN_FIXED and m.actuator_gainprm[a, 0] == 1 and m.actuator_biastype[a] == mujoco.mjtBias.mjBIAS_NONE
                and not m.actuator_ctrllimited[a] and m.actuator_forcelimited[a] for a in range(m.nu))
    c.ok("all actuators: gain 1, no bias, unlimited ctrl, a torque limit (torque = kp·Δq + kd·Δdq + tau computed by sdk.py)", motor)
    top = {m.actuator(a).name: float(m.actuator_forcerange[a, 1]) for a in range(m.nu)}
    arm = spec["arm"]["joint_torque_nm"]
    c.ok("shoulder, elbow, wrist roll torque limit 25 N·m", all(top[f"{s}_{j}_joint"] == arm["shoulder_elbow"] for s in ("left", "right") for j in ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll")))
    c.ok("wrist pitch, wrist yaw torque limit 5 N·m", all(top[f"{s}_wrist_{j}_joint"] == arm["wrist_pitch_yaw"] for s in ("left", "right") for j in ("pitch", "yaw")))
    other = spec["legs"]["other_joint_torque_nm"]
    c.ok("leg and waist torque limits match the spec sheet (model values)", all(top[f"{s}_{j}_joint"] == other[k] for s in ("left", "right") for j, k in
                                             (("hip_pitch", "hip_pitch_yaw"), ("hip_yaw", "hip_pitch_yaw"), ("hip_roll", "hip_roll"), ("ankle_pitch", "ankle"), ("ankle_roll", "ankle")))
         and top["waist_yaw_joint"] == other["waist_yaw"] and top["waist_roll_joint"] == other["waist_roll_pitch"], {k: top[k] for k in ("left_knee_joint", "left_ankle_pitch_joint", "waist_pitch_joint")})
    c.ok("Dex3 finger joint torque limit 1.37 N·m (official F-1515-108 back-driven maximum), thumb base 2.45", all(abs(top[j] - (2.45 if "thumb_0" in j else 1.37)) < 1e-9 for j in top if "_hand_" in j))
    fl = [float(m.dof_frictionloss[m.jnt_dofadr[j]]) for j in range(m.njnt) if "_hand_" in m.joint(j).name]
    c.ok("finger joint friction 0.05 N·m (0.3 would eat 60% of the active output of 0.49)", np.allclose(fl, M.FINGER_FRICTIONLOSS), sorted(set(fl)))

    # Dex3 joint ranges match the official example
    for side in ("left", "right"):
        lo = np.array([m.jnt_range[m.joint(j).id][0] for j in M.HAND_JOINTS[side]])
        hi = np.array([m.jnt_range[m.joint(j).id][1] for j in M.HAND_JOINTS[side]])
        vlo, vhi = np.array(grip["joint_limits_rad"][f"{side}_min"]), np.array(grip["joint_limits_rad"][f"{side}_max"])
        diff = max(np.abs(lo - vlo).max(), np.abs(hi - vhi).max())
        c.ok(f"{side} hand: ranges of the 7 motors (Dex3 motor order) within 0.02 rad of the official example", diff <= 0.02, f"largest difference {diff:.4f} (right thumb 1 upper limit: model 0.7243 / example 0.742)")

    # model_gap 2: cameras
    for name, cfg in M.CAMERAS.items():
        cam = m.cam(name).id
        w, h = m.cam_resolution[cam]
        fx, fy = m.cam_intrinsic[cam][:2] / m.cam_sensorsize[cam] * [w, h]
        hfov, vfov = 2 * np.degrees(np.arctan(w / 2 / fx)), 2 * np.degrees(np.arctan(h / 2 / fy))
        c.ok(f"{name}: {cfg['model']} {cfg['resolution']}, field of view {cfg['fov_deg']}", (w, h) == tuple(cfg["resolution"]) and abs(hfov - cfg["fov_deg"][0]) < 0.1 and abs(vfov - cfg["fov_deg"][1]) < 0.1,
             f"{w}×{h}, {hfov:.1f}°×{vfov:.1f}°")
    cam = m.cam("head_depth").id
    c.ok("depth camera on torso_link at the official d435_link position", m.cam_bodyid[cam] == m.body("torso_link").id and np.allclose(m.cam_pos[cam], M.D435_POS))
    fwd = d.cam_xmat[cam].reshape(3, 3) @ [0, 0, -1]
    c.ok("depth camera pitched down about 47.6° (URDF pitch 0.831 rad)", abs(np.degrees(np.arcsin(-fwd[2])) - np.degrees(0.8308)) < 1.0, f"{np.degrees(np.arcsin(-fwd[2])):.1f}°")
    c.ok("lidar mount mid360 on torso_link (upside down)", m.site_bodyid[m.site("mid360").id] == m.body("torso_link").id and d.site_xmat[m.site("mid360").id].reshape(3, 3)[2, 2] < -0.99)

    # model_gap 3: pressure points
    for side in ("left", "right"):
        names = [m.sensor(s).name for s in range(m.nsensor) if m.sensor(s).name.startswith(f"{side}_press_")]
        ok = len(names) == 9 and all(m.sensor_type[m.sensor(n).id] == mujoco.mjtSensor.mjSENS_TOUCH for n in names)
        c.ok(f"{side} hand: 9 pressure points (touch sensors)", ok, names)
    c.ok("each hand has a grasp frame site", all(m.site(f"{s}_ee").id >= 0 for s in ("left", "right")))
    ee_l, ee_r = d.site_xpos[m.site("left_ee").id], d.site_xpos[m.site("right_ee").id]
    c.ok("left and right grasp frames symmetric about the body's mid-plane", abs(ee_l[1] + ee_r[1]) < 1e-3 and abs(ee_l[0] - ee_r[0]) < 1e-3 and abs(ee_l[2] - ee_r[2]) < 1e-3, [ee_l.round(3).tolist(), ee_r.round(3).tolist()])

    # model_gap 4: free-floating, no assisted legs and no planar base joint
    names = [m.joint(j).name for j in range(m.njnt)]
    c.ok("no auxiliary joints base_x / base_y / base_yaw / base_z", not any(n in names for n in ("base_x", "base_y", "base_yaw", "base_z")))
    c.ok("no gravity compensation (the legs really carry the weight)", float(np.abs(m.body_gravcomp).max()) == 0.0)
    c.done()


if __name__ == "__main__":
    main()
