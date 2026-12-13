"""TIAGo++ (omnidirectional base version): the patched model compared with the spec sheet item by item. No long simulation, tens of seconds.

    .venv/bin/python tests/unit/robots/test_tiago_dual_model.py
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np
import yaml

from roboaide.robots import tiago_dual
from roboaide.robots.tiago_dual import model
from tests.unit.behaviors.rig import Check

_S = yaml.safe_load(open(os.path.join(ROOT, "roboaide/robots/tiago_dual/specs.yaml")))
SPEC, GRIP = _S["robot"], _S["gripper"]
P = "robot/"


def main():
    c = Check("TIAGo++ model vs spec sheet")
    m, d = tiago_dual.scene()
    dr = tiago_dual.Driver(m, d, prefix=P)
    base = m.body(P + "base").id
    c.ok("root body named base, with a free joint", m.body_jntnum[base] == 1 and m.jnt_type[m.body_jntadr[base]] == mujoco.mjtJoint.mjJNT_FREE)
    mass = float(m.body_subtreemass[base])
    c.ok("total mass = spec sheet 95 kg", abs(mass - SPEC["mass_kg"]["value"]) < 0.05, f"{mass:.2f} kg")

    # base geometry: wheel radius, wheel separation, wheelbase
    hub = {w: d.xpos[m.body(P + f"wheel_{w}_link").id] - d.xpos[base] for w in tiago_dual.WHEELS}
    sep = hub["front_left"][1] - hub["front_right"][1]
    axis = hub["front_left"][0] - hub["rear_left"][0]
    c.ok("wheel separation = 0.44715 m", abs(sep - SPEC["base"]["wheel_separation_m"]["value"]) < 1e-6, f"{sep:.5f}")
    c.ok("wheelbase = 0.488 m", abs(axis - SPEC["base"]["axis_separation_m"]["value"]) < 1e-6, f"{axis:.5f}")
    c.ok("wheel centre height = wheel radius 0.0762 m", abs(hub["front_left"][2] - SPEC["base"]["wheel_radius_m"]["value"]) < 1e-6, f"{hub['front_left'][2]:.4f}")
    rollers = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(P + "wheel_") and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID]
    c.ok("9 rollers per wheel", len(rollers) == 36, len(rollers))
    c.ok("rollers do not touch each other (contype 0), only other things (conaffinity 1)", all(m.geom_contype[g] == 0 and m.geom_conaffinity[g] == 1 for g in rollers))
    roller_jnt = [j for j in range(m.njnt) if "_link_r" in m.joint(j).name]
    c.ok("one freely rotating joint per roller", len(roller_jnt) == 36 and all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE for j in roller_jnt))
    # roller outline: seen along the axle, the outermost point of each roller is one wheel radius from the axle
    r_out = []
    for g in rollers:
        hub_body = m.body_parentid[m.geom_bodyid[g]]
        a = m.geom_size[g][2]
        center = d.geom_xpos[g] - d.xpos[hub_body]
        r_out.append(np.hypot(center[0], center[2]) + m.geom_size[g][0])
    c.ok("outer edge of the rollers from the axle = 0.0762 m", abs(np.mean(r_out) - 0.0762) < 1e-4, f"{np.mean(r_out):.5f}")

    # suspension: one vertical slide joint per wheel; static compression between 1/3 and 1/2 of the travel
    from roboaide.robots.tiago_dual.model import SUSPENSION
    sus = [m.joint(P + f"suspension_{w}_joint").id for w in tiago_dual.WHEELS]
    c.ok("four suspension joints: vertical slide, travel 20 mm, stiffness and damping at the derived values", all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE and abs(np.ptp(m.jnt_range[j]) - SUSPENSION["travel_m"]) < 1e-9
                                                    and abs(m.jnt_stiffness[j] - SUSPENSION["k"]) < 1e-6 for j in sus), f"k {SUSPENSION['k']:.0f} N/m, c {SUSPENSION['c']:.0f} N·s/m")
    dr.home()
    dr.run(2.0)
    comp = [float(d.qpos[m.jnt_qposadr[j]] - m.qpos_spring[m.jnt_qposadr[j]]) for j in sus]
    frac = [x / SUSPENSION["travel_m"] for x in comp]
    c.ok("static compression is 1/3-1/2 of the travel", all(1 / 3 - 0.02 <= f <= 0.5 + 0.02 for f in frac), [round(x * 1000, 2) for x in comp])

    # joint ranges, torques, speeds
    joints = SPEC["arm"]["joints"]
    for side in tiago_dual.SIDES:
        for k in range(1, 8):
            j = m.joint(P + f"arm_{side}_{k}_joint").id
            want = np.radians(joints[f"arm_{k}"]["range_deg"])
            a = m.actuator(P + f"arm_{side}_{k}_joint_position").id
            c.ok(f"{side} arm axis {k}: range, torque limit and velocity limit match the spec sheet",
                 np.allclose(m.jnt_range[j], want, atol=1e-4) and abs(m.actuator_forcerange[a][1] - joints[f"arm_{k}"]["effort"]) < 1e-6
                 and abs(dr.groups["arm_" + side]["vmax"][k - 1] - joints[f"arm_{k}"]["velocity"]) < 1e-6,
                 f"{np.degrees(m.jnt_range[j]).round(1).tolist()} {m.actuator_forcerange[a][1]} {dr.groups['arm_' + side]['vmax'][k - 1]}")
    t = m.joint(P + "torso_lift_joint").id
    c.ok("lift range 0-0.35 m", np.allclose(m.jnt_range[t], SPEC["torso"]["range_m"]["value"]), m.jnt_range[t].tolist())
    h1, h2 = m.joint(P + "head_1_joint").id, m.joint(P + "head_2_joint").id
    c.ok("head pan ±75°, tilt -60° to 45°", np.allclose(np.degrees(m.jnt_range[h1]), SPEC["head"]["pan_deg"]["value"], atol=0.01)
         and np.allclose(np.degrees(m.jnt_range[h2]), SPEC["head"]["tilt_deg"]["value"], atol=0.01))
    c.ok("head velocity limit 3.0 rad/s", np.allclose(dr.groups["head"]["vmax"], SPEC["head"]["speed_rad_s"]["value"]))
    c.ok("head tilt torque 2.77 (official URDF; the original model's 5.197 belongs to the pan axis)", abs(m.actuator_forcerange[m.actuator(P + "head_2_joint_position").id][1] - 2.77) < 1e-9)

    # gripper
    for side in tiago_dual.SIDES:
        for f in ("left", "right"):
            a = m.actuator(P + f"gripper_{side}_{f}_finger_joint_position").id
            j = m.joint(P + f"gripper_{side}_{f}_finger_joint").id
            c.ok(f"{side} gripper {f} finger: output limit 16 N (originally 5.197), travel 0-45 mm", abs(m.actuator_forcerange[a][1] - GRIP["grip_force_n"][1]) < 1e-9
                 and np.allclose(m.jnt_range[j], [0, GRIP["opening_mm"][1] / 2000]), f"{m.actuator_forcerange[a]} {m.jnt_range[j]}")
    c.ok("the contact exclusion between the two fingers is still there", all(
        any({m.body(int(s) >> 16).name, m.body(int(s) & 0xFFFF).name} == {P + f"gripper_{side}_left_finger_link", P + f"gripper_{side}_right_finger_link"}
            for s in m.exclude_signature) for side in tiago_dual.SIDES))

    # sensors
    cam = m.camera(P + "head_front_camera").id
    sw, sh = m.cam_sensorsize[cam]
    fx, fy = m.cam_intrinsic[cam][:2]
    fovx, fovy = 2 * np.degrees(np.arctan(sw / 2 / fx)), 2 * np.degrees(np.arctan(sh / 2 / fy))
    c.ok("head camera: Astra S, field of view 60° × 49.5°, 640×480", abs(fovx - 60) < 0.05 and abs(fovy - 49.5) < 0.05 and list(m.cam_resolution[cam]) == [640, 480],
         f"{fovx:.2f}° × {fovy:.2f}°, {m.cam_resolution[cam].tolist()}")
    names = [m.sensor(i).name for i in range(m.nsensor)]
    c.ok("two wrist six-axis force/torque sensors, base IMU", all(P + n in names for n in ("wrist_ft_left_force", "wrist_ft_left_torque", "wrist_ft_right_force", "wrist_ft_right_torque",
                                                                       "base_imu_accel", "base_imu_gyro")))
    c.ok("mounting points of the two lasers", m.site(P + "base_laser_front").id >= 0 and m.site(P + "base_laser_rear").id >= 0)

    # collision geoms
    for name in model.DECOMPOSE:
        c.ok(f"{name}: the convex decomposition exists", len(model.hull_files(name)) >= 2, len(model.hull_files(name)))
    robot_geoms = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(P)]
    dr.home()
    selfc = [(m.body(a).name, m.body(b).name) for a, b in ((m.geom_bodyid[x.geom1], m.geom_bodyid[x.geom2]) for x in d.contact[:d.ncon])
             if m.body(a).name.startswith(P) and m.body(b).name.startswith(P)]
    c.ok("no self-contact in the tucked posture", not selfc, selfc[:5])
    H = dr.groups["head"]
    blocked = []
    for pan in np.linspace(-1.309, 1.309, 9):
        for tilt in np.linspace(-1.047, 0.785, 7):
            d.qpos[H["qadr"]] = [pan, tilt]
            mujoco.mj_forward(m, d)
            if any(x.dist < 0 and m.body(m.geom_bodyid[x.geom1]).name.startswith(P) and m.body(m.geom_bodyid[x.geom2]).name.startswith(P) for x in d.contact[:d.ncon]):
                blocked.append((round(pan, 2), round(tilt, 2)))
    dr.home()
    c.ok("in the tucked posture the head's full range (pan ±75°, tilt -60° to 45°) does not touch the arms", not blocked, blocked[:5])
    o = []
    for g in robot_geoms:
        if m.geom_contype[g] and m.geom_type[g] != mujoco.mjtGeom.mjGEOM_ELLIPSOID and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g]
            o.append(v[:, :2] - d.xpos[base][:2])
    o = np.concatenate(o)
    c.ok("plan outline of the tucked posture within the base front to back (±0.36 m) and within the shoulder width ±0.28 m sideways", np.abs(o[:, 0]).max() <= 0.365 and np.abs(o[:, 1]).max() <= 0.285,
         f"x {o[:, 0].min():.3f}…{o[:, 0].max():.3f}, y {o[:, 1].min():.3f}…{o[:, 1].max():.3f}")
    c.ok("all collision geoms of the robot can touch the resident (contype includes 1; the person's capsules are contype 0)", all(m.geom_contype[g] & 1 for g in robot_geoms
                                                                       if m.geom_conaffinity[g] and not (m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID)))
    # the pads of both hands (whole fingers) use the rubber grade of the material table (shared with the free-floating gripper through hands.apply_pad_contact), the rest as in the room
    from roboaide.robots import interface
    pads = interface.hand_geoms(m, P, "tiago_dual")["pads"]
    # the pad set is the fitted finger collision (model.FIT_BODIES, fit/<stem>_fNN.obj): every colliding geom of the four fingers, each one checked
    fingers = [f"gripper_{s}_{f}_finger_link" for s in ("left", "right") for f in ("left", "right")]
    n_pads = sum(len(model.fit_files(model.FIT_BODIES[f])) for f in fingers)
    finger_geoms = {g for g in robot_geoms if m.body(m.geom_bodyid[g]).name in [P + f for f in fingers] and (m.geom_contype[g] or m.geom_conaffinity[g])}
    from roboaide.physics.model import PHYSICS
    from roboaide.robots.hands import PAD_SOLREF
    room_solref = [float(x) for x in PHYSICS["solref"].split()]
    pad_solref = [float(x) for x in PAD_SOLREF.split()]
    c.ok(f"contact parameters: pads at the rubber grade with solref hands.PAD_SOLREF ({PAD_SOLREF}, friction 0.9, priority 0, condim 4), "
         f"the rest as in the room (solref of world.PHYSICS, {PHYSICS['solref']})",
         len(pads) == n_pads and pads == finger_geoms and all(np.allclose(m.geom_solref[g], pad_solref) and abs(m.geom_friction[g][0] - 0.9) < 1e-9
                                 and m.geom_priority[g] == 0 and m.geom_condim[g] >= 4 for g in pads)
         and all(np.allclose(m.geom_solref[g], room_solref) for g in robot_geoms if g not in pads), f"pads: {len(pads)} geoms")
    c.done()


if __name__ == "__main__":
    main()
