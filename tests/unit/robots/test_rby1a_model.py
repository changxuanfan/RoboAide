"""RB-Y1 (type A, version 1.2) model compared with the spec sheet item by item (a minimal regression for each item of model_gap).

    MUJOCO_GL=egl .venv/bin/python tests/unit/robots/test_rby1a_model.py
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


def bbox(m, d):
    pts = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or not m.body(m.geom_bodyid[g]).name.startswith(P):
            continue
        R, p = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            pts.append(m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]] @ R.T + p)
        else:
            s = m.geom_size[g]
            pts.append(np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * s @ R.T + p)
    P_ = np.concatenate(pts)
    return P_.min(0), P_.max(0)


def main():
    c = Check("RB-Y1 model vs spec sheet, item by item")
    spec, grip = patch.specs()
    m, d, drv = rig_rby1a.scene()
    # -- mass, size
    mass = float(m.body_subtreemass[m.body(P + "base").id])
    c.ok("total mass within 3% of the official 131 kg", abs(mass - 131) / 131 < 0.03, f"{mass:.2f} kg")
    lo, hi = bbox(m, d)
    size = (hi - lo) * 1000
    c.ok("outline width (y) in the tucked posture within 5% of the official 600 mm", abs(size[1] - 600) / 600 < 0.05, f"{size[1]:.0f} mm")
    c.ok("outline depth (x) in the tucked posture within 5% of the official 690 mm", abs(size[0] - 690) / 690 < 0.05, f"{size[0]:.0f} mm")
    c.ok("standing height recorded (official 1400 mm; model at zero pose to the top of the head)", size[2] > 1300, f"{size[2]:.0f} mm")
    # -- standing on the floor: floor support force = weight (gravity compensation must not lighten the robot)
    rig_rby1a.run(m, d, drv, 0.5)
    F = 0.0
    for i in range(d.ncon):
        f = np.zeros(6)
        mujoco.mj_contactForce(m, d, i, f)
        if m.geom(d.contact[i].geom1).name == "floor" or m.geom(d.contact[i].geom2).name == "floor":
            F += f[0]
    c.ok("floor support force equals the robot's weight (within 0.5%)", abs(F - mass * 9.81) / (mass * 9.81) < 0.005, f"{F:.1f} / {mass * 9.81:.1f} N")
    # -- joint ranges, output limits = spec sheet (official URDF)
    bad = []
    for name, j in patch.JOINTS.items():
        jid = m.joint(P + name).id
        a = m.actuator(P + name + "_pos").id
        if not np.allclose(m.jnt_range[jid], j["range"], atol=1e-6):
            bad.append(f"{name} range {m.jnt_range[jid]} ≠ {j['range']}")
        if not (m.jnt_actfrclimited[jid] and np.allclose(m.jnt_actfrcrange[jid], [-j["effort"], j["effort"]])):
            bad.append(f"{name} joint output limit {m.jnt_actfrcrange[jid]} ≠ ±{j['effort']}")
        if not np.allclose(m.actuator_forcerange[a], [-j["effort"], j["effort"]]):
            bad.append(f"{name} actuator output limit {m.actuator_forcerange[a]}")
    c.ok("ranges and torque limits of the 22 torso, arm and head joints = spec sheet (URDF)", not bad, "; ".join(bad[:4]) or f"{len(patch.JOINTS)} joints")
    tj = spec["torso"]["joints"]
    c.ok("torso torso_3 torque limit 120 (the original says 270)", abs(m.jnt_actfrcrange[m.joint(P + 'torso_3').id][1] - tj["torso_3"]["effort"]) < 1e-9)
    c.ok("range of left arm axis 1 is the right arm's negated", np.allclose(m.jnt_range[m.joint(P + 'left_arm_1').id], [-0.0175, 3.1416], atol=1e-6))
    # -- base: wheel radius, wheel separation, wheel speed limit, output
    wl, wr = m.body(P + "wheel_l").id, m.body(P + "wheel_r").id
    c.ok("wheel separation 0.53 m (spec sheet)", abs(np.linalg.norm(d.xpos[wl] - d.xpos[wr]) - spec["base"]["wheel_base_m"]["value"]) < 1e-6)
    tire = m.geom(P + "wheel_l_tire").id
    c.ok("drive wheel collision geom is an ellipsoid concentric with the axle, radius 0.1 m", m.geom_type[tire] == mujoco.mjtGeom.mjGEOM_ELLIPSOID and abs(m.geom_size[tire][0] - 0.1) < 1e-9)
    a = m.actuator(P + "left_wheel_act").id
    c.ok("wheel speed command limit 15.708 rad/s (original 3.14)", abs(m.actuator_ctrlrange[a][1] - spec["base"]["wheel_max_speed_rad_s"]["value"]) < 1e-3, f"{m.actuator_ctrlrange[a]}")
    c.ok("wheel velocity loop gain ≥ 10 (original 1)", m.actuator_gainprm[a][0] >= 10, f"{m.actuator_gainprm[a][0]}")
    c.ok("no large wheel joint damping eating the output (original 5 N·m·s)", m.dof_damping[m.jnt_dofadr[m.joint(P + 'left_wheel').id]] < 0.1)
    # -- rear support: two real swivel casters
    sw = [m.joint(P + f"caster_{s}_swivel").id for s in "lr"]
    rolls = [m.joint(P + f"caster_{s}_roll{k}").id for s in "lr" for k in (0, 1)]
    c.ok("two swivel casters, each with a swivel joint (vertical axis, unlimited)", all(m.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE and not m.jnt_limited[j] and abs(m.jnt_axis[j][2]) > 0.999 for j in sw))
    c.ok("each caster has two wheels rolling independently (twin wheels, unlimited)", all(not m.jnt_limited[j] and abs(m.jnt_axis[j][1]) > 0.999 for j in rolls))
    base_geoms = [g for g in range(m.ngeom) if m.geom_bodyid[g] == m.body(P + "base").id and (m.geom_contype[g] or m.geom_conaffinity[g])]
    mesh_names = [m.mesh(m.geom_dataid[g]).name.replace(P, "") for g in base_geoms if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    c.ok("the dragging rear support meshes (a_base_0/1/2) no longer collide", not {"a_base_0", "a_base_1", "a_base_2"} & set(mesh_names), str(mesh_names))
    # the shell a_base_3 collides as its fitted pieces (hulls and primitives, the fit manifest in rby1a/collision.npz, "base"), named base_cNN
    man = patch.manifest()["base"]
    fitted = {f"base_c{k:02d}" for k in range(len(man["files"]) + len(man.get("prims", [])))}
    names = {m.geom(g).name.replace(P, "") for g in base_geoms}
    c.ok("every colliding base geom is one of the fitted pieces of the shell a_base_3", names == fitted, f"{sorted(names ^ fitted)}")
    floor_bodies = sorted({m.body(m.geom_bodyid[d.contact[i].geom2 if m.geom(d.contact[i].geom1).name == 'floor' else d.contact[i].geom1]).name.replace(P, '') for i in range(d.ncon)})
    c.ok("only the two drive wheels and the four caster wheels touch the floor", floor_bodies == sorted(["wheel_l", "wheel_r"] + [f"caster_{s}_wheel{k}" for s in "lr" for k in (0, 1)]), str(floor_bodies))
    # -- collision geoms: no more fitted spheres
    spheres = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(P) and (m.geom_contype[g] or m.geom_conaffinity[g])
               and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_SPHERE]
    meshes = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name.startswith(P) and (m.geom_contype[g] or m.geom_conaffinity[g])
              and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    c.ok("no spheres among the robot's collision geoms (66 in the original), parts use mesh hulls", not spheres and len(meshes) >= 49, f"spheres {len(spheres)}, hulls {len(meshes)}")
    # -- gripper: opening, output limit, finger symmetry
    gap = drv.state()["grippers"]["right"]["opening_m"]
    c.ok("fully open, the gripper joints give an opening of 100 mm (spec sheet 0-100)", abs(gap - grip["opening_mm"][1] / 1000) < 1e-3, f"{gap * 1000:.1f} mm")
    a = m.actuator(P + "right_finger_act").id
    c.ok("gripper actuator output limit = 2 × 49 N (coupled fingers, 49 N on one finger face)", abs(m.actuator_forcerange[a][1] - 2 * grip["grip_force_n"][1]) < 1e-9, f"{m.actuator_forcerange[a]}")
    q1 = m.body(P + "ee_finger_r1").id
    q2 = m.body(P + "ee_finger_r2").id
    c.ok("the second finger is rotated by 180° about z as in the official v1.2 model (pads facing inwards)", abs(abs(m.body_quat[q2][3]) - 1) < 1e-6 and abs(m.body_quat[q1][0] - 1) < 1e-6)
    # -- sensors and camera
    names = [m.sensor(i).name.replace(P, "") for i in range(m.nsensor)]
    c.ok("six-axis force/torque sensors in both wrists (force + torque)", all(n in names for n in ("ft_right_force", "ft_right_torque", "ft_left_force", "ft_left_torque")))
    cam = m.camera(P + patch.CAMERA["name"]).id
    c.ok("head camera (D435 colour set by the project: vertical field of view 42.5°, 1920×1080, basis in patch.CAMERA)", abs(m.cam_fovy[cam] - 42.5) < 1e-6
         and list(m.cam_resolution[cam]) == [1920, 1080] and all(k in patch.CAMERA["basis"] for k in ("fov", "resolution", "mount")))
    # -- wrist force sensor reading: the gripper's own weight (before zeroing)
    st = drv.ft("right", raw=True)
    gm = sum(m.body_mass[b] for b in range(m.nbody) if m.body(b).name.replace(P, "") in ("EE_BODY_R", "ee_finger_r1", "ee_finger_r2"))
    c.ok("before zeroing the wrist force sensor reads the gripper's own weight", abs(np.linalg.norm(st[:3]) - gm * 9.81) < 0.05 * gm * 9.81, f"{np.linalg.norm(st[:3]):.2f} N, gripper {gm:.3f} kg")
    c.done()


if __name__ == "__main__":
    main()
