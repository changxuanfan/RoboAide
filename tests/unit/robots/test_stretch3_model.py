"""Stretch 3: the patched model compared with the spec sheet item by item. Small model, a few seconds.

    .venv/bin/python tests/unit/robots/test_stretch3_model.py

Each item: a number measured on the model vs stretch3/specs.yaml (or a manufacturer number with its source in params.py).
"""
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, ROOT)
import mujoco
import numpy as np

from roboaide.physics import model
from roboaide.robots import stretch3
from roboaide.robots.stretch3 import params
from tests.unit.behaviors import rig
from tests.unit.robots import rig_stretch3

PFX = "robot/"


def main():
    c = rig.Check("Stretch 3: model vs spec sheet, item by item")
    robot, gripper = params.specs()
    spec = stretch3.build()
    c.ok("build() returns an MjSpec, root body named base, with a free joint", isinstance(spec, mujoco.MjSpec) and spec.body("base") is not None
         and any(j.type == mujoco.mjtJoint.mjJNT_FREE for j in spec.body("base").joints))
    m, d = rig_stretch3.scene()
    stretch3.place(m, d, PFX, (0, 0, 0))
    base = m.body(PFX + "base").id

    # engine settings as in the room
    ref = mujoco.MjSpec.from_string(model.head() + "<worldbody/></mujoco>").compile()
    same = all(getattr(m.opt, k) == getattr(ref.opt, k) for k in ("timestep", "integrator", "cone", "impratio", "noslip_iterations", "solver"))
    c.ok("engine settings = world.PHYSICS (discrete, elliptic cone, impratio 30, 0.001 s)", same and m.opt.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE and m.opt.impratio == 30)
    alone = spec.compile()
    c.ok("build() compiled on its own has the same engine settings", alone.opt.integrator == ref.opt.integrator and alone.opt.impratio == ref.opt.impratio and alone.opt.timestep == ref.opt.timestep)

    mass = float(m.body_subtreemass[base])
    c.ok("total mass = official 24.5 kg (the spec sheet's 23.7 is the model value, 3.4% off)", abs(mass - params.MASS_KG) < 0.01 and abs(mass - robot["mass_kg"]["value"]) / robot["mass_kg"]["value"] < 0.05, f"{mass:.2f} kg")
    from roboaide.robots.stretch3.native import LIFT_FEEDFORWARD_N
    lift_w = float(m.body_subtreemass[m.body(PFX + "link_lift").id]) * 9.81
    c.ok("lift feed-forward = weight of the lifted part (±0.1 N)", abs(lift_w - LIFT_FEEDFORWARD_N) < 0.1, f"own weight {lift_w:.2f} N, feed-forward {LIFT_FEEDFORWARD_N}")
    c.ok("no gravcomp (lift, telescoping arm, wrist and gripper are held up by motor output)", float(np.max(m.body_gravcomp)) == 0.0)

    # footprint: base collision mesh
    pts = []
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == base and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (m.geom_contype[g] or m.geom_conaffinity[g]):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            pts.append(v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
        elif m.geom_bodyid[g] == base and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX:          # drive wheel fender
            h = m.geom_size[g]
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * h
            pts.append(corners @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])
    pts = np.concatenate(pts)
    size = pts.max(0) - pts.min(0)
    fender = max(d.geom_xpos[m.geom(PFX + f"fender_{s}").id][0] + m.geom_size[m.geom(PFX + f"fender_{s}").id][0] for s in ("left", "right"))
    c.ok("drive wheels inside the shell: the front edge of the fender is ahead of the front of the wheel", fender > params.BASE["wheel_diameter_m"] / 2, f"fender {fender:.4f}, wheel {params.BASE['wheel_diameter_m'] / 2:.4f}")
    c.ok("base footprint ≈ official 33 × 34 cm (±1 cm)", abs(size[0] - 0.33) < 0.01 and abs(size[1] - 0.34) < 0.01, f"{size[0]:.3f} × {size[1]:.3f} m")
    tops = []
    for g in range(m.ngeom):
        if m.body_rootid[m.geom_bodyid[g]] == base and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and (m.geom_contype[g] or m.geom_conaffinity[g]):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
            tops.append(float((v @ d.geom_xmat[g].reshape(3, 3).T + d.geom_xpos[g])[:, 2].max()))
    top = max(tops)
    c.ok("robot height ≈ official 1.41 m (highest point of the collision geoms, ±2 cm)", abs(top - params.HEIGHT_M) < 0.02, f"{top:.3f} m")

    # wheels
    for side in ("left", "right"):
        cyl = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == PFX + f"link_{side}_wheel" and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID][0]
        c.ok(f"{side} drive wheel diameter = 0.1016 m (flat ellipsoid concentric with the axle, single contact point)", abs(2 * m.geom_size[cyl][0] - robot["base"]["wheel_diameter_m"]["value"]) < 1e-6
             and abs(2 * m.geom_size[cyl][1] - robot["base"]["wheel_diameter_m"]["value"]) < 1e-6, f"{2 * m.geom_size[cyl][0]:.4f}")
        j = m.joint(PFX + f"joint_{side}_wheel").id
        dof = m.jnt_dofadr[j]
        c.ok(f"{side} wheel joint damping 0, stiffness 0, rotor inertia 4e-4 (originally 30, 0.02, 0.1)", m.dof_damping[dof] == 0 and m.jnt_stiffness[j] == 0 and abs(m.dof_armature[dof] - 4e-4) < 1e-9)
        a = m.actuator(PFX + f"{side}_wheel").id
        c.ok(f"{side} wheel actuator output limit = 93.2 N × 0.0508 m = 4.73 N·m, transmission ratio 1", abs(m.actuator_forcerange[a][1] - 4.734) < 0.01 and m.actuator_gear[a][0] == 1.0,
             f"{m.actuator_forcerange[a][1]:.3f}")
    cyl = {side: [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == PFX + f"link_{side}_wheel" and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID][0]
           for side in ("left", "right")}
    sep = float(d.geom_xpos[cyl["left"]][1] - d.geom_xpos[cyl["right"]][1])
    c.ok("distance between the centre lines of the two wheel contact patches = 0.3153 (±1 mm)", abs(sep - robot["base"]["wheel_separation_m"]["value"]) < 1e-3, f"{sep:.4f} m")

    # joint ranges
    def rng(j):
        return m.jnt_range[m.joint(PFX + j).id]
    c.ok("lift range = [0, 1.10]", np.allclose(rng("joint_lift"), robot["lift"]["range_m"]["value"]))
    arm_total = sum(rng(j)[1] for j in ("joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"))
    c.ok("telescoping arm travel = 0.52 (four sections of 0.13)", abs(arm_total - robot["arm"]["range_m"]["value"][1]) < 1e-9, f"{arm_total:.3f}")
    for key, jn in (("yaw_deg", "joint_wrist_yaw"), ("pitch_deg", "joint_wrist_pitch"), ("roll_deg", "joint_wrist_roll")):
        want = np.radians(robot["wrist"][key]["value"])
        c.ok(f"wrist {key} range = official {robot['wrist'][key]['value']}°", np.allclose(rng(jn), want, atol=1e-6), f"{np.degrees(rng(jn)).round(1).tolist()}")
    c.ok("head pan range = official [-234, 112]°", np.allclose(rng("joint_head_pan"), np.radians(robot["head"]["pan_deg"]["value"]), atol=1e-6))
    tilt = robot["head"]["tilt_deg"]["value"]
    c.ok("head tilt range = official [-25, 90]° converted to \"downwards negative\" = [-90, 25]°", np.allclose(rng("joint_head_tilt"), np.radians([-tilt[1], -tilt[0]]), atol=1e-6))

    # output limits
    def frc(a):
        return float(m.actuator_forcerange[m.actuator(PFX + a).id][1])
    c.ok("lift output limit = manufacturer 75 N/A × 4.4 A = 330 N (the model value of 70 N misreads the unit of force_N_per_A)", abs(frc("lift") - 330) < 0.1, f"{frc('lift'):.1f}")
    c.ok("telescoping arm output limit = 55.9 N/A × 4.4 A = 246 N (model value 56)", abs(frc("arm") - 245.96) < 0.1, f"{frc('arm'):.1f}")
    c.ok("wrist yaw torque limit = XC430-W240 1.9 N·m × reduction 2.4", abs(frc("wrist_yaw") - 4.56) < 1e-6)
    c.ok("wrist pitch torque limit = XM540-W270 10.6 N·m", abs(frc("wrist_pitch") - robot["wrist"]["pitch_deg"]["stall_torque_nm"]) < 1e-6)
    c.ok("wrist roll torque limit = XM430-W350 4.1 N·m", abs(frc("wrist_roll") - robot["wrist"]["roll_deg"]["stall_torque_nm"]) < 1e-6)
    c.ok("both head axes have torque limits (1.5, 1.9 N·m)", abs(frc("head_pan") - 1.5) < 1e-6 and abs(frc("head_tilt") - 1.9) < 1e-6)
    c.ok("the gripper slide has an output limit (calibrated to 33 N on one finger face)", 50 < frc("gripper") < 200, f"{frc('gripper'):.1f} N")

    # telescoping arm damping, pads
    arm_damp = sum(m.dof_damping[m.jnt_dofadr[m.joint(PFX + j).id]] for j in ("joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"))
    c.ok("damping of the telescoping arm in series 20 N·s/m (originally 200): 8 N at the top speed of 0.4 m/s, 3% of full scale", abs(arm_damp - 20) < 1e-9, f"{arm_damp}")
    # pads: the fitted set (collision_pieces.json: a centre cylinder, the primary pad geom, and rim sectors) biased inward (rule:
    # recess <= 2 mm, protrusion <= 0.5 mm), so its extent along the pad axis lies within 2 mm under to 0.5 mm over the visual 16.7 mm;
    # every piece has the pad rubber grade (friction of silicone 0.9, condim >= 4, the pad priority and contact parameters)
    pb = m.body(PFX + "rubber_tip_left").id
    pads = [g for g in range(m.ngeom) if m.geom_bodyid[g] == pb and (m.geom_contype[g] or m.geom_conaffinity[g])]
    Rb, pb0 = d.xmat[pb].reshape(3, 3), d.xpos[pb]
    zs = []
    for g in pads:
        Rg, pg = d.geom_xmat[g].reshape(3, 3), d.geom_xpos[g]
        if m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]]
        elif m.geom_type[g] == mujoco.mjtGeom.mjGEOM_CYLINDER:
            r, h = m.geom_size[g][:2]
            v = np.array([[r * np.cos(a), r * np.sin(a), sz * h] for a in np.linspace(0, 2 * np.pi, 16) for sz in (-1, 1)])
        else:
            v = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * m.geom_size[g]
        zs.append(((v @ Rg.T + pg - pb0) @ Rb)[:, 2])
    zs = np.concatenate(zs)
    ext = float(zs.max() - zs.min())
    first = pads[0]
    same = all(abs(m.geom_friction[g][0] - 0.9) < 1e-9 and m.geom_condim[g] >= 4 and m.geom_priority[g] == m.geom_priority[first]
               and np.allclose(m.geom_solref[g], m.geom_solref[first]) and np.allclose(m.geom_solimp[g], m.geom_solimp[first]) for g in pads)
    c.ok("pad collision set: extent along the pad axis = visual 16.7 mm within -2 / +0.5 mm, every piece rubber (friction of silicone 0.9, condim >= 4, same priority and contact parameters)",
         len(pads) >= 1 and int(m.geom_type[first]) in (int(mujoco.mjtGeom.mjGEOM_BOX), int(mujoco.mjtGeom.mjGEOM_CYLINDER)) and 0.016736 - 0.002 <= ext <= 0.016736 + 0.0005 and same,
         f"{len(pads)} pieces, extent {ext * 1000:.2f} mm")
    wheel = [g for g in range(m.ngeom) if m.body(m.geom_bodyid[g]).name == PFX + "link_left_wheel" and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_ELLIPSOID][0]
    c.ok("drive wheel friction of polyurethane wheels 0.8", abs(m.geom_friction[wheel][0] - 0.8) < 1e-9)

    # cameras
    for name, cfg in params.CAMERAS.items():
        cam = m.camera(PFX + name).id
        c.ok(f"camera {name}: vertical field of view {cfg['vfov_deg']}°, resolution {cfg['resolution']} ({cfg['status']})",
             abs(m.cam_fovy[cam] - cfg["vfov_deg"]) < 1e-6 and tuple(m.cam_resolution[cam]) == tuple(cfg["resolution"]))

    # at rest
    drv = stretch3.Driver(m, d, PFX)
    start = d.xpos[base].copy()
    rig_stretch3.settle(m, d, drv, 2.0)
    s = drv.state()
    drift = float(np.linalg.norm(d.xpos[base][:2] - start[:2]))
    c.ok("stowed posture at rest for 2 s: base drift < 0.5 mm, lift holds 0.23 m (error < 0.5 mm)", drift < 5e-4 and abs(s["joints"]["joint_lift"]["q"] - 0.23) < 5e-4,
         f"drift {drift * 1000:.3f} mm, lift {s['joints']['joint_lift']['q']:.5f}")
    tips = {PFX + "rubber_tip_left", PFX + "rubber_tip_right"}
    selfc, tipd = [], []
    for i in range(d.ncon):
        a, b = m.body(m.geom_bodyid[d.contact[i].geom1]).name, m.body(m.geom_bodyid[d.contact[i].geom2]).name
        if m.geom_bodyid[d.contact[i].geom1] == 0 or m.geom_bodyid[d.contact[i].geom2] == 0:
            continue
        if {a, b} == tips:
            tipd.append(d.contact[i].dist)                 # gripper command 0 is defined as "the two fingertips just touching"
        else:
            selfc.append((a, b))
    c.ok("no self-contact in the stowed posture (the two fingertips just touch at command 0, penetration < 0.5 mm)", not selfc and (not tipd or min(tipd) > -5e-4),
         f"{selfc[:4]}, fingertip penetration {min(tipd) * 1000 if tipd else 0:.2f} mm")
    caps = drv.capabilities()
    c.ok("capabilities() taken from the spec sheet, with groups and cameras", caps["name"] == "stretch3" and caps["groups"]["arm_left"] == [] and "joint_lift" in caps["groups"]["torso"]
         and caps["lift"]["range_m"]["value"] == [0.0, 1.10] and "d405_rgb" in caps["cameras_detail"])
    c.done()


if __name__ == "__main__":
    main()
