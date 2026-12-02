"""Model patches of Stretch 3: loads the Menagerie original (unchanged in third_party) and changes it item by item on the MjSpec.

What changes (corresponding to the model_gap of stretch3/specs.yaml and problems found in this package; sources of the numbers in
params.py):
  G1 wheel speed: originally velocity actuators with a 3× transmission ratio, where a command of ±6 corresponds to only 0.10 m/s.
     Replaced by stepper-style position servos (the wheel angle follows the set point of a trapezoidal profile), output limited to
     the rim force of 93 N (4.73 N·m) computed from the manufacturer's current; the command range is limited by the interface layer to
     the manufacturer presets (at most 0.30 m/s)
  G2 wheel joint damping 30 (plus dry friction 1 N·m and stiffness 0.02) causes a speed deficit: damping and stiffness removed, dry
     friction lowered to 0.05 N·m; wheel rotor inertia 0.1 → 4e-4
  G3 ranges of wrist pitch and wrist roll (and of wrist yaw and head) set to the official ones
  G4 force limits on the gripper, wrist and head actuators: wrist and head from the servo stall torque, gripper calibrated to a
     33 N finger face force
  G5 lift: originally proportional control plus "gravity compensation" (gravcomp, cancelling the weight out of nowhere). All gravcomp
     removed; lift and telescoping arm become stiff position servos + feed-forward, output limits from the manufacturer's currents
     (lift 330 N, telescoping arm 246 N)
  G6 contact protection (stopping on the effort percentage) is done in the interface layer (native.py); the model only provides the output
  Also: total mass made up to the official 24.5 kg; drive wheel radius set to the official 0.0508 (originally 0.05); casters per the
       official 50 mm; telescoping arm damping per section 50 → 5 (four sections in series give 200 N·s/m, at 0.4 m/s damping alone
       would need 80 N, so top speed would not be reached and the default contact threshold would trigger falsely); friction and
       contact softness of the collision geoms from the material table (hard plastic shell, polyurethane drive wheels, silicone
       pads); camera field of view and resolution per the official models; engine settings as in the room (PHYSICS in
       roboaide/physics/model.py).
"""
import math
import warnings

import mujoco
import numpy as np

from . import params as P
from roboaide.physics import materials as MAT

# Position servo gains (set by the project: the gain units of the manufacturer firmware cannot be converted directly; chosen for
# "millimetre error under rated load, stable simulation")
LIFT_KP, LIFT_KV = 6.0e4, 1.2e3            # N/m, N·s/m: 2 kg load 19.6 N → 0.33 mm
ARM_KP, ARM_KV = 4.0e4, 6.0e2
WHEEL_KP, WHEEL_KV = 30.0, 1.5             # N·m/rad, N·m·s/rad (wheels): position error at saturation 0.16 rad
SERVO_SATURATE_RAD = 0.05                  # servo kp = stall torque / 0.05 rad: an error of 3° gives full force
GRIP_KP, GRIP_KV = 4000.0, 124.0           # gripper slide: the model's gains are kept
ARM_JOINT_DAMPING = 5.0
PAD_STIFFNESS = 5.0                       # stiffness of the pad gimbal joints N·m/rad
TIP_HALF_THICK = 0.0167360 / 2          # half the thickness of the pad visual mesh
WHEEL_FRICTIONLOSS = 0.05

ACT = dict(left_wheel="left_wheel", right_wheel="right_wheel", lift="lift", arm="arm", wrist_yaw="wrist_yaw", wrist_pitch="wrist_pitch",
           wrist_roll="wrist_roll", gripper="gripper", head_pan="head_pan", head_tilt="head_tilt")
DXL_JOINT = dict(wrist_yaw="joint_wrist_yaw", wrist_pitch="joint_wrist_pitch", wrist_roll="joint_wrist_roll", head_pan="joint_head_pan", head_tilt="joint_head_tilt")
ARM_JOINTS = ["joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"]

# Output limit of the gripper slide: calibrated by tests/robots/test_stretch3_gripper.py (gripping a fixed rigid block: one-side
# normal force on a finger face / slide output). The value is measured by calibrate_gripper() and written here; the test measures it
# again to check
GRIP_FORCE_PER_SLIDE_N = 0.326             # one-side finger face normal force / slide output (measured, see calibrate_gripper)
# range of the slide target: the upper limit is the model's fully open; the lower limit closes 6 cm past fingertip contact (the
# amount "past closed" becomes grip force, so at -100 full force is reached at any width)
GRIP_CTRL = (-0.07, 0.04)
GRIP_SLIDE_FORCE_MAX = P.GRIPPER["grip_force_max_n"] / GRIP_FORCE_PER_SLIDE_N


def _general(spec, name, kp, kv, frc, target, trntype=mujoco.mjtTrn.mjTRN_JOINT, ctrlrange=None):
    a = spec.add_actuator(name=name, target=target, trntype=trntype)
    a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
    a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
    a.gainprm[0] = kp
    a.biasprm[:3] = [0.0, -kp, -kv]
    a.forcelimited = True
    a.forcerange = [-frc, frc]
    if ctrlrange is not None:
        a.ctrllimited = True
        a.ctrlrange = list(ctrlrange)
    else:
        a.ctrllimited = False
    return a


def _material(geom, name):
    mu, tors, roll = MAT.friction(name)
    geom.friction = [mu, tors, roll]
    c = MAT.CONTACT[MAT.CONTACT_OF.get(name, "hard")]
    geom.solref = [float(x) for x in c["solref"].split()]
    geom.solimp = [float(x) for x in c["solimp"].split()]
    geom.solmix = c["solmix"]


def copy_physics(spec):
    """Copies the room's engine settings onto this spec (so a standalone compile matches the room; when attached to a scene the scene's
    settings apply, which are the same anyway)."""
    from roboaide.physics import model as W
    ref = mujoco.MjSpec.from_string(W.head() + "<worldbody/></mujoco>")
    for k in ("timestep", "integrator", "cone", "impratio", "noslip_iterations", "noslip_tolerance", "solver", "iterations", "tolerance",
              "sleep_tolerance", "enableflags", "disableflags"):
        setattr(spec.option, k, getattr(ref.option, k))


# ------------------------------------------------------------------------------------------------ completing the shell collision geoms
# Without them, when the wrist housing hits a wall, wardrobe, door or armchair the visual sinks 10-13 mm into the target before the
# collision geoms touch; the nav camera has no collision geom. The added collision geoms have no mass (mass=0; this model's mass and
# inertia come from the mass written on the visual geoms, the collision geoms have 0 anyway).
# drive wheel tyre shoulder: a cylinder 3 mm smaller than the wheel radius that does not touch level floor (floor contact is still
# only the one point of the ellipsoid); the square shoulders on both sides of the tyre get collision geoms
WHEEL_SHELL_INSET = 0.003
SHELL_MAXHULLVERT = 48
_RAW = None


def _raw_model():
    global _RAW
    if _RAW is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _RAW = mujoco.MjModel.from_xml_path(P.MENAGERIE_XML)
    return _RAW


def _visual_body_points(body, mesh, n=4000, seed=0):
    """Vertices of the visual mesh mesh on body in the Menagerie original plus points sampled on its surface (body frame)."""
    m = _raw_model()
    b = m.body(body).id
    for g in range(m.ngeom):
        if m.geom_bodyid[g] == b and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and m.geom_contype[g] == 0 and m.mesh(m.geom_dataid[g]).name == mesh:
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid]:m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            f = m.mesh_face[m.mesh_faceadr[mid]:m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
            q = np.zeros(9)
            mujoco.mju_quat2Mat(q, m.geom_quat[g])
            R = q.reshape(3, 3)
            tri = v[f]
            area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
            rng = np.random.default_rng(seed)
            k = rng.choice(len(tri), size=n, p=area / area.sum())
            u, w = rng.random(n), rng.random(n)
            flip = u + w > 1
            u[flip], w[flip] = 1 - u[flip], 1 - w[flip]
            pts = tri[k, 0] + u[:, None] * (tri[k, 1] - tri[k, 0]) + w[:, None] * (tri[k, 2] - tri[k, 0])
            return np.concatenate([v, pts]) @ R.T + m.geom_pos[g]
    raise KeyError(f"{body} has no visual mesh {mesh}")


def _hull_geom(spec, body, name, points, material="plastic_hard"):
    from scipy.spatial import ConvexHull
    h = ConvexHull(points)
    mesh = spec.add_mesh(name="u1_" + name)
    mesh.uservert = points[h.vertices].ravel().tolist()
    mesh.maxhullvert = SHELL_MAXHULLVERT
    g = spec.body(body).add_geom(name=name, type=mujoco.mjtGeom.mjGEOM_MESH, meshname="u1_" + name, group=3, contype=1, conaffinity=1, mass=0,
                                 rgba=[0.9, 0.5, 0.2, 0.4])
    _material(g, material)
    return g


def _shells(spec):
    # 1 wrist yaw: in the original, the collision geom of link_DW3_wrist_yaw_bottom (wrist servo housing) lacks the quat="0 1 1 0" of
    #   the visual, so the collision block is rotated elsewhere and the visual sticks out 57 mm (sinking 10-13 mm into walls and
    #   furniture). It is set back to the visual's orientation
    yaw = spec.body("link_wrist_yaw")
    vis = [g for g in yaw.geoms if g.meshname == "link_DW3_wrist_yaw_bottom" and not (g.contype or g.conaffinity)][0]
    col = [g for g in yaw.geoms if g.meshname == "link_DW3_wrist_yaw_bottom" and (g.contype or g.conaffinity)][0]
    col.quat = list(vis.quat)
    col.name = "wrist_yaw_bottom_shell"
    # 2 nav camera (head wide-angle): no collision geom in the original; the hull of the visual mesh is added
    _hull_geom(spec, "link_SE3_head_nav_cam", "nav_cam_shell", _visual_body_points("link_SE3_head_nav_cam", "link_SE3_head_nav_cam"))
    # 3 head: the only collision geom is the hull of link_head_10, and the bottom plate of the head shell (link_head_11) is 6 mm lower; the hull of link_head_11 is added
    _hull_geom(spec, "link_head", "head_bottom_shell", _visual_body_points("link_head", "link_head_11"))
    # 4 the spring-steel strips on the inside of the fingers (link_SG3_gripper_inner_finger) have no collision geom and stand 12-16 mm
    #   further in than the finger shell (on the gripping side). Not added: 7 hull segments along the length (on child bodies welded to
    #   the fingers, the two strips excluded from contact with each other) make the strips touch the block too when gripping at a
    #   130 mm opening and take some of the grip force, so the grip force error of the opening lookup table grows from ≤ 5% to
    #   8.8-12.7% (the gripper test fails). Adding them would require recalibrating grip_table.json as well
    # 5 drive wheel tyre shoulders
    for side in ("left", "right"):
        wheel = spec.body(f"link_{side}_wheel")
        ell = [g for g in wheel.geoms if g.type == mujoco.mjtGeom.mjGEOM_ELLIPSOID][0]
        g = wheel.add_geom(name=f"{side}_wheel_shoulder_shell", type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                           size=[P.BASE["wheel_diameter_m"] / 2 - WHEEL_SHELL_INSET, ell.size[2], 0], pos=list(ell.pos), quat=list(ell.quat),
                           group=3, contype=1, conaffinity=1, mass=0, rgba=[0.2, 0.2, 0.2, 0.4])
        _material(g, "rubber_wheel")
        g.condim = 3


def build(mass_kg=P.MASS_KG):
    """The patched whole-robot MjSpec. Root body base (with free joint base_free), origin at the ground projection of the midpoint of
    the drive wheel axle, x forward."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_file(P.MENAGERIE_XML)
    spec.modelname = "stretch3"
    for k in list(spec.keys):
        spec.delete(k)
    copy_physics(spec)

    base = spec.body("base_link")
    base.name = "base"
    for e in list(spec.excludes):                       # contact exclusions of the original model that refer to base_link follow the rename
        if e.bodyname1 == "base_link":
            e.bodyname1 = "base"
        if e.bodyname2 == "base_link":
            e.bodyname2 = "base"
        if {e.bodyname1, e.bodyname2} == {"rubber_tip_left", "rubber_tip_right"}:
            spec.delete(e)                              # the original model lets the two pads pass through each other; fully closed (-100) the real pads press against each other
    for j in base.joints:
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            j.name = "base_free"

    # G5: remove all gravcomp (lift, telescoping arm, wrist and gripper were "held up out of nowhere", so only the load would drop)
    for b in spec.bodies:
        b.gravcomp = 0.0

    # rebuild all actuators
    for a in list(spec.actuators):
        spec.delete(a)

    # collision geom materials: hard plastic shell; polyurethane drive wheels; silicone pads; casters stay frictionless (an omni wheel rolls freely sideways)
    for g in spec.geoms:
        if g.contype == 0 and g.conaffinity == 0:
            continue
        _material(g, "plastic_hard")
    for side in ("left", "right"):
        wheel = spec.body(f"link_{side}_wheel")
        for g in wheel.geoms:
            if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER:
                # drive wheel: a flat ellipsoid concentric with the axle (radius = official 0.0508, half width as the original cylinder,
                # 12.5 mm) with a single contact point on the floor, so turning in place does not scrub. The original cylinder has one
                # contact point on each of its two edges, and turning in place at 1 rad/s gives only 0.89 (the two edges have different
                # radii, scrub against each other and the more lightly loaded one slips). This is a registered geometry exception
                g.type = mujoco.mjtGeom.mjGEOM_ELLIPSOID
                g.size = [P.BASE["wheel_diameter_m"] / 2, P.BASE["wheel_diameter_m"] / 2, g.size[1]]
                _material(g, "rubber_wheel")
                g.condim = 3
        j = spec.joint(f"joint_{side}_wheel")
        j.damping, j.stiffness, j.frictionloss, j.armature = [0.0, 0, 0], [0.0, 0, 0], WHEEL_FRICTIONLOSS, P.WHEEL_ARMATURE
        _general(spec, f"{side}_wheel", WHEEL_KP, WHEEL_KV, P.BASE["wheel_torque_max_nm"], f"joint_{side}_wheel")
    # Front fenders of the drive wheels: the foremost point of the base collision mesh (hull) is at x = 0.0485, that of the drive wheels
    # at 0.0508, so the wheels stick out 2.3 mm beyond the shell and pushing against a wall means the tyre rubs on the wall: the front
    # edge turns downwards, wall friction carries the wheel upwards and the robot hops at the foot of the wall (wheel normal force
    # jumping between 0 and 2 kN). On the real robot the wheels are inside the shell (official footprint 33 cm, the model mesh only
    # 32.5 cm), so a massless plate is added in front of each wheel, front edge at x = 0.054 (footprint exactly 33.0 cm)
    for side, sy in (("left", 1), ("right", -1)):
        base.add_geom(name=f"fender_{side}", type=mujoco.mjtGeom.mjGEOM_BOX, size=[0.0025, 0.0125, 0.035], pos=[0.0515, sy * 0.1579, 0.055],
                      mass=0, group=3, rgba=[0.2, 0.2, 0.2, 0.0])
        _material(spec.geom(f"fender_{side}"), "plastic_hard")
    for g in base.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_SPHERE:      # casters: official omni wheel diameter 50 mm
            g.size = [0.025, 0, 0]
            g.pos = [g.pos[0], g.pos[1], 0.025]
            g.condim = 1
            g.friction = [0.0, 0.0, 0.0]
    for side in ("left", "right"):
        for axis in ("x", "y"):
            # Pad gimbal joints: with the original stiffness 1 N·m/rad and damping 0.01, the 5 g pads shake at a 33 N grip (standard
            # deviation of the slide velocity 1.6 rad/s), the held object is squeezed out and the manufacturer's overload protection
            # cannot detect "holding still"; with stiffness 5 and damping 0.05 they do not shake. Set by the project.
            # Stiffness 100 (pads essentially rigid) stops the grip force at 30-65 mm from jumping between two tilt modes at the same
            # output, but the pad edges wedge in and the one-side force shoots to 43.6 N (above the specified 33 N), and the gripper
            # overload protection cannot detect the stall either, so it is not used
            j = spec.joint(f"rubber_{side}_{axis}")
            j.stiffness = [PAD_STIFFNESS, 0, 0]
            j.damping = [PAD_STIFFNESS * 0.01, 0, 0]
        tip = spec.body(f"rubber_tip_{side}")
        for g in tip.geoms:
            if g.contype or g.conaffinity:
                # contact parameters are set to the rubber grade by hands.apply_pad_contact at the end of build() (as for the
                # free-floating hand; silicone and rubber have the same parameters; priority 1 is the exception in
                # hands.PAD_PRIORITY, the reason is given there)
                g.condim = 6
                # the pad collision box is originally 40 × 40 × 20 mm, 3.3 mm thicker than the visual (40 × 40 × 16.7 mm); made as thick as the visual
                g.size = [0.02, 0.02, TIP_HALF_THICK]
                g.pos = [0.0, 0.0, TIP_HALF_THICK]

    _shells(spec)

    # make the mass up to the official value: the difference goes to the base (the battery is in the base)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = spec.compile()
    extra = mass_kg - float(m0.body_subtreemass[m0.body("base").id])
    for g in base.geoms:
        if g.contype or g.conaffinity:
            if g.type == mujoco.mjtGeom.mjGEOM_MESH and not math.isnan(g.mass) and g.mass > 1:
                g.mass = g.mass + extra
                break

    # G5: lift, telescoping arm
    lift = spec.joint("joint_lift")
    _general(spec, "lift", LIFT_KP, LIFT_KV, P.LIFT["force_max_n"], "joint_lift")
    for n in ARM_JOINTS:
        spec.joint(n).damping = [ARM_JOINT_DAMPING, 0, 0]
    _general(spec, "arm", ARM_KP, ARM_KV, P.ARM["force_max_n"], "extend", trntype=mujoco.mjtTrn.mjTRN_TENDON)

    # G3, G4: servos
    for key, jname in DXL_JOINT.items():
        cfg = P.DXL[key]
        j = spec.joint(jname)
        j.range = list(cfg["range_rad"])
        j.damping = [cfg["damping"], 0, 0]               # originally 1 (wrist yaw 7): with 7 N·m·s/rad on the wrist yaw, 4.56 N·m turns only 0.65 rad/s
        torque = cfg["torque_max_nm"]
        kp = torque / SERVO_SATURATE_RAD
        _general(spec, key, kp, 0.0, torque, jname, ctrlrange=cfg["range_rad"])
    # gripper
    _general(spec, "gripper", GRIP_KP, GRIP_KV, GRIP_SLIDE_FORCE_MAX, "joint_gripper_slide", ctrlrange=(GRIP_CTRL[0], GRIP_CTRL[1] + 0.005))

    # cameras: vertical field of view and resolution of the official models
    for cam in spec.cameras:
        c = P.CAMERAS.get(cam.name)
        if c:
            cam.fovy = c["vfov_deg"]
            cam.resolution = list(c["resolution"])
    # servo damping is critical damping: needs the compiled rotational inertia (measured at the stowed posture qpos0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = spec.compile()
    d1 = mujoco.MjData(m1)
    mujoco.mj_forward(m1, d1)
    M = np.zeros((m1.nv, m1.nv))
    mujoco.mj_fullM(m1, d1, M)
    for key, jname in DXL_JOINT.items():
        dof = m1.jnt_dofadr[m1.joint(jname).id]
        a = spec.actuator(key)
        kp = a.gainprm[0]
        a.biasprm[:3] = [0.0, -kp, -2.0 * math.sqrt(kp * M[dof, dof])]
    # pad contact parameters: one set shared by the whole robot and the free-floating gripper (rubber grade of the material table, condim ≥ 4, Stretch exception priority 1)
    from roboaide.robots import hands
    hands.apply_pad_contact(spec, "stretch3")
    return spec

