"""Model patches of RB-Y1 (type A, version 1.2): loads the Menagerie original (in third_party, unchanged), fixes it item by item on
the MjSpec and returns the fixed MjSpec.

The items correspond to the model_gap of rby1a/specs.yaml:
  1 Wheel actuators: gain 1, command limit 3.14 rad/s → velocity actuators, command limit 15.708 rad/s per the official URDF, output
    limit derived from the wheel motor (see WHEEL_TORQUE); the original wheel joint damping of 5 N·m·s would eat 78 N·m at 15.7 rad/s,
    so it is removed; the collision geom becomes an ellipsoid concentric with the axle (rolls accurately).
  2 Rear support: originally meshes fixed to the base with friction 1 (a_base_0/1/2, dragged along the floor) → two real swivel
    casters (two DoF: swivel + rolling); position, wheel diameter and twin-wheel width measured from the official visual meshes
    (neither the official URDF nor the official MuJoCo model has caster links, and the written documentation says nothing).
  3 Actuators: all retuned per the official URDF. Joint ranges and torque limits as in the URDF; each joint = position loop (kp, kv)
    + feed-forward torque (gravity compensation, velocity feed-forward, impedance), and their sum is clipped together by the
    joint-level output limit (actfrcrange = URDF effort), consistent with "motor torque does not exceed the rating" on the real robot.
  4 Collision geoms: the collision meshes without a type in the original are fitted by MuJoCo as spheres (66 of them); they become
    convex hulls of each part. The capsule envelopes from the URDF (which lost their type in conversion and became spheres too) no
    longer collide.
  5 Gripper: in the original, the second finger of each hand is not rotated by 180° as in the official model, so the pads face
    outwards and the maximum opening is only 90 mm → rotated as in the official v1.2 model, opening 100 mm. The actuator changes from
    "position loop with kp 1500, limit 80 N (no source)" to the current-loop semantics of the real robot: position target + grip
    force limit (one-side normal force on a finger face 0-49 N, gripper section of specs.yaml).
  6 Sensors: two wrist six-axis force/torque sensors (at FT_sensor_R/L of the URDF; the whole gripper hangs below the sensor body,
    so the reading is the force between gripper and wrist); a head camera (the vendor provides no camera; this one is set by the
    project: field of view and resolution of the Intel RealSense D435 colour stream); a base IMU.
Materials from the table in src/robocare/physics/materials.py: aluminium shell (vendor: Exterior Materials Aluminum), solid rubber /
polyurethane drive wheels and casters, rubber pads.
"""

import json
import os
import warnings

import mujoco
import numpy as np
import yaml

from robocare.paths import THIRD_PARTY
from robocare.physics.serial_compile import compile_spec

SOURCE = os.path.join(THIRD_PARTY, "mujoco_menagerie/rainbow_robotics_rby1/rby1a_1.2.xml")
SPECS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "specs.yaml")


def specs():
    """This robot's specs.yaml: (the robot section, the gripper section plus pad_friction)."""
    with open(SPECS, encoding="utf-8") as stream:
        s = yaml.safe_load(stream)
    return s["robot"], dict(s["gripper"], pad_friction=s["pad_friction"])


SPEC, GRIP = specs()

# ---------------------------------------------------------------- joint table (all from the spec sheet, which takes them from the official URDF)
TORSO = [f"torso_{i}" for i in range(6)]
ARM = {side: [f"{side}_arm_{i}" for i in range(7)] for side in ("right", "left")}
HEAD = ["head_0", "head_1"]
GROUPS = dict(torso=TORSO, arm_right=ARM["right"], arm_left=ARM["left"], head=HEAD)


def joint_table():
    """name -> dict(range, effort, velocity, accel). The range of axis 1 of the left arm is negated (noted in the spec sheet)."""
    out = {}
    for name, j in SPEC["torso"]["joints"].items():
        out[name] = dict(
            range=list(j["range_rad"]),
            effort=float(j["effort"]),
            velocity=float(j["velocity"]),
            accel=float(j["accel"]),
        )
    for side in ("right", "left"):
        for k, j in SPEC["arm"]["joints"].items():
            lo, hi = j["range_rad"]
            if side == "left" and k == "arm_1":
                lo, hi = -hi, -lo
            out[f"{side}_{k}"] = dict(
                range=[lo, hi], effort=float(j["effort"]), velocity=float(j["velocity"]), accel=float(j["accel"])
            )
    h = SPEC["head"]
    for name, key in (("head_0", "pan"), ("head_1", "tilt")):
        # the URDF head torque is 1000 (a placeholder), so the original model's 7.3 N·m is used (status model); velocity 3.14
        # rad/s per the spec sheet; there is no official acceleration, so 10 as for the arms
        out[name] = dict(
            range=list(h["range_rad"][key]), effort=7.3, velocity=float(h["speed_rad_s"]["value"]), accel=10.0
        )
    return out


JOINTS = joint_table()

# ---------------------------------------------------------------- base
WHEEL_R = float(SPEC["base"]["wheel_radius_m"]["value"])  # 0.1
WHEEL_BASE = float(SPEC["base"]["wheel_base_m"]["value"])  # 0.53
WHEEL_VMAX = float(SPEC["base"]["wheel_max_speed_rad_s"]["value"])  # 15.708
WHEEL_AMAX = float(SPEC["base"]["wheel_max_accel_rad_s2"]["value"])  # 3.1416
# Wheel motors: official mechanical page RWH/LWH planetary gear, 200 W, 150 RPM (1.5 m/s). Torque is not published; derived as rated power ÷ rated speed: 200 / 15.708 = 12.7 N·m (derived)
WHEEL_TORQUE = 200.0 / WHEEL_VMAX
WHEEL_KV = 60.0  # velocity loop gain N·m/(rad/s): an error of 0.2 rad/s gives full torque
WHEEL_HALF_WIDTH = 0.025  # measured on the visual mesh: wheel width 50 mm
WHEEL_ROLL_TORQUE = 0.47  # 0.015 × static load of about 310 N per drive wheel (measured: 49% of the robot's weight is on the drive wheels) × 0.1 m
WHEEL_CRR = 0.015  # rolling resistance coefficient of the solid drive wheel tyres on a hard floor (materials.py: solid wheelchair tyres 0.015-0.03, low end for large wheels)

# The two rear swivel casters, measured on the visual meshes a_base_0 (axle bolt), a_base_1 (wheel), a_base_2 (fork):
#   wheel centre x = -0.277, z = 0.0375 (axle bolt centre); caster centres y = ±0.0845; each is a twin wheel, each wheel 27 mm wide,
#   inner and outer wheel centres 36 mm apart; wheel radius 0.0373 (lowest point 0.2 mm)
# The trail of the swivel axis cannot be seen in the mesh (the fork is drawn static); 20 mm as for common 75 mm twin-wheel casters (set by the project)
CASTER_X, CASTER_Y, CASTER_R = -0.277, 0.0845, 0.0373
CASTER_TRAIL = 0.020
CASTER_TWIN_DY, CASTER_TWIN_HALF = 0.018, 0.0135
CASTER_CRR = 0.025  # middle of the caster rolling resistance range [0.015, 0.035]
CASTER_PATCH = 0.004  # contact patch radius: a 27 mm wide polyurethane wheel on a hard floor presses a patch about 8 mm long (project estimate)
WHEEL_PATCH = 0.012  # 50 mm wide solid drive wheel tyre (project estimate)
CASTER_MASS = dict(
    fork=0.25, wheel=0.08
)  # a 75 mm twin polyurethane swivel caster weighs about 0.4 kg (catalogues of similar products); subtracted from the base mass, total mass unchanged

# ---------------------------------------------------------------- gripper
FINGER_STROKE = GRIP["opening_mm"][1] / 2000.0  # 0.05 m per finger
FINGER_SPEED = GRIP["finger_speed_mm_s"] / 1000.0  # 0.05 m/s (URDF); the official gripper drawing says 40 mm/s
GRIP_FORCE = list(GRIP["grip_force_n"])  # one-side normal force on a finger face [0, 49] N
# Position loop (imitates the servo's "position control under a current limit"): kp is so large that a position error of 1 mm gives
# the full 49 N, so when holding an object the grip force = the set limit, independent of the opening. With the original kp 1500, a
# 33 mm block got only 24.7-33 N (error × kp too small), short of the spec sheet limit.
FINGER_KP, FINGER_KV = 1.0e5, 600.0
# Added finger inertia: the servo has a 212.6:1 reduction, so the rotor inertia reflected through reduction and transmission onto the
# finger is large (the vendor does not publish the transmission; 1 kg equivalent, project estimate); it also keeps kp 1e5 stable
# (ω = √(kp/m) ≈ 310 rad/s: ω·dt 0.62 at the 2 ms step it was chosen for, 0.31 at the 1 ms step)
FINGER_ARMATURE = 1.0

# ---------------------------------------------------------------- gain tuning
SATURATE_RAD = (
    0.02  # at a position error of 0.02 rad (1.15°) the position loop outputs the full rated torque: kp = effort / 0.02
)
ZETA = 1.0  # kv is set for critical damping from the joint's equivalent inertia in a representative posture

MATERIAL = dict(shell="aluminium", wheel="rubber_wheel", pad="rubber", finger="aluminium")
SITES = dict(ee_right="ee_right", ee_left="ee_left", ft_right="ft_sensor_right", ft_left="ft_sensor_left")
CAMERA = dict(
    name="head_camera",
    model="Intel RealSense D435 (colour)",
    fovy_deg=42.5,
    fovx_deg=69.4,
    resolution=[1920, 1080],
    status="project_defined",
    note="the vendor provides no camera, only a mount; the camera model and mounting position are set by this project",
    basis=dict(
        fov="Intel D435 product brief RGB FOV 69.4 × 42.5 × 77° (±3°); the Intel product page says 69 × 42° (rounded)",
        resolution="Intel D435 product page / product brief: RGB up to 1920 × 1080, 30 fps; depth 1280 × 720, 87 × 58° (see depth)",
        mount="the official head (neck module, optional) is a two-axis pan-tilt unit with no published camera mount dimensions; mounted on "
        "top of the tilt head link_head_2 (x +0.02, z +0.07 m, facing forward), turning with head_0 / head_1; at the zero pose "
        "the optical centre is about 1.56 m above the floor. The position is set by the project; for a real mount change patch._sensors",
    ),
    depth=dict(
        model="Intel RealSense D435 (depth)",
        fovy_deg=58.0,
        fovx_deg=87.0,
        resolution=[1280, 720],
        range_m=[0.3, 3.0],
        status="project_defined",
        note="the depth stream of the same added D435: same pose and camera frame as colour, field of view of the depth sensor 87 × 58°; "
        "range: Intel's ideal range for the D435, 0.3 to 3 m (it returns values to about 10 m, with large errors beyond 3 to 4 m); the simulation gives ideal "
        "depth (no noise, no holes)",
        basis="Intel RealSense D400 series datasheet: D435 depth FOV 87° × 58°, 1280 × 720, Min-Z 0.28 m",
    ),
)


def _material(name):
    from robocare.physics import materials

    m = materials.MATERIALS[name]
    c = materials.contact_class(materials.contact_of(name))
    return m, c


def _set_material(geom, name, wheel_radius=None, crr=None, patch=None):
    """The same rules as materials.geom_attr: rolling friction of a wheel = Crr × radius; with a contact patch radius, torsional
    friction = μ × patch radius × 2/3; wheels have priority 1."""
    m, c = _material(name)
    roll = m["roll"] if wheel_radius is None else crr * wheel_radius
    tors = m["tors"] if patch is None else m["mu"] * patch * 2.0 / 3.0
    geom.friction = [m["mu"], tors, roll]
    geom.solref = [float(x) for x in c["solref"].split()]
    geom.solimp = [float(x) for x in c["solimp"].split()]
    if wheel_radius is not None:
        geom.condim = 6
        geom.priority = 1


def _all_bodies(spec):
    return [b for b in spec.bodies if b.name not in ("world", "")]


def load_source():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_file(SOURCE)
    for key in list(spec.keys):
        spec.delete(key)
    return spec


def _collision(spec):
    """Collision geoms: in the original, the geoms with meshes in the in-model-collision class have no type (sphere by default) and
    are fitted as spheres enclosing the whole part → they become mesh convex hulls; the capsule envelopes of the URDF (two size values,
    no mesh) no longer collide (kept as a reference in group 4). The visuals in group 2 are unchanged."""
    changed = dict(sphere_to_mesh=0, envelope_off=0)
    for body in _all_bodies(spec):
        for g in body.geoms:
            if g.contype == 0 and g.conaffinity == 0:
                continue
            if body.name == "base" or body.name.startswith("wheel_"):
                continue
            if g.meshname:
                if g.type != mujoco.mjtGeom.mjGEOM_MESH:
                    g.type = mujoco.mjtGeom.mjGEOM_MESH
                    changed["sphere_to_mesh"] += 1
                g.group = 3
                _set_material(g, MATERIAL["shell"])
            else:
                g.contype, g.conaffinity, g.group = 0, 0, 4
                g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
                changed["envelope_off"] += 1
    return changed


def _base(spec):
    """The base shell keeps the hull of a_base_3 (replaced by the fitted pieces in _hulls); collision and visual of a_base_0/1/2 (rear support: axle bolt, wheel, fork) are
    removed and replaced by real casters. Drive wheels: the collision geom becomes an ellipsoid concentric with the axle, the joint
    damping is removed."""
    base = spec.body("base")
    removed = []
    for g in list(base.geoms):
        if g.meshname in ("a_base_0", "a_base_1", "a_base_2"):
            removed.append((g.meshname, "collision" if g.contype or g.conaffinity else "visual"))
            spec.delete(g)
        elif g.meshname == "a_base_3" and (g.contype or g.conaffinity):
            g.group = 3
            _set_material(g, MATERIAL["shell"])
    for side in ("r", "l"):
        wb = spec.body(f"wheel_{side}")
        for g in list(wb.geoms):
            if g.contype or g.conaffinity:
                spec.delete(g)
        w = wb.add_geom(
            name=f"wheel_{side}_tire",
            type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
            size=[WHEEL_R, WHEEL_HALF_WIDTH, WHEEL_R],
            group=3,
            contype=1,
            conaffinity=1,
            mass=0,
        )
        _set_material(w, MATERIAL["wheel"], WHEEL_R, WHEEL_CRR, patch=WHEEL_PATCH)
        # The drive wheels use condim 3: an ellipsoid wheel with condim 6 (torsional and rolling friction) bounces when turning in
        # place (measured: right wheel speed jitters by 0.63 rad/s, off the ground half the time, a 2.0 rad/s command turns only 1.70);
        # with 3 it turns 1.975 and both wheels stay on the ground. Rolling resistance comes from dry friction of the wheel joint
        # instead: Crr × static wheel load × radius
        w.condim = 3
        j = spec.joint("right_wheel" if side == "r" else "left_wheel")
        j.damping, j.frictionloss, j.armature = [0.0, 0, 0], WHEEL_ROLL_TORQUE, 0.01
    return removed


def _casters(spec):
    """Two swivel casters: swivel joint (vertical axis through the top of the fork) + rolling joint (axle, CASTER_TRAIL behind the
    swivel axis). Each twin wheel is an ellipsoid; both turn about the same axle. Their mass is subtracted from the base."""
    base = spec.body("base")
    total = 0.0
    for side, sy in (("l", 1), ("r", -1)):
        swivel_x = (
            CASTER_X + CASTER_TRAIL
        )  # the swivel axis is in front of the wheel centre: driving forward the wheel trails behind (stable direction)
        fork = base.add_body(name=f"caster_{side}", pos=[swivel_x, sy * CASTER_Y, 0.0])
        fork.mass, fork.ipos = CASTER_MASS["fork"], [-CASTER_TRAIL / 2, 0, 0.055]
        fork.inertia, fork.explicitinertial = [3e-4, 3e-4, 2e-4], True
        fork.add_joint(
            name=f"caster_{side}_swivel",
            type=mujoco.mjtJoint.mjJNT_HINGE,
            axis=[0, 0, 1],
            damping=[0.02, 0, 0],
            frictionloss=0.02,
            armature=1e-4,
            limited=mujoco.mjtLimited.mjLIMITED_FALSE,
        )  # the original default class gives every joint a ±3.14 range; the casters must not have it
        # visuals: swivel seat, two fork plates (no collision)
        fork.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.028, 0.006],
            pos=[0, 0, 0.083],
            contype=0,
            conaffinity=0,
            group=2,
            rgba=[0.25, 0.25, 0.25, 1],
        )
        fork.add_geom(
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[0.012, 0.012],
            pos=[0, 0, 0.068],
            contype=0,
            conaffinity=0,
            group=2,
            rgba=[0.6, 0.6, 0.62, 1],
        )
        for dy in (-1, 1):
            fork.add_geom(
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.03, 0.002, 0.024],
                pos=[-CASTER_TRAIL, dy * 0.034, 0.05],
                contype=0,
                conaffinity=0,
                group=2,
                rgba=[0.6, 0.6, 0.62, 1],
            )
        # twin wheels: each turns about the axle on its own (twin casters swivel easily because the two wheels can turn in opposite directions instead of scrubbing on the floor)
        mw = CASTER_MASS["wheel"]
        for k, dy in enumerate((-CASTER_TWIN_DY, CASTER_TWIN_DY)):
            wheel = fork.add_body(name=f"caster_{side}_wheel{k}", pos=[-CASTER_TRAIL, dy, CASTER_R + 0.0002])
            # Inertial coordinates are relative to the wheel, whose origin is the axle.
            wheel.ipos = [0.0, 0.0, 0.0]
            wheel.mass, wheel.inertia, wheel.explicitinertial = (
                mw,
                [mw * CASTER_R**2 / 4, mw * CASTER_R**2 / 2, mw * CASTER_R**2 / 4],
                True,
            )
            wheel.add_joint(
                name=f"caster_{side}_roll{k}",
                type=mujoco.mjtJoint.mjJNT_HINGE,
                axis=[0, 1, 0],
                damping=[1e-4, 0, 0],
                armature=1e-4,
                limited=mujoco.mjtLimited.mjLIMITED_FALSE,
            )
            g = wheel.add_geom(
                name=f"caster_{side}_tire{k}",
                type=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
                size=[CASTER_R, CASTER_TWIN_HALF, CASTER_R],
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
            )
            _set_material(g, MATERIAL["wheel"], CASTER_R, CASTER_CRR, patch=CASTER_PATCH)
            wheel.add_geom(
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[CASTER_R, CASTER_TWIN_HALF],
                quat=[0.7071068, 0.7071068, 0, 0],
                contype=0,
                conaffinity=0,
                group=2,
                rgba=[0.86, 0.9, 0.62, 1],
            )
        total += CASTER_MASS["fork"] + 2 * mw
    base.mass = base.mass - total
    return total


def _rebuild_gripper(spec, side):
    """Hangs the whole gripper below the wrist force/torque sensor body (URDF: link_*_arm_6 → FT_sensor at z = -0.1087); the second
    finger is rotated by 180° about z as in the official v1.2 model. Keep the original z positions of the housing and fingers."""
    s = side[0]
    arm6 = spec.body(f"link_{side}_arm_6")
    old = {n: spec.body(n) for n in (f"EE_BODY_{s.upper()}", f"ee_finger_{s}1", f"ee_finger_{s}2")}
    keep = {}
    for n, b in old.items():
        keep[n] = dict(
            pos=list(b.pos),
            mass=b.mass,
            ipos=list(b.ipos),
            iquat=list(b.iquat),
            inertia=list(b.inertia),
            fullinertia=list(b.fullinertia),
            geoms=[
                dict(
                    meshname=g.meshname,
                    material=g.material,
                    contype=g.contype,
                    conaffinity=g.conaffinity,
                    group=g.group,
                )
                for g in b.geoms
            ],
        )
    for n, b in old.items():
        spec.delete(b)
    ft_z = -0.1087
    ft = arm6.add_body(name=f"ft_sensor_{side}", pos=[0, 0, ft_z])
    ft.ipos = [0.0, 0.0, 0.0]
    ft.mass, ft.inertia, ft.explicitinertial = 1e-3, [1e-7, 1e-7, 1e-7], True
    ft.add_site(name=SITES[f"ft_{side}"], pos=[0, 0, 0], size=[0.01, 0, 0], group=4)
    made = {}
    for n, k in keep.items():
        pos = list(np.array(k["pos"]) - [0, 0, ft_z])
        # The source mirrors the left anchors. Both rebuilt hands use the same pad orientations
        # and outward slide directions, so finger 1 starts at +3 mm and finger 2 at -3 mm on both.
        if "finger" in n:
            pos[0] = abs(pos[0]) if n.endswith("1") else -abs(pos[0])
        quat = [1, 0, 0, 0]
        if n.endswith("2"):
            quat = [0, 0, 0, 1]  # official v1.2: the second finger is rotated by 180° about z
        b = ft.add_body(name=n, pos=pos, quat=quat)
        b.mass, b.ipos, b.iquat, b.explicitinertial = k["mass"], k["ipos"], k["iquat"], True
        if any(k["fullinertia"]) and not np.isnan(k["fullinertia"]).any():
            b.fullinertia = k["fullinertia"]
        else:
            b.inertia = k["inertia"]
        for gi, gd in enumerate(k["geoms"]):
            g = b.add_geom(
                meshname=gd["meshname"],
                type=mujoco.mjtGeom.mjGEOM_MESH,
                material=gd["material"],
                contype=gd["contype"],
                conaffinity=gd["conaffinity"],
                group=gd["group"],
            )
            if gd["contype"] or gd["conaffinity"]:
                g.group = 3
                if "finger" in n:
                    g.condim = 4
                    _set_material(g, MATERIAL["pad"] if gd["meshname"] == "EE_FINGER_0" else MATERIAL["finger"])
                else:
                    _set_material(g, MATERIAL["shell"])
        made[n] = b
    # finger joints: stroke 0-0.05 m per finger, 0 closed, -0.05 open (Menagerie's sign: outwards is negative for both fingers)
    for k in (1, 2):
        b = made[f"ee_finger_{s}{k}"]
        b.add_joint(
            name=f"gripper_finger_{s}{k}",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[-1, 0, 0],
            range=[-FINGER_STROKE, 0],
            limited=mujoco.mjtLimited.mjLIMITED_TRUE,
            damping=[5.0, 0, 0],
            armature=FINGER_ARMATURE,
        )
    # end effector (tool centre): between the two fingertips, 12 mm back from the foremost fingertip (same convention as the grasp
    # frame in hands.py). The foremost point of the finger mesh is at z = -0.0605 in the finger frame
    tip = keep[f"ee_finger_{s}1"]["pos"][2] - ft_z - 0.0605
    ft.add_site(name=SITES[f"ee_{side}"], pos=[0, 0, tip + 0.012], size=[0.008, 0, 0], group=4)
    return made


def _gripper_actuators(spec, side):
    s = side[0]
    eq = spec.add_equality(
        name=f"{side}_finger", type=mujoco.mjtEq.mjEQ_JOINT, name1=f"gripper_finger_{s}1", name2=f"gripper_finger_{s}2"
    )
    eq.data[:5] = [0, 1, 0, 0, 0]
    a = spec.add_actuator(name=f"{side}_finger_act", target=f"gripper_finger_{s}1", trntype=mujoco.mjtTrn.mjTRN_JOINT)
    a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
    a.gainprm[0] = FINGER_KP
    a.biasprm[:3] = [0, -FINGER_KP, -FINGER_KV]
    a.ctrllimited, a.ctrlrange = True, [-FINGER_STROKE, 0.0]
    # the two fingers are coupled by an equality constraint: the actuator force F acts on the first finger, and when holding an
    # object the normal force on each finger face = F / 2. Output limit = 2 × grip force limit
    a.forcelimited, a.forcerange = True, [-2 * GRIP_FORCE[1], 2 * GRIP_FORCE[1]]
    spec.add_exclude(bodyname1=f"ee_finger_{s}1", bodyname2=f"ee_finger_{s}2")
    for k in (1, 2):
        spec.add_exclude(bodyname1=f"EE_BODY_{s.upper()}", bodyname2=f"ee_finger_{s}{k}")


def _joints_and_actuators(spec):
    """Joint ranges and output limits per the URDF; two actuators per joint: <joint>_pos (position loop) and <joint>_ff (feed-forward
    torque: gravity and Coriolis compensation, velocity feed-forward, impedance). Their sum is clipped by the joint-level output limit
    (actfrcrange = URDF effort).
    Gravity compensation does not use MuJoCo's body gravcomp: it also produces an upward force on the base free joint (a free joint
    has no output limit; measured to lighten the 131 kg robot by 646 N); instead the controller computes it from qfrc_bias every step
    and outputs it through the feed-forward actuator."""
    for a in list(spec.actuators):
        spec.delete(a)
    for eq in list(spec.equalities):
        spec.delete(eq)
    for name, j in JOINTS.items():
        js = spec.joint(name)
        js.range = list(j["range"])
        js.limited = mujoco.mjtLimited.mjLIMITED_TRUE
        js.actfrclimited, js.actfrcrange = mujoco.mjtLimited.mjLIMITED_TRUE, [-j["effort"], j["effort"]]
        js.damping = [
            0.5,
            0,
            0,
        ]  # Menagerie has 5 everywhere; there is no official viscous damping for harmonic-drive joints, so a little is kept (status model)
    for w in ("left_wheel", "right_wheel"):
        a = spec.add_actuator(name=f"{w}_act", target=w, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = WHEEL_KV
        a.biasprm[:3] = [0, 0, -WHEEL_KV]
        a.ctrllimited, a.ctrlrange = True, [-WHEEL_VMAX, WHEEL_VMAX]
        a.forcelimited, a.forcerange = True, [-WHEEL_TORQUE, WHEEL_TORQUE]
    for name, j in JOINTS.items():
        a = spec.add_actuator(name=f"{name}_pos", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype, a.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_AFFINE
        # the target includes the converted feed-forward and can slightly exceed the joint range; the range is kept by the joint's
        # own limits and the controller's clipping
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
        a.forcelimited, a.forcerange = True, [-j["effort"], j["effort"]]
        f = spec.add_actuator(name=f"{name}_ff", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        f.gaintype, f.biastype = mujoco.mjtGain.mjGAIN_FIXED, mujoco.mjtBias.mjBIAS_NONE
        f.gainprm[0] = 1.0
        f.ctrllimited, f.ctrlrange = True, [-j["effort"], j["effort"]]


def _tune(spec):
    """kp = effort / SATURATE_RAD; kv = 2ζ√(kp·I), I the joint's equivalent inertia in the tucked posture (mass matrix diagonal + armature)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = compile_spec(spec)
    d = mujoco.MjData(m)
    for name, q in HOME.items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    gains = {}
    for name, j in JOINTS.items():
        dof = m.jnt_dofadr[m.joint(name).id]
        inertia = float(M[dof, dof])
        kp = j["effort"] / SATURATE_RAD
        kv = 2 * ZETA * np.sqrt(kp * inertia)
        a = spec.actuator(f"{name}_pos")
        a.gainprm[0] = kp
        a.biasprm[:3] = [0, -kp, -kv]
        gains[name] = dict(kp=round(kp, 1), kv=round(float(kv), 2), inertia=round(inertia, 4))
    return gains


def _sensors(spec):
    for side in ("right", "left"):
        site = SITES[f"ft_{side}"]
        spec.add_sensor(
            name=f"ft_{side}_force", type=mujoco.mjtSensor.mjSENS_FORCE, objtype=mujoco.mjtObj.mjOBJ_SITE, objname=site
        )
        spec.add_sensor(
            name=f"ft_{side}_torque",
            type=mujoco.mjtSensor.mjSENS_TORQUE,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=site,
        )
    base = spec.body("base")
    base.add_site(name="imu", pos=[0, 0, 0.25], size=[0.01, 0, 0], group=4)
    spec.add_sensor(name="imu_gyro", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu")
    spec.add_sensor(
        name="imu_acc", type=mujoco.mjtSensor.mjSENS_ACCELEROMETER, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="imu"
    )
    # head camera (set by the project): on top of the tilt head's cylinder, facing forward (+x). A MuJoCo camera looks along -z with +y up: rotate -90° about y, then -90° about z
    head = spec.body("link_head_2")
    cam = head.add_body(name="head_cam_body", pos=[0.02, 0.0, 0.07])
    cam.ipos = [0.0, 0.0, 0.0]
    cam.mass, cam.inertia, cam.explicitinertial = 0.072, [5e-6, 4e-5, 4e-5], True
    cam.add_geom(
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=[0.0125, 0.045, 0.0125],
        contype=0,
        conaffinity=0,
        group=2,
        rgba=[0.15, 0.15, 0.16, 1],
    )
    cam.add_camera(
        name=CAMERA["name"],
        pos=[0.0125, 0, 0],
        quat=[0.5, 0.5, -0.5, -0.5],
        fovy=CAMERA["fovy_deg"],
        resolution=CAMERA["resolution"],
    )
    # the depth stream of the same device: its origin (the left infrared imager) is 15 mm to the right of the colour lens (the camera looks along +x of this body, so right is -y)
    cam.add_camera(
        name="head_depth",
        pos=[0.0125, -0.015, 0],
        quat=[0.5, 0.5, -0.5, -0.5],
        fovy=CAMERA["depth"]["fovy_deg"],
        resolution=CAMERA["depth"]["resolution"],
    )


# Tucked posture (for driving): the zero pose (torso upright, arms hanging) with the elbows bent 0.3 rad; hands and grippers stay
# within the base outline (measured outline 663 × 580 mm, the same as at the zero pose)
HOME = {n: 0.0 for n in JOINTS}
HOME.update(right_arm_3=-0.3, left_arm_3=-0.3)
GAINS = {}


# Pairs that never come within 2 mm anywhere in the joint limits, excluded so they cost no narrow-phase work. Evidence: self-collision
# sweep (random poses with every joint uniform in its range, a grid over the joints between the two
# bodies, local search from the closest poses), minimum distance between the pair's collision geoms:
#   link_head_2 - link_torso_5 48.5 mm, link_torso_2 - link_torso_5 19.6 mm, link_torso_3 - link_torso_5 38.7 mm
#   (selfsweep rby1a --n 20000 --margin 2 on the refitted geometry; n = 6000 before the refit gave 48.5 / 19.5 / 38.7).
# Not excluded: link_left_arm_1 / link_right_arm_1 - link_torso_5 (minimum 1.33 mm, under the 2 mm margin, at arm_0 about 2.2 rad and
# arm_1 at its limit ±0.0175 rad).
SWEEP_EXCLUDES = (("link_head_2", "link_torso_5"), ("link_torso_2", "link_torso_5"), ("link_torso_3", "link_torso_5"))


def _self_excludes(spec):
    """Pairs of links that already overlap at the zero pose and in the tucked posture (not parent and child; their hulls overlap near
    the joint) are excluded from contact, and the pairs the self-collision sweep found never closer than 2 mm (SWEEP_EXCLUDES).
    Returns the pairs added."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = compile_spec(spec)
    d = mujoco.MjData(m)
    pairs = set()
    for pose in ({}, HOME):
        mujoco.mj_resetData(m, d)
        for name, q in pose.items():
            d.qpos[m.jnt_qposadr[m.joint(name).id]] = q
        mujoco.mj_forward(m, d)
        for i in range(d.ncon):
            c = d.contact[i]
            b1, b2 = m.body(m.geom_bodyid[c.geom1]).name, m.body(m.geom_bodyid[c.geom2]).name
            if b1 and b2 and c.dist < 0.002:
                pairs.add(tuple(sorted((b1, b2))))
    pairs |= {tuple(sorted(p)) for p in SWEEP_EXCLUDES}
    for a, b in sorted(pairs):
        spec.add_exclude(bodyname1=a, bodyname2=b)
    return sorted(pairs)


REPORT = {}

# ---------------------------------------------------------------- collision pieces fitted to the look
# The gripper fingers (except the pads), gripper housings, wrist links arm_4 / arm_5 and the base shell collide with pieces fitted to
# their visual meshes (hulls/: convex OBJ pieces in the body frame, plus exact primitives listed in the fit manifest (collision.npz meta), which also holds
# the fit numbers and verdicts): the single hull of each mesh stood out of the look by
# 6 mm (fingers) to 146 mm (base: the hull spanned the rear tower and the deck in front of it). The fingers' pieces are inscribed
# (0.5 mm inside the look); the pads (mesh EE_FINGER_0) keep their own hull: hands.py finds them by that name. Pieces are named
# <body>_cNN (hulls first, then primitives). Limit pieces per link to keep collision queries small.
# The open shells torso_5 and base (their insides open to the outside through grilles, the underside and the caster bays, all
# wider than 10 mm, so design openings: nothing collides inside them) are wall pieces (rby1a_fit.octree_fit, ~500 pieces each);
# fit standard first, speed is a later pass. Links standing out 5-8 mm are recorded exceptions (the fit manifest, specs collision_shapes).
# Speed pass: neighbouring pieces merged while every judge gate holds (the base:
# wall slabs through its shell walls, then merged); links within 5 mm stay within 5 mm on the official and the dense judge, recorded
# exceptions within 0.2 mm of their deterministic dense judge numbers (fixed seeds, >= 100k samples per
# face class) and within 8 mm on the official judge. Numbers per stem in the fit manifest "speed".
HULLS = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "hulls"
)  # virtual folder: the OBJ pieces are members "hulls/<f>.obj"
PACK = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "collision.npz"
)  # of this file (src/robocare/robots/meshpack.py), whose
# meta is the fit manifest (manifest())


def manifest():
    """The fit manifest {stem: dict(files, bodies, keep, prims, speed, ...)} stored with the pieces (a fresh copy), or None."""
    from robocare.robots import meshpack

    m = meshpack.meta(PACK) if os.path.exists(PACK) else None
    return None if m is None else json.loads(json.dumps(m))


PRIM_TYPES = dict(
    box=mujoco.mjtGeom.mjGEOM_BOX,
    cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER,
    capsule=mujoco.mjtGeom.mjGEOM_CAPSULE,
    ellipsoid=mujoco.mjtGeom.mjGEOM_ELLIPSOID,
)


def _hulls(spec):
    """Replaces the colliding mesh hulls of the bodies in the fit manifest (collision.npz meta) by the fitted pieces (same contact material and condim as
    the geoms they replace; no mass: the bodies keep their own inertial). Returns {body: [hulls removed, pieces added]}."""
    from robocare.robots import meshpack

    man = manifest()
    if not man:
        return {}
    out = {}
    for stem, rec in sorted(man.items()):
        meshes = []
        for f in rec.get("files", []):
            name = "rby1a_" + f[:-4]
            if spec.mesh(name) is None:
                meshpack.add_mesh(
                    spec, name, os.path.join(HULLS, f), inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX
                )
            meshes.append(name)
        for bn in rec["bodies"]:
            body = spec.body(bn)
            finger = bn.startswith("ee_finger")
            wheel = bn.startswith(
                "wheel_"
            )  # drive wheel: the rolling ellipsoid (wheel_x_tire) stays, resized (role "tire")
            drop = [
                g
                for g in body.geoms
                if (g.contype or g.conaffinity) and g.meshname not in rec["keep"] and g.name != f"{bn}_tire"
            ]
            for g in drop:
                spec.delete(g)
            geoms = [
                body.add_geom(
                    name=f"{bn}_c{k:02d}",
                    type=mujoco.mjtGeom.mjGEOM_MESH,
                    meshname=name,
                    group=3,
                    contype=1,
                    conaffinity=1,
                    mass=0,
                )
                for k, name in enumerate(meshes)
            ]
            for g in geoms:
                _set_material(g, MATERIAL["finger"] if finger else (MATERIAL["wheel"] if wheel else MATERIAL["shell"]))
                g.condim = 4 if finger else 3
            for k, pr in enumerate(
                rec.get("prims", []), start=len(meshes)
            ):  # exact primitives (body frame): box, cylinder, capsule
                size = pr["size"] + [0.0] * (3 - len(pr["size"]))
                if pr.get("role") == "tire":
                    tire = [g for g in body.geoms if g.name == f"{bn}_tire"][0]
                    r = float(tire.size[0])  # the rolling radius stays the specced 0.1 m; the fit sets width and centre
                    tire.size, tire.pos = [r, size[1], r], pr["pos"]
                    continue
                g = body.add_geom(
                    name=f"{bn}_c{k:02d}",
                    type=PRIM_TYPES[pr["kind"]],
                    size=size,
                    pos=pr["pos"],
                    quat=pr.get("quat", [1.0, 0.0, 0.0, 0.0]),
                    group=3,
                    contype=1,
                    conaffinity=1,
                    mass=0,
                )
                _set_material(g, MATERIAL["finger"] if finger else MATERIAL["shell"])
                g.condim = 4 if finger else 3
                geoms.append(g)
            out[bn] = [len(drop), len(geoms)]
    return out


# ---------------------------------------------------------------- completing the shell collision geoms
# Visual against collision geoms, body by body. The added collision geoms have no mass (mass=0; these bodies all declare an inertial);
# their names end in _shell.
#   head camera (the D435 added by the project): only a visual box, no collision geom (the visual sticks out 45 mm) → a box of the same size
#   drive wheels: the collision geom is an ellipsoid concentric with the axle (to roll accurately with a single contact point on the floor);
#     the square shoulders on both sides of the tyre stick out 14 mm → a cylinder concentric with the axle, the tyre's full width,
#     0.8 mm smaller than the wheel radius: it covers the tyre to within 1 mm (contact-link limit for wheels; with
#     3 mm the tread edges were 2.7 mm recessed) and stays 0.7 mm above level floor while driving (measured: driving, turning in place,
#     arcs and reversing on the empty floor, minimum 0.7 mm, no floor contact), so the floor still touches only the ellipsoid; it
#     makes contact when tilted or riding over a threshold or an object on the floor (as a real tyre's shoulder does).
#     The tyre is not the cylinder alone: its line contact scrubs when turning in place (measured: a 2.0 rad/s turn command reached
#     0.92 rad/s against 1.31 with the ellipsoid; with cylinder caster tyres as well the robot did not turn at all)
#   swivel casters: the fork's visual geoms (two plates, swivel seat, post) have no collision geom → a collision geom of the same shape
#     for each (one box around both plates capped the gap the wheels turn in: 22 mm); the two small wheels as above, a cylinder 0.8 mm smaller than the wheel radius (0.3 mm above level floor while
#     driving: the caster ellipsoids sink 0.5 mm under load)
WHEEL_SHOULDER_INSET = 0.0008
CASTER_SHOULDER_INSET = 0.0008
_AXIS_Y = [0.7071068, 0.7071068, 0.0, 0.0]  # turns the cylinder axis (z) to y: the axle direction


def _shells(spec):
    cam = spec.body("head_cam_body")
    vis = [g for g in cam.geoms if g.type == mujoco.mjtGeom.mjGEOM_BOX][0]
    g = cam.add_geom(
        name="head_cam_shell",
        type=mujoco.mjtGeom.mjGEOM_BOX,
        size=list(vis.size),
        pos=list(vis.pos),
        group=3,
        contype=1,
        conaffinity=1,
        mass=0,
    )
    _set_material(g, MATERIAL["shell"])
    for side in ("r", "l"):
        if f"wheel_{side}" not in REPORT.get(
            "hulls", {}
        ):  # (fitted wheels: hub cylinder, tyre wedges, the narrowed rolling ellipsoid)
            g = spec.body(f"wheel_{side}").add_geom(
                name=f"wheel_{side}_shoulder_shell",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[WHEEL_R - WHEEL_SHOULDER_INSET, WHEEL_HALF_WIDTH, 0],
                quat=_AXIS_Y,
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
            )
            _set_material(g, MATERIAL["wheel"])
            g.condim = 3
        fork = spec.body(f"caster_{side}")
        for k, dy in enumerate(
            (-1, 1)
        ):  # the two fork plates, the swivel seat and the post: exactly their visual geoms
            g = fork.add_geom(
                name=f"caster_{side}_plate{k}_shell",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[0.03, 0.002, 0.024],
                pos=[-CASTER_TRAIL, dy * 0.034, 0.05],
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
            )
            _set_material(g, MATERIAL["shell"])
        for nm, size, z in (("seat", [0.028, 0.006], 0.083), ("post", [0.012, 0.012], 0.068)):
            g = fork.add_geom(
                name=f"caster_{side}_{nm}_shell",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=size,
                pos=[0, 0, z],
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
            )
            _set_material(g, MATERIAL["shell"])
        for k in range(2):
            g = spec.body(f"caster_{side}_wheel{k}").add_geom(
                name=f"caster_{side}_tire{k}_shoulder_shell",
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[CASTER_R - CASTER_SHOULDER_INSET, CASTER_TWIN_HALF, 0],
                quat=_AXIS_Y,
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
            )
            _set_material(g, MATERIAL["wheel"])
            g.condim = 3


def build():
    """The fixed whole-robot MjSpec. Root body base (with free joint world_j), ready for MjSpec.attach into a scene."""
    spec = load_source()
    REPORT["collision"] = _collision(spec)
    REPORT["removed_rear_support"] = _base(spec)
    REPORT["caster_mass"] = _casters(spec)
    for side in ("right", "left"):
        _rebuild_gripper(spec, side)
    REPORT["hulls"] = _hulls(spec)
    _joints_and_actuators(spec)
    for side in ("right", "left"):
        _gripper_actuators(spec, side)
    _sensors(spec)
    _shells(spec)
    REPORT["self_excludes"] = _self_excludes(spec)
    GAINS.update(_tune(spec))
    REPORT["gains"] = dict(GAINS)
    # pad contact parameters: one set shared by the whole robot and the free-floating gripper (rubber grade of the material table, priority 0, condim ≥ 4)
    from robocare.robots import hands

    hands.apply_pad_contact(spec, "rby1a")
    from robocare.physics.model import (
        copy_options,  # the room's engine options for a standalone compile (the vendor file has implicitfast, impratio 10, noslip 3)
    )

    copy_options(spec)
    return spec
