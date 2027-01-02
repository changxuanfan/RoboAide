"""Model patches of TIAGo++ with the omnidirectional base. The original third_party/mujoco_menagerie/pal_tiago_dual (Apache-2.0) is
not changed; it is loaded and patched here.

tiago_dual/specs.yaml is the basis of the numbers; each item of its model_gap corresponds to one patch here (see PATCHES).
Manufacturer numbers used beyond the patches (official URDF, controller configuration) are in VENDOR, each with its source. Numbers
set by the project (no official value) are in PROJECT, with the reason.

    build() -> mujoco.MjSpec      the whole robot, root body base (with free joint reference), can be attached to a scene directly
    scene(extra_world="")         a small model of a floor plus this robot (engine settings = PHYSICS of src/robocare/physics/model.py), for tests
"""

import os
import warnings

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

# ====================================================================================================
# TIAGo++ collision geometry, run-time part: the vendor model's meshes and the convex pieces stored in hulls/.

HERE = os.path.dirname(os.path.abspath(__file__))
from robocare.paths import THIRD_PARTY
from robocare.physics.serial_compile import compile_spec
from robocare.robots import cameras, meshpack

MENAGERIE = os.path.join(THIRD_PARTY, "mujoco_menagerie/pal_tiago_dual")
HULLS = os.path.join(HERE, "hulls")
# The OBJ pieces of hulls/ and fit/ are kept in one archive, collision.npz (unchanged file bytes, members "hulls/<f>.obj" and
# "fit/<f>.obj"); MuJoCo reads them from memory under their old paths (src/robocare/robots/meshpack.py).
PACK = os.path.join(HERE, "collision.npz")


def _pack():
    return meshpack.load(PACK)


# mesh name -> (coacd threshold, maximum number of pieces), or ("voxel", voxel edge length, filled-area target).
# For arm links 2-5 and the lift torso, coacd with up to 20 pieces still leaves 8-17% of the area filled in by more than 5 mm (with
# the threshold lowered to 0.01 a single part takes more than 15 minutes without a result), so voxel_decompose is used: voxelise,
# cluster by k-means, take the hull of each cluster, and split the most filled clusters in two repeatedly until the filled area of
# the whole part is ≤ the target (2%, leaving 1% margin for the sampling in the check)
DECOMPOSE = {"torso_lift_dual_arm": ("voxel", 0.004, 0.02)}
for _side in ("left", "right"):
    DECOMPOSE[f"arm_{_side}_1"] = (0.03, 8)
    for _k in range(2, 6):
        DECOMPOSE[f"arm_{_side}_{_k}"] = ("voxel", 0.0025, 0.02)
# base shell: ("shell", voxel edge length, filled target, probe sphere diameter, maximum number of pieces). Solid = where a sphere of
# 40 mm diameter would be stopped by the shell; the voxel convex decomposition is made from that, and checked voxel by voxel
DECOMPOSE["base_link"] = ("shell", 0.004, 0.02, 0.04, 200)
DECOMPOSE["torso_fix"] = ("voxel", 0.003, 0.02)
DECOMPOSE["sick_tim551"] = ("voxel", 0.002, 0.02)
DECOMPOSE["gripper_left_finger_link"] = (0.03, 12)
DECOMPOSE["gripper_right_finger_link"] = (0.03, 12)

# Collision refit: body -> file stem in fit/. Each body's collision is replaced by the convex pieces fit/<stem>_fNN.obj
# (vertices in the body frame), fitted straight from the body's visible meshes by the project's fitting tool (tiago_fit, not published) (fit_merge:
# small k-means patches of the look's surface, merged neighbour by neighbour while the merged hull stands out of the look by no more
# than the target; open loops of the vendor meshes up to 10 mm across are capped first, larger openings stay open). Fingers (and the wheel hubs, the base)
# use its voxel mode instead: hulls of the look's own solid voxels (fingers: 0.5 mm voxels, two layers in, the flat grasp face
# 0.5 mm in), so they sit inside the look (finger gate: recess <= 2 mm, protrusion <= 0.5 mm). The body's earlier colliding meshes (the
# DECOMPOSE pieces above or the visual mesh's own hull) stop colliding; colliding primitives (the base's column box, the cylinders
# of link 7 and the force sensor) are kept. Both hands use the same finger files (identical meshes and frames).
FIT = os.path.join(HERE, "fit")
FIT_BODIES = {}
for _side in ("left", "right"):
    FIT_BODIES[f"gripper_{_side}_left_finger_link"] = "finger_left"
    FIT_BODIES[f"gripper_{_side}_right_finger_link"] = "finger_right"
    for _k in (1, 2, 3, 4, 5, 6):
        FIT_BODIES[f"arm_{_side}_{_k}_link"] = f"arm_{_side}_{_k}"
    FIT_BODIES[f"wrist_ft_{_side}_link"] = f"wrist_ft_{_side}"
FIT_BODIES["torso_lift_link"] = "torso_lift"
FIT_BODIES["head_1_link"] = "head_1"
FIT_BODIES["head_2_link"] = "head_2"
FIT_BODIES["base"] = "base"

# Contact exclusions between bodies that cannot touch (they only save collision work). Evidence: the
# self-collision sweep (the project's selfsweep tool, not published) (20000 random postures over every joint range incl. suspension travel):
# the smallest distance of each pair stays >= 2 mm.
SELF_EXCLUDE = [("base", f"wheel_{w}_link") for w in ("front_left", "front_right", "rear_left", "rear_right")]
for _side in ("left", "right"):
    SELF_EXCLUDE += [
        (f"arm_{_side}_5_link", f"wrist_ft_{_side}_link"),
        (f"arm_{_side}_1_link", f"arm_{_side}_3_link"),
        (f"arm_{_side}_3_link", "torso_lift_link"),
    ]
SELF_EXCLUDE.append(("head_2_link", "torso_lift_link"))


def _model():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return compile_spec(mujoco.MjSpec.from_file(os.path.join(MENAGERIE, "tiago_dual.xml")))


def hull_files(name):
    return [
        os.path.join(HULLS, f)
        for f in meshpack.listdir(_pack(), HULLS)
        if f.startswith(name + "_c") and f.endswith(".obj")
    ]


SIDES = ("left", "right")
# the order in the official mobile_base_controller.yaml is front left, rear left, front right, rear right (ordered front to back
# here)
WHEELS = ("front_left", "front_right", "rear_left", "rear_right")

# ------------------------------------------------------------------------------------------------ manufacturer numbers (with sources)
U_BASE = "omni_base_robot/omni_base_description/urdf/base/base.urdf.xacro (humble-devel)"
U_WHEEL = "omni_base_robot/omni_base_description/urdf/wheels/wheel.urdf.xacro"
U_ARM = "tiago_robot/tiago_description/urdf/arm/arm.urdf.xacro"
U_WRIST = "tiago_robot/tiago_description/urdf/arm/wrist.urdf.xacro"
U_HEAD = "tiago_robot/tiago_description/urdf/head/head.urdf.xacro"
U_TORSO = "tiago_dual_robot/tiago_dual_description/urdf/torso/torso_dual.urdf.xacro"
U_GRIP = "pal_gripper/pal_gripper_description/urdf/gripper.urdf.xacro"
VENDOR = dict(
    wheel_radius=(0.0762, U_BASE),
    wheel_separation=(0.44715, U_BASE + "; the same in mobile_base_controller.yaml"),
    wheel_pair_separation=(0.488, U_BASE + " (wheelbase, front to rear)"),
    wheel_torque_nm=(6.0, U_BASE + " wheel_torque, transmission ratio 1.0 (wheel.ros2_control.xacro)"),
    wheel_hub_mass=(0.70767, U_WHEEL),
    torso_effort_n=(2000.0, U_TORSO),
    torso_velocity=(0.07, U_TORSO + "; spec sheet published 0.05"),
    torso_damping=(1000.0, U_TORSO),
    head_effort=({"head_1_joint": 5.197, "head_2_joint": 2.77}, U_HEAD),
    head_velocity=(3.0, U_HEAD),
    arm_effort=({1: 43.0, 2: 43.0, 3: 26.0, 4: 26.0, 5: 3.0, 6: 6.6, 7: 6.6}, U_ARM + ", " + U_WRIST),
    arm_velocity=({1: 1.95, 2: 1.95, 3: 2.35, 4: 2.35, 5: 1.95, 6: 1.76, 7: 1.76}, U_ARM + ", " + U_WRIST),
    arm_3_range_deg=(
        (-45.0, 225.0),
        U_ARM + ": the same on both sides of the dual-arm version (depends only on tiago_dual, not on reflect)",
    ),
    arm_5_mass=(0.9359143689, U_WRIST + " (wrist-2017)"),
    arm_6_mass=(0.30275767222, U_WRIST),
    gripper_effort_n=(16.0, U_GRIP + "; upper grip_force_n in the gripper section of specs.yaml"),
    gripper_velocity=(0.05, U_GRIP),
    gripper_mass=(0.8, "docs.pal-robotics.com SDK 23.12 end effector page: Weight 800 g"),
    mass_total=(95.0, "mass_kg in specs.yaml (published)"),
    suspension_mass=(1.2879, U_WHEEL + " suspension_link"),
    base_link=(
        34.047,
        (0.0026742, 0.00027459, 0.086363),
        (0.22777, 0.29991, 0.46036),
        U_BASE + "; centre of mass relative to the URDF base_link (at wheel centre height)",
    ),
    torso_fixed_link=(14.0136, (0.02435, -0.00464, 0.15900), (0.383411, 0.405773, 0.076998), U_TORSO),
    torso_lift_link=(9.594213, (0.04361, -0.00116, -0.17334), (0.326395, 0.235332, 0.176168), U_TORSO),
)

# Suspension (travel, stiffness and damping are not published; derived, status derived):
#   travel: the underside of the base shell is 26 mm above the floor and must keep ≥ 14 mm clearance when fully compressed, so from
#     the static position it can compress at most 12 mm more; the static compression is taken as 0.4 of the travel (within 1/3-1/2)
#     → travel = 20 mm, static = 8 mm (it can still extend 8 mm downwards, keeping contact over a dip or with one wheel unloaded)
#   stiffness k: sprung mass per corner = (95 − 4 × unsprung 2.27 kg) / 4 = 21.5 kg, static load 210.8 N / 8 mm = 26.3 kN/m
#   damping c: damping ratio 0.6, c = 2 · 0.6 · √(k · 21.5) = 902 N·s/m
_UNSPRUNG = 1.2879 + 0.70767 + 9 * 0.03
_SPRUNG = (95.0 - 4 * _UNSPRUNG) / 4
SUSPENSION = dict(travel_m=0.020, static_m=0.008, damping_ratio=0.6, sprung_kg=_SPRUNG, k=_SPRUNG * 9.81 / 0.008)
SUSPENSION["c"] = 2 * SUSPENSION["damping_ratio"] * float(np.sqrt(SUSPENSION["k"] * _SPRUNG))
# ------------------------------------------------------------------------------------------------ numbers set by the project (no official value)
PROJECT = dict(
    # Joint drives: PAL's joint trajectory controllers use a position interface (p, i, d are all 0 in the controller); the position loop
    # is in the motor drivers and its gains are not published. The drivers are modelled as "proportional + derivative + gravity
    # feed-forward": full rated torque at an error of 0.02 rad (= the controller's goal tolerance), damping ratio 1.
    drive_full_effort_error_rad=0.02,
    drive_full_effort_error_m=0.005,  # lift and fingers: full force at an error of 5 mm (fingers 16 N, lift 2000 N)
    drive_damping_ratio=1.0,
    # The URDF's damping=40 on arm axes 1-4 (a Gazebo value) contradicts the velocity 1.95 rad/s and effort 43 N·m in the same file:
    # 40 × 1.95 = 78 N·m > 43, so with this damping the joints could never reach their rated speed. Replaced by a viscous damping that
    # takes only 10% of the rated torque at the rated speed.
    joint_viscous_frac_at_vmax=0.10,
    # Motor rotor inertia reflected to the joint (armature): not given officially. Typical values for harmonic-drive collaborative arms,
    # chosen to keep the position loop stable at a 2 ms step; at the 1 ms step the margin is larger (tracking checked at 0.5, 1 and 2 ms)
    armature={
        1: 0.10,
        2: 0.10,
        3: 0.05,
        4: 0.05,
        5: 0.01,
        6: 0.01,
        7: 0.01,
        "head": 0.005,
        "torso": 5.0,
        "finger": 0.05,
    },
    # wheel velocity loop gain N·m/(rad/s): full 6 N·m at a wheel speed error of 0.2 rad/s (about 1.5 cm/s). With 8, moving
    # sideways at 1 m/s is off by 6%, with 30 by less than 1.4%
    wheel_kv=30.0,
    roller_friction=0.8,  # polyurethane rollers on the floor; consistent with measurements on a mecanum test platform
    # position of the head camera in head_2_link: estimated from the front of the head shell mesh (the position parameters of the
    # official xacro were not available)
    head_camera_pos=(0.105, 0.07, 0.0),
    # measuring face of the wrist force/torque sensor: the Ø45 × 15.7 mm cylinder in the Menagerie model has the shape of an ATI
    # mini45; its tool-side face is used
    ft_flange_z=0.0617,
)
HEAD = cameras.ROBOTS["tiago_dual"][0]
DEVICE = cameras.DEVICES[HEAD["device"]]
CAMERA = dict(
    model="Intel RealSense D435",
    status="benchmark",
    fovx_deg=DEVICE["colour"]["fov_deg"][0],
    fovy_deg=DEVICE["colour"]["fov_deg"][1],
    resolution=cameras.colour_size("tiago_dual", HEAD["colour"]),
    depth_resolution=DEVICE["depth"]["given"],
    depth_range_m=DEVICE["depth"]["ideal_m"],
    depth_fovy_deg=DEVICE["depth"]["fov_deg"][1],
    depth_nearest_m=DEVICE["depth"]["nearest_m"],
)
LASER = dict(
    model="SICK TiM551 (two, at diagonal corners of the base)",
    fov_deg=270.0,
    step_deg=1.0,
    range_m=(0.05, 10.0),
    status="shape from the Menagerie mesh; field of view, resolution and range per the SICK TiM551 datasheet",
)
FT = dict(model="ATI mini45", optional=True, status="published")

PATCHES = [
    "1 wheels: the four plain cylinders become mecanum wheels with 9 free rollers each; wheel spacing per the official controller configuration",
    "2 wheel speed: actuator command range opened to 19.69 rad/s, matching the hardware limit of 1.5 m/s; output limit 6 N·m per wheel per the official URDF; velocity limits applied by mobile_base_controller per its configuration",
    "3 gripper: output limit 5.197 (the head motor's value) changed to 16 N; the current limit controller scales this limit proportionally",
    "4 sensors: head camera (benchmark D435 with separate colour and depth lenses), two wrist six-axis force/torque sensors (ATI mini45), base IMU",
    "5 collision geoms: lift torso, arm links 1-5 and fingers use convex decompositions (95th percentile of filled-in depth reduced from 15-60 mm to 4-10 mm), the rest keep convex hulls (the base collision boxes of the official URDF measured worse and are not used); all can collide with the resident; the contact exclusions between the fingers and between shoulders and torso are kept",
    "6 drives: position actuators replaced by proportional-derivative control with gravity feed-forward, tuned from rated torque and goal tolerance; joint velocity and torque limits per the official URDF",
    "also: range of right arm axis 3 set equal to the left arm per the official URDF (-45° to 225°); masses of left wrist links 5 and 6 set equal to the right arm per the URDF; head tilt torque 2.77; masses and centres of mass of base, fixed torso and lift section per the official URDF, the remainder of the 95 kg total placed at the official base centre of mass",
    "7 suspension: one vertically sliding shock absorber per wheel (official datasheet), travel 20 mm, static compression 8 mm, stiffness 26.3 kN/m, damping ratio 0.6 (derived, see SUSPENSION)",
]


def _physics_contact():
    from robocare.physics.model import PHYSICS

    solref = [float(x) for x in PHYSICS["solref"].split()]
    solimp = [float(x) for x in PHYSICS["solimp"].split()]
    return solref, solimp


def _quat(rot):
    return Rotation.from_matrix(rot).as_quat(scalar_first=True)


def _add_mesh(spec, name, path):
    if spec.mesh(name) is None:
        meshpack.add_mesh(spec, name, path, inertia=mujoco.mjtMeshInertia.mjMESH_INERTIA_CONVEX)
    return name


def _set_collide(g, on=True):
    g.contype, g.conaffinity = (1, 1) if on else (0, 0)


def _replace_hulls(spec, body, geom, mesh_name, compiled, gid):
    """Splits geom (a visual mesh colliding as a convex hull) into the visual (no collision) + the convex pieces in hulls/ (colliding).
    The pieces are in the mesh frame and placed at the pose of the compiled geom."""
    files = hull_files(mesh_name)
    if not files:
        raise FileNotFoundError(f"{mesh_name}: the convex decomposition has not been built (no pieces in hulls/)")
    _set_collide(geom, False)
    geom.group = 1
    pos, quat = compiled.geom_pos[gid].copy(), compiled.geom_quat[gid].copy()
    for path in files:
        mname = "c_" + os.path.basename(path)[:-4]
        _add_mesh(spec, mname, path)
        body.add_geom(
            name=f"c{gid}_{os.path.basename(path)[:-4]}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mname,
            pos=list(pos),
            quat=list(quat),
            group=3,
            contype=1,
            conaffinity=1,
            mass=0,
            rgba=[0.9, 0.5, 0.2, 0.4],
        )


# Filled look: regions of the base and the wheel hubs that nothing can reach (wheel wells, the recess band, the
# hubs' roller pockets) are closed by a fill mesh, a visual geom of the body (group 1, no collision) coloured as the link. Built as
# the closing of the look solid minus the wheels' swept volume + clearance, the lasers' line of
# sight, nothing below the base or inside the rollers' rim; surface inset 1.5 mm. body -> (fill mesh in fit/, material, collision
# fitted to the fill). Both fills are seen, not fitted to (geom name *_fill_look; the fit judge reads the vendor look): the hub fill is
# lobed around the 9 rollers like the side plates (26 mm notches), so 1-2 cylinders stand 24-27 mm out of it and a hull cover of it
# takes ~440 pieces per hub (the vendor hub: 27-32); the base fitted to its fill did not beat the vendor-look fit within the limits.
BASE_FILL_FITTED = False
FILL = {"base": ("fill_base.obj", "gray75", BASE_FILL_FITTED)}
ADD_FILL = True  # False: the vendor look alone (to judge a link against it)
for _w in ("front_left", "front_right", "rear_left", "rear_right"):
    FILL[f"wheel_{_w}_link"] = (f"fill_wheel_hub_{_w}.obj", "gray10", False)


def _add_fill(spec):
    if not ADD_FILL:
        return
    for body_name, (fname, material, fitted) in FILL.items():
        path = os.path.join(FIT, fname)
        if path not in _pack():
            continue
        mname = "fill_" + body_name
        if spec.mesh(mname) is None:
            meshpack.add_mesh(spec, mname, path)
        spec.body(body_name).add_geom(
            name=f"{body_name}_fill" + ("" if fitted else "_look"),
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mname,
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
            material=material,
        )


def fit_files(stem):
    return [
        os.path.join(FIT, f) for f in meshpack.listdir(_pack(), FIT) if f.startswith(stem + "_f") and f.endswith(".obj")
    ]


def _apply_fit(spec, body_name, stem):
    """The body's collision becomes the pieces fit/<stem>_fNN.obj (body frame, massless, group 3)."""
    files = fit_files(stem)
    if not files:
        raise FileNotFoundError(f"{body_name}: no fitted pieces fit/{stem}_f*.obj")
    body = spec.body(body_name)
    names = []  # names of the removed pieces, handed on to the new ones in order
    for g in list(body.geoms):
        if g.type != mujoco.mjtGeom.mjGEOM_MESH or not (g.contype or g.conaffinity):
            continue
        if g.meshname.startswith("c_"):
            names.append(g.name)
            spec.delete(g)  # an earlier decomposition piece (massless, collision only)
        else:
            _set_collide(g, False)  # a visual mesh that collided as its own hull
    for k, path in enumerate(files):
        mname = "f_" + os.path.basename(path)[:-4]
        _add_mesh(spec, mname, path)
        body.add_geom(
            name=names[k] if k < len(names) else f"f_{body_name}_{k:02d}",
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=mname,
            group=3,
            contype=1,
            conaffinity=1,
            mass=0,
            rgba=[0.9, 0.5, 0.2, 0.4],
        )


ROLLER_COUNT = 9


def wheel_xml(
    name,
    pos,
    hand,
    radius=0.0762,
    roller_radius=0.014,
    rollers=ROLLER_COUNT,
    hub_mass=0.7,
    roller_mass=0.03,
    friction=0.8,
):
    """The <body> of one wheel. The axle is along body y. With hand=+1 the axis of the lowest roller points along (x+y), with -1 along (x-y)."""
    rho = radius - roller_radius
    a = float(np.sqrt(2 * roller_radius * rho))
    out = [
        f'<body name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}">'
        f'<joint name="{name}_spin" type="hinge" axis="0 1 0" armature="0.002" damping="0.01"/>'
        f'<inertial pos="0 0 0" mass="{hub_mass}" diaginertia="{hub_mass * rho**2 / 4:.6f} {hub_mass * rho**2 / 2:.6f} {hub_mass * rho**2 / 4:.6f}"/>'
    ]
    for k in range(rollers):
        # roller 0 straight under the axle at spin 0: with 9 rollers counted from +x no roller is at the bottom
        # (270 deg falls between 240 and 280), so a standing robot rolled 10 deg on its own until one was: 12.6 mm backwards at rest (S04)
        th = 2 * np.pi * k / rollers - np.pi / 2
        radial = np.array([np.cos(th), 0.0, np.sin(th)])  # from the axle towards the roller centre
        tangent = np.array([-np.sin(th), 0.0, np.cos(th)])
        axis = (np.array([0.0, 1.0, 0.0]) + hand * tangent) / np.sqrt(2)
        u = np.cross(axis, radial)
        u /= np.linalg.norm(u)
        quat = Rotation.from_matrix(np.c_[u, np.cross(axis, u), axis]).as_quat(scalar_first=True)
        c = rho * radial
        out.append(
            f'<body name="{name}_r{k}" pos="{c[0]:.6f} {c[1]:.6f} {c[2]:.6f}" quat="{quat[0]:.6f} {quat[1]:.6f} {quat[2]:.6f} {quat[3]:.6f}">'
            f'<joint name="{name}_r{k}" type="hinge" axis="0 0 1" armature="2e-5" damping="2e-5"/>'
            f'<geom type="ellipsoid" size="{roller_radius} {roller_radius} {a:.5f}" mass="{roller_mass}" contype="0" conaffinity="1" '
            f'condim="3" friction="{friction} 0.005 0.0001"/></body>'
        )
    out.append("</body>")
    return "".join(out)


def _wheel_spec(name, pos, hand, radius):
    xml = wheel_xml(
        name, pos, hand, radius=radius, hub_mass=VENDOR["wheel_hub_mass"][0], friction=PROJECT["roller_friction"]
    )
    return mujoco.MjSpec.from_string("<mujoco><compiler angle='radian'/><worldbody>" + xml + "</worldbody></mujoco>")


def _cam_quat(forward, up):
    f = np.asarray(forward, float) / np.linalg.norm(forward)
    u = np.asarray(up, float)
    r = np.cross(f, u)
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    return _quat(np.c_[r, u, -f])


def build(hulls=True):
    """Returns the patched MjSpec. With hulls=False the arms etc. keep their original convex hulls (for comparison)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_file(os.path.join(MENAGERIE, "tiago_dual.xml"))
        compiled = compile_spec(mujoco.MjSpec.from_file(os.path.join(MENAGERIE, "tiago_dual.xml")))
    spec.modelname = "tiago_dual"
    spec.copy_during_attach = True
    spec.meshdir = os.path.join(MENAGERIE, "assets")
    for key in list(spec.keys):
        spec.delete(key)
    excludes = [(e.bodyname1, e.bodyname2) for e in spec.excludes]
    for e in list(spec.excludes):
        spec.delete(e)
    solref, solimp = _physics_contact()

    base = spec.body("base_link")
    base.name = "base"

    # ---------------------------------------------------------------- 5 collision geoms (first record the pose of every compiled mesh geom)
    mesh_geoms = {}
    for gid in range(compiled.ngeom):
        if compiled.geom_type[gid] == mujoco.mjtGeom.mjGEOM_MESH:
            mesh_geoms.setdefault(compiled.body(compiled.geom_bodyid[gid]).name, []).append(
                (gid, compiled.mesh(compiled.geom_dataid[gid]).name)
            )
    # base: the three collision boxes of the official URDF measure worse than the convex hulls of the visual meshes (64 mm too fat, 95th
    # percentile of filled-in depth 57 mm, versus 0 and 45 mm for the hulls), so base shell, lasers, docking connector, fixed torso and
    # antennas keep their own hulls; their contype 0 (could not touch the resident) becomes 1
    base_meshes = [g for g in base.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]
    for (gid, mesh_name), g in zip(mesh_geoms.get("base_link", []), base_meshes):
        if hulls and mesh_name in DECOMPOSE:
            _replace_hulls(
                spec, base, g, mesh_name, compiled, gid
            )  # base shell, fixed torso, lasers: decomposed pieces (see the collision part above)
        else:
            _set_collide(g, True)
    for g in base.geoms:
        if g.type != mujoco.mjtGeom.mjGEOM_MESH:
            _set_collide(g, True)
    # other bodies: those with a convex decomposition get the pieces in hulls/, other meshes keep their hulls; all contype=1
    # (head and torso had contype 0, and so does the resident's body, so the two could not touch)
    for body_name, items in mesh_geoms.items():
        if body_name.startswith("wheel") or body_name == "base_link":
            continue
        body = spec.body(body_name)
        meshes = [g for g in body.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH]
        for (gid, mesh_name), g in zip(items, meshes):
            if hulls and mesh_name in DECOMPOSE:
                _replace_hulls(spec, body, g, mesh_name, compiled, gid)
            else:
                _set_collide(g, True)
    for b in spec.bodies:
        if b.name.startswith("arm_"):
            for g in b.geoms:
                if g.type != mujoco.mjtGeom.mjGEOM_MESH:
                    _set_collide(g, True)

    # ---------------------------------------------------------------- 1 wheels
    for name in WHEELS:
        old = spec.body(f"wheel_{name}_link")
        spec.delete(old)
    hx, hy, r = VENDOR["wheel_pair_separation"][0] / 2, VENDOR["wheel_separation"][0] / 2, VENDOR["wheel_radius"][0]
    hands = dict(
        front_left=-1, front_right=+1, rear_left=+1, rear_right=-1
    )  # the roller axes on the floor form an "X" (seen from above)
    for name in WHEELS:
        fx = hx if name.startswith("front") else -hx
        fy = hy if name.endswith("left") else -hy
        body_name = f"wheel_{name}_link"
        # suspension: base -> suspension link (vertical slide joint with spring and damper; official datasheet: "one shock absorber per wheel") -> hub -> rollers
        S = SUSPENSION
        sus = base.add_body(name=f"suspension_{name}_link", pos=[fx, fy, r])
        # U_WHEEL gives the inertial frame relative to the suspension link.
        # This model places its origin at the hub (local x = 50.675 mm) and
        # uses chassis axes. Transform both the centre and the inertia tensor.
        front = 1 if fx > 0 else -1
        side_sign = 1 if fy < 0 else -1
        sus.mass, sus.explicitinertial = VENDOR["suspension_mass"][0], True
        sus.ipos = [-front * 0.0043908, side_sign * (0.058182 + 0.050675), -0.0057695]
        sus.fullinertia = [
            0.00060158,
            0.0015947,
            0.0015861,
            front * side_sign * 0.00013183,
            -front * 6.0731e-5,
            -side_sign * 1.7315e-5,
        ]
        sus.add_joint(
            name=f"suspension_{name}_joint",
            type=mujoco.mjtJoint.mjJNT_SLIDE,
            axis=[0, 0, 1],
            range=[-S["static_m"], S["travel_m"] - S["static_m"]],
            stiffness=[S["k"], 0, 0],
            springref=-S["static_m"],
            damping=[S["c"], 0, 0],
            armature=0.0,
        )
        ws = _wheel_spec("link", (0.0, 0.0, 0.0), hands[name], r)
        meshpack.attach_body(spec, sus.add_frame(), ws.body("link"), f"wheel_{name}_")
        hub = spec.body(body_name)
        spec.joint(body_name + "_spin").name = f"wheel_{name}_joint"
        hub.inertia = [
            0.00035492,
            0.00040131,
            0.00035529,
        ]  # wheel inertia of the official URDF (its axle is z, here the axle is y)
        # Look: the vendor wheel mesh minus its rollers (connected components whose centre is < 56 mm from the axle:
        # side plates, hub web, axle stub, roller pins; fit/wheel_hub_<side>.obj, hub frame), and each roller's collider ellipsoid
        # made visible, so what is seen is what collides at the rim (the vendor rollers did not match the colliders: up to 10 mm).
        side = "left" if name.endswith("left") else "right"
        hub_mesh = f"wheel_hub_{side}"
        _add_mesh(spec, hub_mesh, os.path.join(FIT, hub_mesh + ".obj"))
        hub.add_geom(
            type=mujoco.mjtGeom.mjGEOM_MESH,
            meshname=hub_mesh,
            contype=0,
            conaffinity=0,
            group=1,
            mass=0,
            material="gray10",
        )
        for child in hub.bodies:
            for g in child.geoms:
                g.group, g.material = 1, "gray10"
        # Hub collision: pieces fitted to the hub look (fit/wheel_hub_<wheel>_fNN.obj, per wheel because the roller hand differs);
        # the pieces are hulls of the hub look's own solid (0.7 mm voxels, merged while a piece stands out of the look by <= 4 mm), so
        # nothing fills the plates' notches or the gaps between the plates where the rollers (child bodies) run. The first two keep
        # the names of the former hub shells.
        for k, path in enumerate(fit_files(f"wheel_hub_{name}")):
            mname = "f_" + os.path.basename(path)[:-4]
            _add_mesh(spec, mname, path)
            hub.add_geom(
                name=f"wheel_{name}_hub_shell" + ("" if k == 0 else "_core" if k == 1 else f"_{k:02d}"),
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=mname,
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
                rgba=[0.9, 0.5, 0.2, 0.4],
            )
        for k in range(ROLLER_COUNT):
            excludes.append(("base", f"{body_name}_r{k}"))

    # ---------------------------------------------------------------- also: masses and ranges per the official URDF
    for prop, src in (("arm_5", "arm_right_5_link"), ("arm_6", "arm_right_6_link")):
        left, right = spec.body(f"arm_left_{prop[-1]}_link"), spec.body(src)
        left.mass = VENDOR[f"{prop}_mass"][0]
        left.inertia = list(right.inertia)
    lo, hi = np.radians(VENDOR["arm_3_range_deg"][0])
    spec.joint("arm_right_3_joint").range = [lo, hi]

    # ---------------------------------------------------------------- 4 wrist force/torque sensors: a body inserted at the measuring face, gripper housing and fingers hang below it
    for side in SIDES:
        sgn = (
            -1.0 if side == "left" else 1.0
        )  # link 7 of the left arm carries the gripper towards -z, the right arm towards +z
        a7 = spec.body(f"arm_{side}_7_link")
        z = sgn * PROJECT["ft_flange_z"]
        ft = a7.add_body(name=f"wrist_ft_{side}_link", pos=[0, 0, z])
        moved_geoms = [
            g for g in a7.geoms if (g.type == mujoco.mjtGeom.mjGEOM_MESH or abs(g.pos[2]) > PROJECT["ft_flange_z"])
        ]
        hull_geoms = [g for g in a7.geoms if g.type == mujoco.mjtGeom.mjGEOM_MESH and g.meshname.startswith("c_")]
        for g in list(moved_geoms) + [g for g in hull_geoms if g not in moved_geoms]:
            kw = dict(
                type=g.type,
                size=list(g.size),
                pos=[g.pos[0], g.pos[1], g.pos[2] - z],
                quat=list(g.quat),
                contype=g.contype,
                conaffinity=g.conaffinity,
                group=g.group,
                mass=0,
                rgba=list(g.rgba),
                material=g.material,
            )
            if g.type == mujoco.mjtGeom.mjGEOM_MESH:
                kw["meshname"] = g.meshname
            ft.add_geom(**kw)
            spec.delete(g)
        frame = ft.add_frame(pos=[0, 0, -z])
        for finger in (f"gripper_{side}_left_finger_link", f"gripper_{side}_right_finger_link"):
            meshpack.attach_body(spec, frame, spec.body(finger), "mv_")
            spec.delete(spec.body(finger))
            spec.body("mv_" + finger).name = finger
        # the mass of the gripper housing moves from link 7 to behind the force sensor (gripper 800 g minus the two fingers); link 7 keeps the link, flange and sensor body
        house = VENDOR["gripper_mass"][0] - 2 * 0.107001
        cz = sgn * 0.108 - z  # centroid of the gripper housing mesh (measured)
        ft.mass, ft.ipos, ft.inertia, ft.explicitinertial = (
            house,
            [0, 0, cz],
            [
                house * (0.104**2 + 0.117**2) / 12,
                house * (0.078**2 + 0.117**2) / 12,
                house * (0.078**2 + 0.104**2) / 12,
            ],
            True,
        )
        com7 = np.array(a7.ipos)
        rest = a7.mass - house
        a7.ipos = list((a7.mass * com7 - house * np.array([0, 0, sgn * 0.108])) / rest)
        a7.inertia = [x * rest / a7.mass for x in a7.inertia]
        a7.mass = rest
        ft.add_site(name=f"wrist_ft_{side}", pos=[0, 0, 0], size=[0.01, 0, 0], group=5)
        # grasp frame: between the two fingertips, 12 mm back from the foremost fingertip (measured by src/robocare/robots/hands.py: left
        # hand at z = -0.2833 in the link 7 frame); z is the approach direction, y the finger closing direction
        ee = (0, 0, sgn * 0.2833 - z)
        zax, yax = np.array([0, 0, sgn]), np.array([0, 1.0, 0])
        ft.add_site(
            name=f"gripper_{side}_grasping_frame",
            pos=list(ee),
            quat=list(_quat(np.c_[np.cross(yax, zax), yax, zax])),
            size=[0.008, 0, 0],
            group=5,
        )
        spec.add_sensor(
            name=f"wrist_ft_{side}_force",
            type=mujoco.mjtSensor.mjSENS_FORCE,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"wrist_ft_{side}",
        )
        spec.add_sensor(
            name=f"wrist_ft_{side}_torque",
            type=mujoco.mjtSensor.mjSENS_TORQUE,
            objtype=mujoco.mjtObj.mjOBJ_SITE,
            objname=f"wrist_ft_{side}",
        )
    for joint in list(spec.joints):
        if joint.name.startswith("mv_"):
            joint.name = joint.name[3:]

    # ---------------------------------------------------------------- 4 mounting points of head camera, IMU, lasers
    head2 = spec.body("head_2_link")
    # Keep the original RGB viewpoint. The D435 depth lens lies to its right.
    rgb_pos = np.asarray(PROJECT["head_camera_pos"])
    quat = _cam_quat((1, 0, 0), (0, 1, 0))
    right = Rotation.from_quat(quat, scalar_first=True).as_matrix()[:, 0]
    depth_pos = rgb_pos + DEVICE["colour_from_depth_m"] * right
    for stream, pos in (("colour", rgb_pos), ("depth", depth_pos)):
        head2.add_camera(
            name=HEAD[stream],
            pos=pos.tolist(),
            quat=list(quat),
            fovy=DEVICE[stream]["fov_deg"][1],
            resolution=list(DEVICE[stream]["native"]),
        )
    head2.add_site(name=HEAD["colour"], pos=rgb_pos.tolist(), size=[0.01, 0, 0], group=5)
    base.add_site(name="base_imu", pos=[0, 0, 0.15], size=[0.01, 0, 0], group=5)
    spec.add_sensor(
        name="base_imu_accel",
        type=mujoco.mjtSensor.mjSENS_ACCELEROMETER,
        objtype=mujoco.mjtObj.mjOBJ_SITE,
        objname="base_imu",
    )
    spec.add_sensor(
        name="base_imu_gyro", type=mujoco.mjtSensor.mjSENS_GYRO, objtype=mujoco.mjtObj.mjOBJ_SITE, objname="base_imu"
    )
    # lasers: the two TiM551 meshes in Menagerie are at (∓0.275, ±0.183, 0.209), facing diagonally outwards; the scan plane is at the middle of the mesh
    for name, pos, yaw in (
        ("base_laser_front", (0.275, -0.183, 0.235), -45.0),
        ("base_laser_rear", (-0.275, 0.183, 0.235), 135.0),
    ):
        base.add_site(
            name=name,
            pos=list(pos),
            quat=list(Rotation.from_euler("z", yaw, degrees=True).as_quat(scalar_first=True)),
            size=[0.01, 0, 0],
            group=5,
        )

    # ---------------------------------------------------------------- collision refit (FIT_BODIES) and self exclusions (SELF_EXCLUDE)
    if hulls:
        for body_name, stem in FIT_BODIES.items():
            _apply_fit(spec, body_name, stem)
    _add_fill(spec)
    excludes += [p for p in SELF_EXCLUDE if p not in excludes]

    # ---------------------------------------------------------------- exclusion pairs
    for a, b in excludes:
        spec.add_exclude(bodyname1=a, bodyname2=b)

    # ---------------------------------------------------------------- contact parameters: the same set as the room (world.PHYSICS); the fingers (pads)
    # of both hands use the rubber grade of the material table, shared with the free-floating gripper through hands.apply_pad_contact
    for b in spec.bodies:
        for g in b.geoms:
            g.solref = solref
            g.solimp = solimp
    from robocare.robots import hands

    hands.apply_pad_contact(spec, "tiago_dual")

    # ---------------------------------------------------------------- 6 joint parameters and actuators
    add_actuators(spec)

    # ---------------------------------------------------------------- mass distribution per the official URDF
    # Menagerie lumps base and fixed torso into one base_link of 59.5 kg and the lift section 7.34 kg; officially the base is 34.05, the
    # fixed torso 14.01 and the lift section 9.59 kg, each with its centre of mass. They are reset to the official values; what the total
    # of 95 kg (published) exceeds the sum of the official links (battery, cables, covers etc., not in the URDF) is placed at the official
    # base centre of mass
    lift = spec.body("torso_lift_link")
    mass, com, inertia, _ = VENDOR["torso_lift_link"]
    lift.mass, lift.ipos, lift.iquat, lift.inertia, lift.explicitinertial = (
        mass,
        list(com),
        [1, 0, 0, 0],
        list(inertia),
        True,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = compile_spec(spec)
    bid = m.body("base").id
    rest = float(m.body_subtreemass[bid] - m.body_mass[bid])
    parts = [
        (
            VENDOR["base_link"][0],
            np.array(VENDOR["base_link"][1]) + [0, 0, VENDOR["wheel_radius"][0]],
            np.array(VENDOR["base_link"][2]),
        ),
        (
            VENDOR["torso_fixed_link"][0],
            np.array(VENDOR["torso_fixed_link"][1]) + C_TORSO_FIXED,
            np.array(VENDOR["torso_fixed_link"][2]),
        ),
    ]
    remainder = VENDOR["mass_total"][0] - rest - sum(p[0] for p in parts)
    parts.append((remainder, parts[0][1].copy(), np.zeros(3)))
    total = sum(p[0] for p in parts)
    c = sum(p[0] * p[1] for p in parts) / total
    I = np.zeros(3)
    for mm, pc, ii in parts:
        dlt = pc - c
        I += ii + mm * np.array([dlt[1] ** 2 + dlt[2] ** 2, dlt[0] ** 2 + dlt[2] ** 2, dlt[0] ** 2 + dlt[1] ** 2])
    base.mass, base.ipos, base.iquat, base.inertia, base.explicitinertial = (
        float(total),
        list(c),
        [1, 0, 0, 0],
        list(I),
        True,
    )
    MASS_NOTE.update(
        remainder_kg=round(float(remainder), 3), urdf_links_kg=round(float(VENDOR["mass_total"][0] - remainder), 3)
    )
    return spec


C_TORSO_FIXED = np.array(
    [-0.062, 0.0, 0.2692]
)  # position of the URDF torso_fixed_link in the Menagerie base frame (lift joint origin 0.8662 − 0.597)
MASS_NOTE = {}


def scene(extra_world="", extra_assets="", pose=(0.0, 0.0, 0.0), floor_friction=None, physics=None, hulls=True):
    """A floor + this robot, engine settings from world.PHYSICS. Returns (model, data). pose = (x, y, heading in degrees)."""
    from robocare.physics.model import head

    fr = "" if floor_friction is None else f' friction="{floor_friction} 0.005 0.0001"'
    xml = (
        head(physics).replace("<mujoco>", '<mujoco><compiler angle="radian"/><size memory="400M"/>', 1)
        + "<asset>"
        + extra_assets
        + "</asset><worldbody>"
        + f'<geom name="floor" type="plane" size="20 20 .1"{fr}/><light pos="0 0 4" dir="0 0 -1"/>'
        + extra_world
        + "</worldbody></mujoco>"
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        world = mujoco.MjSpec.from_string(xml)
        attach(world, pose, robot_spec=build(hulls))
        model = compile_spec(world)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


PREFIX = "robot/"


def attach(world_spec, pose=(0.0, 0.0, 0.0), prefix=PREFIX, robot_spec=None):
    """Attaches the whole robot to the scene's MjSpec. pose = (x, y, heading in degrees)."""
    rs = robot_spec or build()
    frame = world_spec.worldbody.add_frame(
        pos=[pose[0], pose[1], 0.0],
        quat=list(Rotation.from_euler("z", pose[2], degrees=True).as_quat(scalar_first=True)),
    )
    meshpack.attach(world_spec, rs, prefix=prefix, frame=frame)
    return prefix


# ====================================================================================================
# Joint drives and actuators (items 2, 3 and 6 of model_gap).


JOINTS = {
    "torso": ["torso_lift_joint"],
    "head": ["head_1_joint", "head_2_joint"],
    "arm_left": [f"arm_left_{k}_joint" for k in range(1, 8)],
    "arm_right": [f"arm_right_{k}_joint" for k in range(1, 8)],
    "hand_left": ["gripper_left_left_finger_joint", "gripper_left_right_finger_joint"],
    "hand_right": ["gripper_right_left_finger_joint", "gripper_right_right_finger_joint"],
}
WHEEL_JOINTS = [f"wheel_{w}_joint" for w in WHEELS]
WHEEL_MAX_RAD_S = 1.5 / VENDOR["wheel_radius"][0]  # wheel speed matching the hardware limit of 1.5 m/s (datasheet)


def limits(joint):
    """(effort, velocity) - official URDF."""
    if joint.startswith("arm_"):
        k = int(joint.split("_")[2])
        return VENDOR["arm_effort"][0][k], VENDOR["arm_velocity"][0][k]
    if joint.startswith("head"):
        return VENDOR["head_effort"][0][joint], VENDOR["head_velocity"][0]
    if joint == "torso_lift_joint":
        return VENDOR["torso_effort_n"][0], VENDOR["torso_velocity"][0]
    if "finger" in joint:
        return VENDOR["gripper_effort_n"][0], VENDOR["gripper_velocity"][0]
    raise KeyError(joint)


def _armature(joint):
    a = PROJECT["armature"]
    if joint.startswith("arm_"):
        return a[int(joint.split("_")[2])]
    if joint.startswith("head"):
        return a["head"]
    if joint == "torso_lift_joint":
        return a["torso"]
    return a["finger"]


def gains(joint):
    effort, _ = limits(joint)
    linear = joint == "torso_lift_joint" or "finger" in joint
    err = PROJECT["drive_full_effort_error_m"] if linear else PROJECT["drive_full_effort_error_rad"]
    return effort / err


def add_actuators(spec):
    for a in list(spec.actuators):
        spec.delete(a)
    for group, names in JOINTS.items():
        for name in names:
            j = spec.joint(name)
            effort, vmax = limits(name)
            j.armature = _armature(name)
            if group.startswith("arm"):
                j.damping = [
                    PROJECT["joint_viscous_frac_at_vmax"] * effort / vmax,
                    0,
                    0,
                ]  # see the note in PROJECT; the URDF's 40 contradicts the rated speed
            elif group == "torso":
                j.damping = [VENDOR["torso_damping"][0], 0, 0]
            a = spec.add_actuator(name=f"{name}_position", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
            a.set_to_position(kp=gains(name), dampratio=PROJECT["drive_damping_ratio"])
            a.forcelimited = True
            a.forcerange = [-effort, effort]
            a.ctrllimited = False
    for name in WHEEL_JOINTS:
        a = spec.add_actuator(name=f"{name}_velocity", target=name, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.set_to_velocity(kv=PROJECT["wheel_kv"])
        a.forcelimited = True
        a.forcerange = [-VENDOR["wheel_torque_nm"][0], VENDOR["wheel_torque_nm"][0]]
        a.ctrllimited = True
        a.ctrlrange = [-WHEEL_MAX_RAD_S, WHEEL_MAX_RAD_S]
