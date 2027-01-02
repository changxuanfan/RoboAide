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
       src/robocare/physics/model.py).
"""

import math
import warnings

import mujoco
import numpy as np

from robocare.physics import materials
from robocare.physics.serial_compile import compile_spec

from . import params

# Position servo gains (set by the project: the gain units of the manufacturer firmware cannot be converted directly; chosen for
# "millimetre error under rated load, stable simulation")
LIFT_KP, LIFT_KV = 6.0e4, 1.2e3  # N/m, N·s/m: 2 kg load 19.6 N → 0.33 mm
ARM_KP, ARM_KV = 4.0e4, 6.0e2
WHEEL_KP, WHEEL_KV = 30.0, 1.5  # N·m/rad, N·m·s/rad (wheels): position error at saturation 0.16 rad
SERVO_SATURATE_RAD = 0.05  # servo kp = stall torque / 0.05 rad: an error of 3° gives full force
GRIP_KP, GRIP_KV = 4000.0, 124.0  # gripper slide: the model's gains are kept
ARM_JOINT_DAMPING = 5.0
PAD_STIFFNESS = 5.0  # stiffness of the pad gimbal joints N·m/rad
TIP_HALF_THICK = 0.0167360 / 2  # half the thickness of the pad visual mesh
WHEEL_FRICTIONLOSS = 0.05

ACT = dict(
    left_wheel="left_wheel",
    right_wheel="right_wheel",
    lift="lift",
    arm="arm",
    wrist_yaw="wrist_yaw",
    wrist_pitch="wrist_pitch",
    wrist_roll="wrist_roll",
    gripper="gripper",
    head_pan="head_pan",
    head_tilt="head_tilt",
)
DXL_JOINT = dict(
    wrist_yaw="joint_wrist_yaw",
    wrist_pitch="joint_wrist_pitch",
    wrist_roll="joint_wrist_roll",
    head_pan="joint_head_pan",
    head_tilt="joint_head_tilt",
)
ARM_JOINTS = ["joint_arm_l0", "joint_arm_l1", "joint_arm_l2", "joint_arm_l3"]

# Output limit of the gripper slide: calibrated by gripping a fixed rigid block ( one-side
# normal force on a finger face / slide output). The value is measured by calibrate_gripper() and written here; the test measures it
# again to check
GRIP_FORCE_PER_SLIDE_N = 0.326  # one-side finger face normal force / slide output (measured, see calibrate_gripper)
# range of the slide target: the upper limit is the model's fully open; the lower limit closes 6 cm past fingertip contact (the
# amount "past closed" becomes grip force, so at -100 full force is reached at any width)
GRIP_CTRL = (-0.07, 0.04)
GRIP_SLIDE_FORCE_MAX = params.GRIPPER["grip_force_max_n"] / GRIP_FORCE_PER_SLIDE_N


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
    mu, tors, roll = materials.friction(name)
    geom.friction = [mu, tors, roll]
    c = materials.contact_class(materials.contact_of(name))
    geom.solref = [float(x) for x in c["solref"].split()]
    geom.solimp = [float(x) for x in c["solimp"].split()]


def copy_physics(spec):
    """Copies the room's engine settings onto this spec (so a standalone compile matches the room; when attached to a scene the scene's
    settings apply, which are the same anyway)."""
    from robocare.physics import model as W

    ref = mujoco.MjSpec.from_string(W.head() + "<worldbody/></mujoco>")
    for k in (
        "timestep",
        "integrator",
        "cone",
        "impratio",
        "noslip_iterations",
        "noslip_tolerance",
        "solver",
        "iterations",
        "tolerance",
        "sleep_tolerance",
        "enableflags",
        "disableflags",
    ):
        setattr(spec.option, k, getattr(ref.option, k))


# ------------------------------------------------------------------------------------------------ completing the shell collision geoms
# Without them, when the wrist housing hits a wall, wardrobe, door or armchair the visual sinks 10-13 mm into the target before the
# collision geoms touch; the nav camera has no collision geom. The added collision geoms have no mass (mass=0; this model's mass and
# inertia come from the mass written on the visual geoms, the collision geoms have 0 anyway).
# drive wheel tyre shoulder: a cylinder 3 mm smaller than the wheel radius that does not touch level floor (floor contact is still
# only the one point of the ellipsoid); the square shoulders on both sides of the tyre get collision geoms
WHEEL_SHELL_INSET = (
    0.0008  # 0.8 mm under the tyre radius: the ellipsoid sinks at most 0.1 mm into level floor (measured at rest,
)
# driving 0.3 m/s and turning 1 rad/s), so floor contact stays the ellipsoid's single point; recess ≤ 0.8 mm
# Self-collision exclusions (body pairs that cannot touch within the joint limits). Evidence: a self-collision sweep
# (random + grid + local search over the joint ranges, mj_geomDistance; rule: exclude only when the minimum stays above 2 mm), run
# on the fitted geometry (collision.npz) with --n 20000: DW3 wrist pitch ↔ arm l0 min 7.74 mm, head tilt ↔ lift
# min 16.04 mm. NOT excluded: nav camera ↔ head pan (min 0.06 mm)
SELF_EXCLUDES = [("link_DW3_wrist_pitch", "link_arm_l0"), ("link_head_tilt", "link_lift")]
# Fitted collision pieces (collision.npz, fitted to the look meshes): the Menagerie collision
# meshes of these links are hulls of hollow or concave parts (square telescoping tubes capped at their open ends, the finger strips
# without the inner spring-steel strip, the wrist and gripper housings, the cup-shaped pads as 40 x 40 mm boxes) and stand 10-30 mm out
# of the look or leave the steel strips 12-26 mm uncovered. Their geoms are kept (mass and inertia unchanged) but no longer collide;
# the pieces collide instead (mass 0). Recess <= 2 mm on every link. Fingers: covering pieces (octree, recess ~0) whose
# protrusion is <= 0.5 mm on the grip face and <= 2 mm on backs and sides (grip face = look normal within 45 deg of the
# closing direction); the pieces holding mostly steel-strip look get its material (groups.steel_strip). Pads:
# inset hulls on the cup plus 16 rim hulls (the rim is what touches a flat object; flush with the look's top, grip-face protrusion
# 0.23 mm); the pad's original box stays the primary pad geom (first colliding geom of the body: the tests and the grip rig look it
# up) and becomes the centre piece of the cup; the sectors follow it. Tubes: one box per wall. Lift and base (open
# shells, openings over 10 mm stay open; the lift's mast channel is capped): covering pieces within 5 mm. The base keeps its casters
# and fenders. Head, head pan/tilt and nav camera: covering pieces within 5 mm. The other links: hulls within 5 mm (8 as a recorded
# exception). Speed pass: neighbouring pieces merged while every judge gate holds
# (fewer geoms, same fidelity); links within 5 mm stay within 5 mm on the official and the dense judge, recorded exceptions (base,
# lift, arm l0) within 0.2 mm of their deterministic dense judge numbers; the right finger's 5.6 mm
# through-hole in the tip plate is open again (grip face 1.09 -> 0.40 mm). Numbers per body in collision.npz "speed".
REFIT_BODIES = (
    "link_gripper_finger_left",
    "link_gripper_finger_right",
    "link_arm_l0",
    "link_arm_l1",
    "link_arm_l2",
    "link_arm_l3",
    "link_arm_l4",
    "link_DW3_wrist_pitch",
    "link_SG3_gripper_body",
    "link_wrist_yaw",
    "rubber_tip_left",
    "rubber_tip_right",
    "base",
    "link_lift",
    "link_head",
    "link_head_pan",
    "link_head_tilt",
    "link_SE3_head_nav_cam",
)
# ArUco tags: their collision geoms are 0.15-0.25 mm thin plates (thin geoms defeat on-demand speculative contacts); each tag lies on
# its parent link, whose collision covers the tag's look within 2 mm (measured on this geometry, see the report), so they no longer
# collide (mass and inertia unchanged)
ARUCO_NONCOLLIDING = (
    "link_aruco_right_base",
    "link_aruco_left_base",
    "link_aruco_top_wrist",
    "link_aruco_inner_wrist",
    "link_SG3_aruco_d405",
    "link_SG3_gripper_left_finger_aruco",
    "link_SG3_gripper_right_finger_aruco",
    "link_aruco_shoulder",
)
# geom types a refit replaces (default: the collision meshes); the pads' collision box stays the primary pad geom (first colliding
# geom of the body, which the tests and the grip rig look up) and becomes the first fitted piece
REFIT_REPLACES = {"rubber_tip_left": (mujoco.mjtGeom.mjGEOM_BOX,), "rubber_tip_right": (mujoco.mjtGeom.mjGEOM_BOX,)}
KEEP_PRIMARY = ("rubber_tip_left", "rubber_tip_right")
# Drive wheel look (measured): tyre r 50.4-50.8 mm over the full 25.4 mm width, hub disc on the outer half (0-12.7 mm), a dish on the
# inner half (rim r 42-50.8, boss r 11.8), an axle stub r 4 mm reaching 80 mm into the base
WHEEL_RIM_SECTORS = 8
WHEEL_TREAD_HALF = 0.0015
WHEEL = dict(
    width=0.0254,
    disc=0.0127,
    face=0.0035,
    rim_in=0.0422,
    boss_r=0.0118,
    axle_r=0.0040,
    axle_end=0.080,
    spokes=6,
    spoke_deg=dict(left=30.0, right=0.0),
    spoke_half=0.005,
)  # 6 spokes at 30 (left) or 0 (right) + 60 k degrees, 3-10 mm wide, from the face plate to 12.7 mm deep
SHELL_MAXHULLVERT = 48
_RAW = None


def _raw_model():
    global _RAW
    if _RAW is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _RAW = compile_spec(mujoco.MjSpec.from_file(params.MENAGERIE_XML))
    return _RAW


def _visual_body_points(body, mesh, n=4000, seed=0):
    """Vertices of the visual mesh mesh on body in the Menagerie original plus points sampled on its surface (body frame)."""
    m = _raw_model()
    b = m.body(body).id
    for g in range(m.ngeom):
        if (
            m.geom_bodyid[g] == b
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and m.geom_contype[g] == 0
            and m.mesh(m.geom_dataid[g]).name == mesh
        ):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            f = m.mesh_face[m.mesh_faceadr[mid] : m.mesh_faceadr[mid] + m.mesh_facenum[mid]]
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
    g = spec.body(body).add_geom(
        name=name,
        type=mujoco.mjtGeom.mjGEOM_MESH,
        meshname="u1_" + name,
        group=3,
        contype=1,
        conaffinity=1,
        mass=0,
        rgba=[0.9, 0.5, 0.2, 0.4],
    )
    _material(g, material)
    return g


def _refit(spec):
    import os

    from robocare.robots import meshpack

    data = meshpack.fit_data(os.path.join(os.path.dirname(os.path.abspath(__file__)), "collision.npz"))["bodies"]
    T = mujoco.mjtGeom
    for bname in REFIT_BODIES:
        if (
            bname not in data
        ):  # not fitted yet: keeps its vendor collision (stretch3_fit reads the look from such a model)
            continue
        body = spec.body(bname)
        old = [
            g
            for g in body.geoms
            if (g.contype or g.conaffinity) and g.type in REFIT_REPLACES.get(bname, (T.mjGEOM_MESH,))
        ]
        for g in old:
            g.contype, g.conaffinity = 0, 0
        short = bname.replace("link_", "")
        strip = set(data[bname].get("groups", {}).get("steel_strip", []))
        for k, V in enumerate(data[bname]["pieces"]):
            name = f"{short}_piece{k:02d}"
            if isinstance(V, dict):
                kw = dict(
                    type=getattr(T, "mjGEOM_" + V["type"].upper()),
                    size=list(V["size"]),
                    pos=list(V["pos"]),
                    quat=list(V["quat"]),
                )
                if k == 0 and bname in KEEP_PRIMARY:
                    # the primary geom keeps its place (first colliding geom of the body) and identity; it becomes the first piece
                    g = old[0]
                    g.type, g.size, g.pos, g.quat = kw["type"], kw["size"], kw["pos"], kw["quat"]
                    g.contype, g.conaffinity = 1, 1
                    continue
                g = body.add_geom(name=name, group=3, contype=1, conaffinity=1, mass=0, rgba=[0.9, 0.5, 0.2, 0.4], **kw)
            else:
                mesh = spec.add_mesh(name="u1_" + name)
                mesh.uservert = np.asarray(V, float).ravel().tolist()
                g = body.add_geom(
                    name=name,
                    type=T.mjGEOM_MESH,
                    meshname="u1_" + name,
                    group=3,
                    contype=1,
                    conaffinity=1,
                    mass=0,
                    rgba=[0.9, 0.5, 0.2, 0.4],
                )
            _material(g, "plastic_hard")
            if k in strip:
                # the two spring-steel strips: contype 1 / conaffinity 2 touches everything that has bit 1 in either mask (the room,
                # the resident's contact body, the rest of the robot) but not the other strip: closed (command 0, the pads just
                # touching) the rigid strips overlap each other, as their looks do; the real strips flex
                g.contype, g.conaffinity = 1, 2


def _wheel_pieces(spec):
    """Drive wheel: the ellipsoid (floor contact) and around it the hub's face plate as a short cylinder (3.5 mm deep, inside the tyre
    envelope: 0.8 mm under the tyre radius), the tyre and rim as 8 sector hulls over the full width, the 6 spokes behind the face
    plate as boxes, the boss and the axle stub as cylinders. The windows between the spokes stay open (the hub is fitted
    with a short cylinder inside the tyre envelope rather than dropped: the face plate is flush with the tyre's side face, so the
    tyre alone does not cover it)."""
    W = WHEEL
    r_out = params.BASE["wheel_diameter_m"] / 2 - WHEEL_SHELL_INSET
    for side in ("left", "right"):
        wheel = spec.body(f"link_{side}_wheel")
        ell = [g for g in wheel.geoms if g.type == mujoco.mjtGeom.mjGEOM_ELLIPSOID][0]
        sz = 1.0 if ell.pos[2] > 0 else -1.0  # the wheel's outer face is at z = 0, its width runs to sz × 25.4 mm
        # the ellipsoid's own half width (12.5 mm, the whole tyre) would fill the dish of the inner half (13 mm out of the look); the
        # pieces below hold the tyre's width, so the ellipsoid keeps only a 1.5 mm half width about the same centre plane (same single
        # floor contact point and radius, so the same drive behaviour)
        ell.size = [ell.size[0], ell.size[1], WHEEL_TREAD_HALF]
        sh = spec.geom(f"{side}_wheel_shoulder_shell")
        sh.size = [r_out, W["face"] / 2, 0]
        sh.pos = [0.0, 0.0, sz * W["face"] / 2]
        th = np.linspace(0, 2 * np.pi / WHEEL_RIM_SECTORS, 8)
        for k in range(WHEEL_RIM_SECTORS):
            a = th + k * 2 * np.pi / WHEEL_RIM_SECTORS
            pts = [
                [r * np.cos(t), r * np.sin(t), sz * z]
                for r in (W["rim_in"], r_out)
                for t in a
                for z in (W["face"] - 0.0005, W["width"])
            ]
            name = f"{side}_wheel_rim{k}"
            mesh = spec.add_mesh(name="u1_" + name)
            mesh.uservert = np.asarray(pts, float).ravel().tolist()
            g = wheel.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname="u1_" + name,
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
                rgba=[0.2, 0.2, 0.2, 0.4],
            )
            _material(g, "rubber_wheel")
            g.condim = 3
        for k in range(W["spokes"]):
            t = np.radians(W["spoke_deg"][side] + k * 360.0 / W["spokes"])
            rc, rh = (W["boss_r"] + W["rim_in"]) / 2, (W["rim_in"] - W["boss_r"]) / 2
            z0, z1 = W["face"] - 0.0005, W["disc"]
            g = wheel.add_geom(
                name=f"{side}_wheel_spoke{k}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=[rh, W["spoke_half"], (z1 - z0) / 2],
                pos=[rc * np.cos(t), rc * np.sin(t), sz * (z0 + z1) / 2],
                quat=[np.cos(t / 2), 0.0, 0.0, np.sin(t / 2)],
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
                rgba=[0.2, 0.2, 0.2, 0.4],
            )
            _material(g, "plastic_hard")
        for name, r, z0, z1 in (
            (f"{side}_wheel_boss", W["boss_r"], W["face"] - 0.0005, W["width"]),
            (f"{side}_wheel_axle", W["axle_r"], W["width"] - 0.0005, W["axle_end"]),
        ):
            g = wheel.add_geom(
                name=name,
                type=mujoco.mjtGeom.mjGEOM_CYLINDER,
                size=[r, (z1 - z0) / 2, 0],
                pos=[0.0, 0.0, sz * (z0 + z1) / 2],
                group=3,
                contype=1,
                conaffinity=1,
                mass=0,
                rgba=[0.2, 0.2, 0.2, 0.4],
            )
            _material(g, "plastic_hard")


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
    _hull_geom(
        spec,
        "link_SE3_head_nav_cam",
        "nav_cam_shell",
        _visual_body_points("link_SE3_head_nav_cam", "link_SE3_head_nav_cam"),
    )
    # 3 head: the only collision geom is the hull of link_head_10, and the bottom plate of the head shell (link_head_11) is 6 mm lower; the hull of link_head_11 is added
    _hull_geom(spec, "link_head", "head_bottom_shell", _visual_body_points("link_head", "link_head_11"))
    # 4 the spring-steel strips on the inside of the fingers (link_SG3_gripper_inner_finger) had no collision geom; they are now
    #   pieces of the finger refit (_refit, collision.npz group steel_strip, not in contact with each other). They touch the
    #   block at 125-130 mm openings and take part of the grip force there, so grip_table.json was re-measured on this model
    #   (rows below 125 mm reproduced unchanged)
    # 5 drive wheel tyre shoulders
    for side in ("left", "right"):
        wheel = spec.body(f"link_{side}_wheel")
        ell = [g for g in wheel.geoms if g.type == mujoco.mjtGeom.mjGEOM_ELLIPSOID][0]
        g = wheel.add_geom(
            name=f"{side}_wheel_shoulder_shell",
            type=mujoco.mjtGeom.mjGEOM_CYLINDER,
            size=[params.BASE["wheel_diameter_m"] / 2 - WHEEL_SHELL_INSET, ell.size[2], 0],
            pos=list(ell.pos),
            quat=list(ell.quat),
            group=3,
            contype=1,
            conaffinity=1,
            mass=0,
            rgba=[0.2, 0.2, 0.2, 0.4],
        )
        _material(g, "rubber_wheel")
        g.condim = 3


# Thin look geoms on colliding links (zero-thickness geoms defeat on-demand speculative contacts): the base's
# light bar, power button and hand-crush sticker decals (0-0.009 mm thick), the head's reflective trims (0.23-0.25 mm) and the D405's
# lens and front plate (0.1 mm) set their link's thinnest geom to ~0, so every pair of that link was "fast" for the engine (all
# against all, every step, idle included) and the on-demand switch kept speculative contacts on. They move, unchanged (mesh, pose,
# material, mass), into a jointless child body <link>_thin_look that has no colliding geom and never enters a body pair; the child
# is welded to its link, so the link's composite mass and inertia (and the robot's) stay the same.
THIN_LOOK_M = 5e-4


def _thin_look_children(spec):
    """Move every non-colliding geom thinner than THIN_LOOK_M (smallest half-size of its box) off the links that collide into a
    welded child body. Returns {link: geoms moved}."""
    from robocare.physics import speed

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m = compile_spec(spec)
    moved = {}
    for b in list(spec.bodies):
        if not b.name or b.name == "world":
            continue
        bid = m.body(b.name).id
        g0, n = int(m.body_geomadr[bid]), int(m.body_geomnum[bid])
        if n <= 0 or not any(m.geom_contype[g0 + i] or m.geom_conaffinity[g0 + i] for i in range(n)):
            continue
        gs = list(b.geoms)
        assert len(gs) == n
        thin = [
            g
            for i, g in enumerate(gs)
            if not (g.contype or g.conaffinity) and float(m.geom_aabb[g0 + i, 3:].min()) < THIN_LOOK_M
        ]
        if not thin:
            continue
        nb = b.add_body()
        nb.name = b.name + "_thin_look"
        for g in thin:
            name = g.name
            ng = speed._copy_geom(nb, g)
            spec.delete(g)
            if name:
                ng.name = name
        moved[b.name] = len(thin)
    return moved


def build(mass_kg=params.MASS_KG):
    """The patched whole-robot MjSpec. Root body base (with free joint base_free), origin at the ground projection of the midpoint of
    the drive wheel axle, x forward."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        spec = mujoco.MjSpec.from_file(params.MENAGERIE_XML)
    spec.modelname = "stretch3"
    for k in list(spec.keys):
        spec.delete(k)
    copy_physics(spec)

    base = spec.body("base_link")
    base.name = "base"
    for e in list(spec.excludes):  # contact exclusions of the original model that refer to base_link follow the rename
        if e.bodyname1 == "base_link":
            e.bodyname1 = "base"
        if e.bodyname2 == "base_link":
            e.bodyname2 = "base"
        if {e.bodyname1, e.bodyname2} == {"rubber_tip_left", "rubber_tip_right"}:
            spec.delete(
                e
            )  # the original model lets the two pads pass through each other; fully closed (-100) the real pads press against each other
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
                g.size = [params.BASE["wheel_diameter_m"] / 2, params.BASE["wheel_diameter_m"] / 2, g.size[1]]
                _material(g, "rubber_wheel")
                g.condim = 3
        j = spec.joint(f"joint_{side}_wheel")
        j.damping, j.stiffness, j.frictionloss, j.armature = (
            [0.0, 0, 0],
            [0.0, 0, 0],
            WHEEL_FRICTIONLOSS,
            params.WHEEL_ARMATURE,
        )
        _general(spec, f"{side}_wheel", WHEEL_KP, WHEEL_KV, params.BASE["wheel_torque_max_nm"], f"joint_{side}_wheel")
    # Front fenders of the drive wheels: the foremost point of the base collision mesh (hull) is at x = 0.0485, that of the drive wheels
    # at 0.0508, so the wheels stick out 2.3 mm beyond the shell and pushing against a wall means the tyre rubs on the wall: the front
    # edge turns downwards, wall friction carries the wheel upwards and the robot hops at the foot of the wall (wheel normal force
    # jumping between 0 and 2 kN). On the real robot the wheels are inside the shell (official footprint 33 cm, the model mesh only
    # 32.5 cm), so a massless plate is added in front of each wheel, front edge at x = 0.054 (footprint exactly 33.0 cm)
    for side, sy in (("left", 1), ("right", -1)):
        base.add_geom(
            name=f"fender_{side}",
            type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[0.0025, 0.0125, 0.035],
            pos=[0.0515, sy * 0.1579, 0.055],
            mass=0,
            group=3,
            rgba=[0.2, 0.2, 0.2, 0.0],
        )
        _material(spec.geom(f"fender_{side}"), "plastic_hard")
    for g in base.geoms:
        if g.type == mujoco.mjtGeom.mjGEOM_SPHERE:  # casters: official omni wheel diameter 50 mm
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
    _wheel_pieces(spec)
    _refit(spec)
    for bname in ARUCO_NONCOLLIDING:
        for g in spec.body(bname).geoms:
            g.contype, g.conaffinity = 0, 0
    _thin_look_children(spec)
    for b1, b2 in SELF_EXCLUDES:
        spec.add_exclude(bodyname1=b1, bodyname2=b2)

    # make the mass up to the official value: the difference goes to the base (the battery is in the base)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m0 = compile_spec(spec)
    extra = mass_kg - float(m0.body_subtreemass[m0.body("base").id])
    for g in base.geoms:  # the shell mesh that carries the base mass (group 3; it no longer collides since the refit)
        if g.group == 3 and g.type == mujoco.mjtGeom.mjGEOM_MESH and not math.isnan(g.mass) and g.mass > 1:
            g.mass = g.mass + extra
            break

    # G5: lift, telescoping arm
    spec.joint("joint_lift")
    _general(spec, "lift", LIFT_KP, LIFT_KV, params.LIFT["force_max_n"], "joint_lift")
    for n in ARM_JOINTS:
        spec.joint(n).damping = [ARM_JOINT_DAMPING, 0, 0]
    _general(spec, "arm", ARM_KP, ARM_KV, params.ARM["force_max_n"], "extend", trntype=mujoco.mjtTrn.mjTRN_TENDON)

    # G3, G4: servos
    for key, jname in DXL_JOINT.items():
        cfg = params.DXL[key]
        j = spec.joint(jname)
        j.range = list(cfg["range_rad"])
        j.damping = [
            cfg["damping"],
            0,
            0,
        ]  # originally 1 (wrist yaw 7): with 7 N·m·s/rad on the wrist yaw, 4.56 N·m turns only 0.65 rad/s
        torque = cfg["torque_max_nm"]
        kp = torque / SERVO_SATURATE_RAD
        _general(spec, key, kp, 0.0, torque, jname, ctrlrange=cfg["range_rad"])
    # gripper
    _general(
        spec,
        "gripper",
        GRIP_KP,
        GRIP_KV,
        GRIP_SLIDE_FORCE_MAX,
        "joint_gripper_slide",
        ctrlrange=(GRIP_CTRL[0], GRIP_CTRL[1] + 0.005),
    )

    # cameras: vertical field of view and resolution of the official models
    for cam in spec.cameras:
        c = params.CAMERAS.get(cam.name)
        if c:
            cam.fovy = c["vfov_deg"]
            cam.resolution = list(c["resolution"])
    # servo damping is critical damping: needs the compiled rotational inertia (measured at the stowed posture qpos0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        m1 = compile_spec(spec)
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
    from robocare.robots import hands

    hands.apply_pad_contact(spec, "stretch3")
    return spec
