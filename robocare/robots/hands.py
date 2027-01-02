"""The hands of the four robots, taken out of each patched whole robot (build() of robocare/robots/<robot>/).

Hands are not taken from the Menagerie originals: the changes the packages make to the hands of the whole robots (Stretch pad
thickness and gimbal stiffness, TIAGo finger convex decomposition and 16 N, RB-Y1 second finger rotated by 180° and 0-49 N, G1 finger
joint torques and friction) must be the same in the free-floating gripper tests.

Two ways to take them:
    hand(robot)   the hand only: last link plus fingers, wrist joint removed (welded to a mount). For the free-floating gripper tests
                  that check the physics of the tasks.
    arm(robot)    the whole arm plus hand (Menagerie original, only for demo footage, not part of physics acceptance; the G1 whole
                  robot has torque motors and cannot hold its arm up without GR00T).

The pad contact parameters of the whole robot and of the free-floating hand come from one function, apply_pad_contact(spec, robot)
(called in each robot's build(); the free-floating hand is taken from the result of build()):
    pads: the rubber grade of the project's material table (MATERIALS["rubber"] and CONTACT["rubber"] in robocare/physics/materials.py:
          friction 0.9 / 0.01 / 0.001, solref 0.008 1.5, solimp 0.99 0.999 0.001 0.5 2, priority 0), condim at least 4.
          Which geoms count as pads is in hand_layout() (two hands, left and right named after each robot's naming). Menagerie's
          soft parameters (G1) and TIAGo's finger friction 1.0 are not kept.
          Exception: Stretch pads have priority 1 (see the comment on PAD_PRIORITY), the other three priority 0.
          The priority-0 pads (TIAGo++, RB-Y1, G1) take solref PAD_SOLREF (10 ms) instead of the rubber grade's 8 ms; see the comment there.
    the other geoms of the G1 hand: the hard plastic grade (Menagerie has solref 0.02 1, solimp 0.9 0.95).
Further changes on the free-floating gripper only (only in hand(), the whole robot is unchanged):
    G1 hand: in the whole robot these are torque motors, with a PD computed by sdk.py every step: τ = kp·(q_target − q) − kd·dq,
          kp = max(1.5, torque limit / 0.05 rad), kd = 2√(kp × reflected inertia), then clipped to min(active motor limit, torque
          limit) (sdk._hand_step: thumb base 0.86, the others 0.49 N·m; the back-driven 1.37 / 2.45 are cut by the same torque limit).
          Free-floating there is no sdk, so the same formula is implemented as a position servo (MuJoCo actuator force =
          kp·(ctrl − q) − kd·dq, clipped by forcerange; ctrl is still the target angle, so tests that write ctrl need no change);
          set_servo / servo_gains set kp and forcerange together from the torque limit, the same as grip_raw of the whole robot.
          The only difference is the damping term: sdk computes it explicitly every step, here the integrator handles it implicitly.
    opening range, grip force limit: from the package's specs.yaml. The maximum opening is the smaller of "measured on the model"
          and "spec sheet"; the grip force limit is converted to actuator force by calibration.

The grasp frame of each hand is not written by hand but measured from geometry: open the hand, take the collision vertices of the two
finger groups,
    closing direction y = the line between the centres of the two groups of fingertips; approach direction z = from the hand root
    towards the fingertips, perpendicular to y; origin between the two groups of fingertips, 12 mm back from the foremost fingertip.
G1 is still measured on the Menagerie original: g1.model.build() itself uses the result of measure("g1") to place the pressure points
and the end site (the patch does not change the finger geometry, so the result is the same); measuring the new whole robot would be a
circular call.

    .runtime/venv/bin/python -m robocare.robots.hands        # prints the measurements of the four hands
"""

import os
import warnings
from types import SimpleNamespace

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robocare.paths import PACKAGE, THIRD_PARTY
from robocare.physics.model import PHYSICS
from robocare.physics.serial_compile import compile_spec
from robocare.robots import meshpack

MENAGERIE = os.path.join(THIRD_PARTY, "mujoco_menagerie")
TIP_BACK = 0.012  # how far the grasp frame origin sits back from the foremost fingertip
PAD_MATERIAL = "rubber"  # material grade of the pads (materials.py)
# active output of Dex3 F-1515-108 (first value of gripper.joint_torque_nm in g1/specs.yaml); full torque limit of the
# free-floating gripper (the full cap of grip_raw in the whole robot)
G1_DRIVE_NM = 0.49
G1_THUMB0_DRIVE_NM = (
    0.86  # active output of the thumb base F-1515-214 (THUMB0_DRIVE_MAX in g1/sdk.py; the motor model is assumed)
)
G1_SATURATE_RAD = 0.05  # an error of 0.05 rad gives the full limit
G1_KP_MIN = 1.5  # kp of the official Dex3 example (HAND_EXAMPLE in g1/sdk.py); the kp of grip_raw is not below it
G1_ARMATURE = 0.01  # kg m², joint default in g1_with_hands.xml
G1_KD = 2.0 * (G1_ARMATURE * G1_DRIVE_NM / G1_SATURATE_RAD) ** 0.5
G1_CLOSE_S = 1.25  # full stroke, chosen to reduce impacts on first contact

_G1_FINGERS = ["thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1"]
HANDS = dict(
    stretch3=dict(
        label="Stretch 3 gripper SG3",
        package="stretch3",
        model="hello_robot_stretch_3/stretch.xml",
        root="link_SG3_gripper_body",
        drop_joints=["joint_wrist_roll"],
        drop_actuators=["wrist_roll"],
        groups=(["link_gripper_finger_left"], ["link_gripper_finger_right"]),
        grip_act=["gripper"],
        ends=([0.04], [-0.02]),
        pads=dict(bodies=["rubber_tip_left", "rubber_tip_right"]),
        arm_root="link_arm_l4",
    ),
    tiago_dual=dict(
        label="TIAGo++ parallel gripper (left)",
        package="tiago_dual",
        model="pal_tiago_dual/tiago_dual_position.xml",
        root="arm_left_7_link",
        drop_joints=["arm_left_7_joint"],
        drop_actuators=["arm_left_7_joint_position"],
        groups=(["gripper_left_left_finger_link"], ["gripper_left_right_finger_link"]),
        grip_act=["gripper_left_left_finger_joint_position", "gripper_left_right_finger_joint_position"],
        ends=([0.045, 0.045], [0.0, 0.0]),
        pads=dict(bodies=["gripper_left_left_finger_link", "gripper_left_right_finger_link"]),
        opening="tips",
        arm_root="arm_left_1_link",
    ),
    rby1a=dict(
        label="RB-Y1 standard gripper (right)",
        package="rby1a",
        model="rainbow_robotics_rby1/rby1a_1.2.xml",
        root="link_right_arm_6",
        drop_joints=["right_arm_6"],
        drop_actuators=["right_arm_6_pos", "right_arm_6_ff"],
        groups=(["ee_finger_r1"], ["ee_finger_r2"]),
        grip_act=["right_finger_act"],
        ends=([-0.05], [0.0]),
        pads=dict(bodies=["ee_finger_r1", "ee_finger_r2"], meshes=["EE_FINGER_0"]),
        arm_root="link_right_arm_0",
    ),
    g1=dict(
        label="G1 Dex3-1 hand (left)",
        package="g1",
        model="unitree_g1/g1_with_hands.xml",
        root="left_wrist_yaw_link",
        drop_joints=["left_wrist_yaw_joint"],
        drop_actuators=["left_wrist_yaw_joint"],
        groups=(
            ["left_hand_thumb_1_link", "left_hand_thumb_2_link"],
            ["left_hand_middle_0_link", "left_hand_middle_1_link", "left_hand_index_0_link", "left_hand_index_1_link"],
        ),
        grip_act=[f"left_hand_{n}_joint" for n in _G1_FINGERS],
        ends=(
            [0.0, -0.2, 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 1.2, -1.1, -1.2, -1.1, -1.2],
        ),  # open and closed postures (g1/driver.py uses them too; the right hand mirrors the signs).
        #   thumb_2 closed 1.2 rad (range 0..1.745, right -1.745..0): the grip on the test block is 10.9 N (0.8 rad gave ~8 N; check >= 10 N)
        pads=dict(
            bodies=[f"left_hand_{n}_link" for n in ("thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")]
        ),
        shell="plastic_hard",
        servo=dict(
            kp=G1_DRIVE_NM / G1_SATURATE_RAD,
            kd=G1_KD,
            drive_nm=G1_DRIVE_NM,
            saturate_rad=G1_SATURATE_RAD,
            kp_min=G1_KP_MIN,
            motor_nm=[G1_THUMB0_DRIVE_NM] + [G1_DRIVE_NM] * 6,
        ),
        close_s=G1_CLOSE_S,
        arm_root="left_shoulder_pitch_link",
    ),
)
_CACHE = {}
_BUILT = {}


def _package(robot):
    import importlib

    return importlib.import_module("robocare.robots." + HANDS[robot]["package"])


def _built(robot):
    """The whole robot's MjSpec (the package's build()), built once per robot; returns a copy each time."""
    if robot not in _BUILT:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _BUILT[robot] = _package(robot).build()
    return _BUILT[robot].copy()


def _menagerie(robot):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mujoco.MjSpec.from_file(os.path.join(MENAGERIE, HANDS[robot]["model"]))


def _strip(spec, robot, keep_wrist=False):
    cfg = HANDS[robot]
    for key in list(
        spec.keys
    ):  # keyframe lengths no longer match the model once joints and actuators are removed, so drop them
        spec.delete(key)
    if not keep_wrist:
        for name in cfg["drop_actuators"]:
            a = spec.actuator(name)
            if a is not None:
                spec.delete(a)
        for name in cfg["drop_joints"]:
            spec.delete(spec.joint(name))
    return spec


def _source(robot, keep_wrist=False, menagerie=False):
    """The whole-robot spec the hand is taken from: the package's build() by default; with menagerie=True the Menagerie original (only
    for measuring G1 and for arm())."""
    spec = _menagerie(robot) if menagerie else _built(robot)
    return _strip(spec, robot, keep_wrist)


def _measure_from_menagerie(robot):
    return robot == "g1"


def _under_spec(spec, root_name):
    """All bodies of the subtree root_name in spec."""
    out, todo = [], [spec.body(root_name)]
    while todo:
        b = todo.pop()
        out.append(b)
        todo.extend(b.bodies)
    return out


def _set_material(geom, material):
    from robocare.physics import materials

    m = materials.MATERIALS[material]
    c = materials.contact_class(materials.contact_of(material))
    geom.friction = [m["mu"], m["tors"], m["roll"]]
    geom.solref = [float(x) for x in c["solref"].split()]
    geom.solimp = [float(x) for x in c["solimp"].split()]
    geom.priority = int(m.get("priority", 0))


def _is_pad(cfg, body_name, geom):
    pads = cfg.get("pads") or {}
    if body_name not in pads.get("bodies", ()):
        return False
    meshes = pads.get("meshes")
    return not meshes or geom.meshname in meshes


# How many hands each robot has, and the names of each hand's root and pads (names in the whole robot, without the attach prefix).
# interface.hand_geoms uses the same set.
HAND_SIDES = dict(stretch3=("right",), tiago_dual=("left", "right"), rby1a=("right", "left"), g1=("left", "right"))
SHELL = dict(
    g1="plastic_hard"
)  # material grade for all hand geoms other than pads (only G1, which has Menagerie's soft parameters otherwise)
# Per-robot exception: the priority of the pads. Default 0 (contact parameters mixed in series with the other side, friction the larger
# of the two); Stretch uses 1 (contact uses only the pad's own parameters), because Stretch's pads are compliant parts on a gimbal joint:
# at openings of 30-65 mm the two pads sit at an angle and wedge the object by friction, and this range is very sensitive to how the
# contact parameters are mixed - with priority 0 the grip force from the whole robot's opening lookup table is off by 37.6% (criterion
# 10%) and the gimbal keeps shaking at full force; with priority 1 the grip force varies smoothly with the opening. The same for the
# whole robot and the free-floating hand.
PAD_PRIORITY = dict(stretch3=1)
# Time constant of the priority-0 pads (TIAGo++, RB-Y1, G1), replacing the rubber grade's 0.008: with the world default at 4 ms
# a pad mixed with a hard object came to 0.007 (MuJoCo 4.0 weights 3 : 1; 0.0076 in series under 4.1), and there TIAGo++'s 2 kg hold at full reach fails. The hold
# fails through a seating transient right after the box is let go (the box rocks between the two finger hulls, the contact count
# flips 1-2 <-> 5-8, the normal force dips to 0-14 N for tens of ms) and depends on sub-millimetre placement, so it was measured over
# placement grids (box moved +-1.5 mm, slip >= 5 mm counted as a failure): mixed 0.007 (pads 8 ms, objects 4 ms) 17/35 fail;
# world 5 ms with 8 ms pads (mixed 0.00725) 4/21; pads 10 ms (mixed 0.0085) 3/48; pads 12 ms 1/18;
# pads 14 ms 5/40. A fixed mixed value of 0.0072 or below failed every time, and 0.008 failed alone at the nominal placement, so
# the pads sit at 10 ms: mixed 0.0085 with hard objects, 0.009 with rubber, 0.010 with the soft grade. Static pad penetration
# at the 32 N grip: 0.023 mm (8 ms: 0.019). Stretch (priority 1, its own 8 ms only) is not affected by the world default and
# keeps the rubber grade, which its measured grip table depends on.
from robocare.physics.materials import PAD_SOLREF  # (the value and class live in materials.SPECIAL["pad"])


def hand_layout(robot, side):
    """(hand root body name, list of pad body names, pad mesh names or None). The same set as HANDS[robot]["pads"], with names per side."""
    if robot == "stretch3":
        return "link_SG3_gripper_body", ["rubber_tip_left", "rubber_tip_right"], None
    if robot == "tiago_dual":
        return f"arm_{side}_7_link", [f"gripper_{side}_left_finger_link", f"gripper_{side}_right_finger_link"], None
    if robot == "rby1a":
        x = side[0]
        return f"link_{side}_arm_6", [f"ee_finger_{x}1", f"ee_finger_{x}2"], ["EE_FINGER_0"]
    if robot == "g1":
        return (
            f"{side}_wrist_yaw_link",
            [f"{side}_hand_{n}_link" for n in ("thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")],
            None,
        )
    raise ValueError(f"unknown robot {robot!r}; the current line-up: {tuple(HAND_SIDES)}")


def apply_pad_contact(spec, robot, sides=None):
    """Shared by the whole robot and the free-floating hand: for the hands of this robot in spec (the package's whole-robot MjSpec,
    names without prefix; without sides, all hands), sets the pads to the rubber grade (PAD_MATERIAL) with condim at least 4, and the
    other G1 hand geoms to the hard plastic grade. Only colliding geoms are touched. Returns how many geoms were changed.
    Each robot's build() calls it at the end; the free-floating gripper takes its hand from the result of build(), so both are
    identical geom by geom."""
    n = 0
    for side in sides or HAND_SIDES[robot]:
        root, pad_bodies, meshes = hand_layout(robot, side)
        if spec.body(root) is None:
            continue
        for body in _under_spec(spec, root):
            for geom in body.geoms:
                if geom.contype == 0 and geom.conaffinity == 0:
                    continue
                if body.name in pad_bodies and (not meshes or geom.meshname in meshes):
                    _set_material(geom, PAD_MATERIAL)
                    geom.condim = max(int(geom.condim), 4)
                    geom.priority = PAD_PRIORITY.get(robot, geom.priority)
                    if not PAD_PRIORITY.get(robot):
                        geom.solref = [float(x) for x in PAD_SOLREF.split()]
                    n += 1
                elif SHELL.get(robot):
                    _set_material(geom, SHELL[robot])
                    n += 1
    return n


def _prepare(spec, robot):
    """The hand for the free-floating gripper: contact parameters of the pads and the other hand geoms as in the whole robot
    (apply_pad_contact, already called in build(); calling it again is idempotent); G1's finger motors become position servos. Only
    this spec is changed."""
    cfg = HANDS[robot]
    apply_pad_contact(spec, robot)
    servo = cfg.get("servo")
    if servo:
        set_servo(spec, robot, servo["drive_nm"])
    return spec


def dex3_gains(cap_nm, armature=G1_ARMATURE):
    """Damp near critical using the reflected motor inertia."""
    kp = max(G1_KP_MIN, float(cap_nm) / G1_SATURATE_RAD)
    return kp, 2.0 * (float(armature) * kp) ** 0.5


def servo_gains(robot, cap_nm):
    """Servo parameters of the G1 fingers at torque limit cap_nm, the same as grip_raw in g1/driver.py + sdk._hand_step of the whole
    robot: returns (kp, kd, output limit of each motor)."""
    servo = HANDS[robot]["servo"]
    kp, kd = dex3_gains(cap_nm)
    tops = [min(float(m), float(cap_nm)) for m in servo["motor_nm"]]
    return kp, kd, tops


def set_servo(spec, robot, cap_nm):
    """Turns the finger actuators of this hand in spec into position servos with the PD of the whole robot's sdk (torque limit cap_nm)."""
    cfg = HANDS[robot]
    kp, kd, tops = servo_gains(robot, cap_nm)
    for name, top in zip(cfg["grip_act"], tops):
        a = spec.actuator(name)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[:3] = [kp, 0, 0]
        a.biasprm[:3] = [0, -kp, -kd]
        a.forcelimited = True
        a.forcerange = [-top, top]
    return spec


def excludes(robot, root=None, menagerie=False):
    """The contact exclusion pairs of the whole robot model whose two bodies are both inside the extracted subtree. Attaching does not
    carry them over, so they have to be added (TIAGo's two fingers open only because of this: without them the convex hulls of the
    fingers push against each other and the hand opens only 11 mm)."""
    cfg = HANDS[robot]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = compile_spec(_menagerie(robot) if menagerie else _built(robot))
    top = full.body(root or cfg["root"]).id
    inside = set(_under(full, top))
    pairs = []
    for signature in full.exclude_signature:
        a, b = int(signature) >> 16, int(signature) & 0xFFFF
        if a in inside and b in inside:
            pairs.append((full.body(a).name, full.body(b).name))
    return pairs


def add_excludes(spec, robot, prefix, root=None, menagerie=False):
    for a, b in excludes(robot, root, menagerie):
        spec.add_exclude(bodyname1=prefix + a, bodyname2=prefix + b)


def _alone(robot, menagerie=False):
    """A small model with only this hand and no gravity, hand root at the origin."""
    cfg = HANDS[robot]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        src = _source(robot, menagerie=menagerie)
        if not menagerie:
            _prepare(src, robot)
        dst = mujoco.MjSpec()
        dst.option.gravity = [0, 0, 0]
        dst.option.integrator = (
            mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        )  # finger actuators with velocity feedback oscillate under explicit integration
        base = dst.worldbody.add_body(name="mount")
        base.ipos = [0.0, 0.0, 0.0]
        base.mass, base.inertia, base.explicitinertial = 1e3, [1e3, 1e3, 1e3], True
        base.add_joint(
            name="mount_free", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1]
        )  # the mount must be a movable body: if it is welded to the world,
        # the parent-child contact filter between hand root and fingers does not apply and the root blocks the fingers
        meshpack.attach_body(dst, base.add_frame(), src.body(cfg["root"]), "h_")
        add_excludes(dst, robot, "h_", menagerie=menagerie)
        model = compile_spec(dst)
    return model


def _under(model, top):
    out = []
    for body in range(model.nbody):
        walk = body
        while walk > 0 and walk != top:
            walk = model.body_parentid[walk]
        if walk == top and top > 0:
            out.append(body)
    return out


def _vertices(model, data, bodies):
    out = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) not in bodies or (
            model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0
        ):
            continue
        position, rotation = data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3)
        if int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = model.geom_dataid[geom]
            out.append(
                model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                @ rotation.T
                + position
            )
        else:
            size = model.geom_size[geom]
            half = np.array([size[0], size[0] if size[1] == 0 else size[1], size[0] if size[2] == 0 else size[2]])
            corners = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * half
            out.append(corners @ rotation.T + position)
    return np.concatenate(out) if out else np.zeros((0, 3))


def _pose(model, ctrl_ids, values, seconds=0.6):
    data = mujoco.MjData(model)
    data.ctrl[ctrl_ids] = values
    for _ in range(int(seconds / model.opt.timestep)):
        mujoco.mj_step(model, data)
    return data


def _gap(model, data, groups):
    a, b = _vertices(model, data, set(groups[0])), _vertices(model, data, set(groups[1]))
    axis = a.mean(0) - b.mean(0)
    axis /= np.linalg.norm(axis)
    return a, b, float((a @ axis).min() - (b @ axis).max())


def _pad_vertices(model, data, robot, group_bodies):
    """Vertices of the pad geoms of one finger group (the whole finger group if no pad meshes are defined)."""
    cfg = HANDS[robot]
    meshes = (cfg.get("pads") or {}).get("meshes")
    out = []
    for geom in range(model.ngeom):
        if int(model.geom_bodyid[geom]) not in group_bodies or (
            model.geom_contype[geom] == 0 and model.geom_conaffinity[geom] == 0
        ):
            continue
        name = model.body(int(model.geom_bodyid[geom])).name
        pads = (cfg.get("pads") or {}).get("bodies", ())
        if not any(name.endswith(p) for p in pads):
            continue
        if meshes and not (
            int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_MESH)
            and any(model.mesh(model.geom_dataid[geom]).name.endswith(m) for m in meshes)
        ):
            continue
        position, rotation = data.geom_xpos[geom], data.geom_xmat[geom].reshape(3, 3)
        if int(model.geom_type[geom]) == int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh = model.geom_dataid[geom]
            out.append(
                model.mesh_vert[model.mesh_vertadr[mesh] : model.mesh_vertadr[mesh] + model.mesh_vertnum[mesh]]
                @ rotation.T
                + position
            )
        else:
            out.append(_vertices(model, data, {int(model.geom_bodyid[geom])}))
    return np.concatenate(out) if out else _vertices(model, data, group_bodies)


def _opening(model, data, robot, groups):
    """Opening = clear distance between the two pad groups (G1, TIAGo: the whole finger groups) along the line between their centres;
    measured the same way as opening() in g1/driver.py."""
    a, b = _pad_vertices(model, data, robot, set(groups[0])), _pad_vertices(model, data, robot, set(groups[1]))
    axis = a.mean(0) - b.mean(0)
    axis /= np.linalg.norm(axis)
    return float((a @ axis).min() - (b @ axis).max())


def measure(robot):
    """Measures the grasp frame and maximum opening of this hand. Returns dict(rel_p, rel_r, max_open, open, closed, tip_ahead, source).
    The result is cached. G1 is measured on the Menagerie original (see the top of the file), the other three on the hand in the
    package's build()."""
    if robot in _CACHE:
        return _CACHE[robot]
    cfg = HANDS[robot]
    menagerie = _measure_from_menagerie(robot)
    model = _alone(robot, menagerie=menagerie)
    acts = [model.actuator("h_" + n).id for n in cfg["grip_act"]]
    root = model.body("h_" + cfg["root"]).id
    groups = [sum((_under(model, model.body("h_" + n).id) for n in names), []) for names in cfg["groups"]]

    def gap(values):
        data = _pose(model, acts, values)
        a, b, g = _gap(model, data, groups)
        return data, a, b, g

    first, second = gap(cfg["ends"][0]), gap(cfg["ends"][1])
    opened, closed = (cfg["ends"][0], cfg["ends"][1]) if first[3] >= second[3] else (cfg["ends"][1], cfg["ends"][0])
    data, a, b, _ = first if first[3] >= second[3] else second
    root_p, root_r = data.xpos[root].copy(), data.xmat[root].reshape(3, 3).copy()
    both = np.concatenate([a, b])
    rough = both.mean(0) - root_p  # rough direction from hand root to fingers
    rough /= np.linalg.norm(rough)
    reach = both @ rough
    tips_a, tips_b = a[(a @ rough) > reach.max() - 0.03], b[(b @ rough) > reach.max() - 0.03]
    if (
        len(tips_a) < 3 or len(tips_b) < 3
    ):  # one group is much shorter than the other (thumb): each takes its own foremost 3 cm
        tips_a, tips_b = a[(a @ rough) > (a @ rough).max() - 0.03], b[(b @ rough) > (b @ rough).max() - 0.03]
    y = tips_a.mean(0) - tips_b.mean(0)
    y /= np.linalg.norm(y)
    z = rough - y * (rough @ y)
    z /= np.linalg.norm(z)
    x = np.cross(y, z)
    front = min((tips_a @ z).max(), (tips_b @ z).max())  # fingertip of the shorter group
    mid = (tips_a.mean(0) + tips_b.mean(0)) / 2
    origin = mid + z * (front - TIP_BACK - mid @ z)
    tip_open = float((tips_a @ y).min() - (tips_b @ y).max())
    # Opening: clear distance between the pads (the last 3 cm of Stretch's long fingers open much wider than the pads: 196 vs 149 mm);
    # in TIAGo's finger convex pieces the ones at the finger root are close together, so the whole finger's clear distance is only
    # 40 mm; it is measured on the last 3 cm of the tips instead (88 mm, consistent with a travel of 45 mm per finger)
    max_open = tip_open if cfg.get("opening") == "tips" else _opening(model, data, robot, groups)
    frame = np.stack([x, y, z], axis=1)
    out = dict(
        rel_p=root_r.T @ (origin - root_p),
        rel_r=root_r.T @ frame,
        max_open=max_open,
        tip_open=tip_open,
        open=list(opened),
        closed=list(closed),
        tip_ahead=TIP_BACK,
        source="menagerie" if menagerie else "build",
    )
    _CACHE[robot] = out
    return out


def _open_ctrl(robot, opening, opened, closed):
    """The gripper command for an opening of exactly opening: measures the fingertip distance at 9 points between open and closed and
    interpolates linearly (free-floating, touching nothing)."""
    cfg = HANDS[robot]
    model = _alone(robot)
    acts = [model.actuator("h_" + n).id for n in cfg["grip_act"]]
    groups = [sum((_under(model, model.body("h_" + n).id) for n in names), []) for names in cfg["groups"]]
    opened, closed = np.asarray(opened, float), np.asarray(closed, float)
    shares = np.linspace(0.0, 1.0, 9)
    gaps = np.array(
        [_opening(model, _pose(model, acts, opened + s * (closed - opened)), robot, groups) for s in shares]
    )
    order = np.argsort(gaps)
    share = float(np.interp(opening, gaps[order], shares[order]))
    return (opened + share * (closed - opened)).tolist(), dict(
        shares=shares.round(3).tolist(), gaps_mm=(gaps * 1000).round(1).tolist()
    )


def specs_path(robot):
    """The robot package's specs.yaml (robot and gripper sections)."""
    return os.path.join(PACKAGE, "robots", HANDS[robot]["package"], "specs.yaml")


def vendor(robot):
    """The gripper section of the robot's specs.yaml plus pad_friction."""
    import yaml

    data = yaml.safe_load(open(specs_path(robot)))
    return dict(data["gripper"], pad_friction=data["pad_friction"])


def hand(robot):
    """For the free-floating gripper tests: returns (MjSpec, description, rel_p, rel_r, local).
    The description has hand_body, finger_bodies, finger_groups, pad_geoms (names), grip_act, grip_open, grip_closed, max_open,
    act_top, force_range_n; rel_p, rel_r are the pose of the grasp frame in the hand root frame; local is the pose of the hand root
    relative to its original parent link (attaching carries it over, so it has to be compensated)."""
    cfg = HANDS[robot]
    info = measure(robot)
    spec = _prepare(_source(robot), robot)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        full = compile_spec(_built(robot))
    body = full.body(cfg["root"]).id
    local = Rotation.from_quat(full.body_quat[body], scalar_first=True).as_matrix(), full.body_pos[body].copy()
    spec_v = vendor(robot)
    vendor_open = spec_v["opening_mm"][1] / 1000.0
    opened, closed = list(info["open"]), list(info["closed"])
    max_open = min(info["max_open"], vendor_open)
    open_note = None
    if (
        info["max_open"] > vendor_open + 0.002
    ):  # the model opens wider than the spec sheet: the open command is set to open exactly to the spec sheet opening
        opened, open_note = _open_ctrl(robot, vendor_open, opened, closed)
    if cfg.get("servo"):
        act_top = float(cfg["servo"]["drive_nm"])
    else:
        acts = [spec.actuator(n) for n in cfg["grip_act"]]
        act_top = float(max(a.forcerange[1] for a in acts))
    pads = []
    for b in _under_spec(spec, cfg["root"]):
        for k, g in enumerate(b.geoms):
            if (g.contype or g.conaffinity) and _is_pad(cfg, b.name, g):
                pads.append((b.name, k))
    desc = SimpleNamespace(
        name=robot,
        label=cfg["label"],
        hand_body=cfg["root"],
        finger_bodies=[n for names in cfg["groups"] for n in names],
        finger_groups=[list(g) for g in cfg["groups"]],
        pad_geoms=pads,
        grip_act=list(cfg["grip_act"]),
        grip_open=opened,
        grip_closed=closed,
        max_open=max_open,
        measured_open=info["max_open"],
        open_note=open_note,
        act_top=act_top,
        force_range_n=list(spec_v["grip_force_n"]),
        force_status=spec_v["status"],
        pad_material=PAD_MATERIAL,
        servo=cfg.get("servo"),
        close_s=cfg.get("close_s"),
        source="build"
        + (
            " (grasp frame measured on the Menagerie original, same finger geometry)"
            if info.get("source") == "menagerie"
            else ""
        ),
    )
    # The maximum opening is the smaller of "measured on the model" and "spec sheet": a model that opens wider than the manufacturer's
    # figure gains no advantage from it, and a model that opens less counts what it can actually open
    return spec, desc, info["rel_p"], info["rel_r"], local


def arm(robot, mount=(0.0, 0.0, 1.0), gravity=True):
    """The whole arm plus hand on a fixed mount, all joints and actuators kept. Returns (model, data). Only for demo footage; uses the
    Menagerie original (with its original position actuators), not part of physics acceptance."""
    cfg = HANDS[robot]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        src = _source(robot, keep_wrist=True, menagerie=True)
        dst = mujoco.MjSpec()
        dst.option.timestep = PHYSICS["timestep"]
        if not gravity:
            dst.option.gravity = [0, 0, 0]
        dst.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        base = dst.worldbody.add_body(name="mount", pos=list(mount))
        base.ipos = [0.0, 0.0, 0.0]
        base.mass, base.inertia, base.explicitinertial = 1e3, [1e3, 1e3, 1e3], True
        base.gravcomp = 1.0
        base.add_joint(
            name="mount_free", type=mujoco.mjtJoint.mjJNT_SLIDE, axis=[0, 0, 1], damping=1e5, stiffness=1e7
        )  # as above; a very stiff spring holds the mount in place
        meshpack.attach_body(dst, base.add_frame(), src.body(cfg["arm_root"]), "a_")
        add_excludes(dst, robot, "a_", cfg["arm_root"], menagerie=True)
        model = compile_spec(dst)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data


def main():
    for robot, cfg in HANDS.items():
        info = measure(robot)
        spec, desc, rel_p, rel_r, _ = hand(robot)
        v = vendor(robot)
        print(
            f"{cfg['label']}: from {desc.source}; maximum opening measured {info['max_open'] * 1000:.1f} mm (spec sheet {v['opening_mm'][1]} mm, used {desc.max_open * 1000:.1f}); "
            f"grasp frame origin in the hand root frame {np.round(rel_p, 4).tolist()}; open command {np.round(desc.grip_open, 4).tolist()}, close command {desc.grip_closed}; "
            f"actuator output limit {desc.act_top}; grip force range {desc.force_range_n} N ({desc.force_status}); pads {len(desc.pad_geoms)} ({PAD_MATERIAL})"
        )


if __name__ == "__main__":
    main()
