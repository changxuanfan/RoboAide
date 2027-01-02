"""The whole-robot model of Unitree G1 (29 DoF) with Dex3-1 hands: loads the Menagerie original
(third_party/mujoco_menagerie/unitree_g1/g1_with_hands.xml, BSD-3) and patches it in code; the original file is not changed.
The patches correspond one by one to the model gaps of g1 listed in g1/specs.yaml:

1. Actuators: originally position actuators with kp 500. They become motors that output torque directly (gain 1, no bias), torque
   limits kept (forcerange); "torque = kp × (target angle − angle) + kd × (target angular velocity − angular velocity) + feed-forward
   torque" is computed per motor by sdk.py every simulation step, matching the five quantities q, dq, tau, kp, kd of Unitree's
   LowCmd / HandCmd. The Dex3 finger joint torque limit is 1.37 N·m per the official page (the actual maximum torque of F-1515-108
   when back-driven); the thumb base keeps 2.45. Finger joint friction is lowered from the body-wide 0.3 N·m to 0.05 (see
   FINGER_FRICTIONLOSS). The torque limits of ankle pitch, ankle roll, waist roll and waist pitch go from 50 to 35 N·m per the
   official URDF.
2. Cameras: head Intel RealSense D435i (colour 69.4°×42.5°, 1920×1080; depth 87°×58°, 1280×720) at the d435_link position of the
   official URDF (in torso_link xyz 0.0576 0.0175 0.4299, pitched down 0.831 rad). The Livox MID-360 lidar sits at mid360_link
   (mounted upside down, roll π, pitch 0.051); only the mounting site is added, the point cloud is computed by ray casting in
   sdk.lidar_scan() (horizontal 360°, vertical −7° to 52°, relative to the lidar itself).
3. Pressure points on the hands: 9 per hand (official Dex3-1 page: palm 3 patches of 2×2, three finger pads 2×2 each, three
   fingertips 3×1 each, 33 cells in all); each patch is a site on the inner surface plus a touch sensor (normal force, N). Positions
   are measured from the collision meshes, not written by hand.
4. The waist joints are controlled by the controller (GR00T Decoupled WBC): the three waist motors are torque motors like the legs,
   handed to the controller by sdk.py.
5. The whole robot floats freely and stands and walks on its legs. The root body is the original pelvis, renamed base.

Also: the original keyframes (their ctrl was written for position actuators and no longer holds for torque motors) and lights are
removed; two end-effector sites are added (<side>_ee, at the grasp frame measured by hands.measure).
"""

import os
import warnings

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from robocare.paths import THIRD_PARTY
from robocare.physics.serial_compile import compile_spec

SOURCE = os.path.join(THIRD_PARTY, "mujoco_menagerie/unitree_g1/g1_with_hands.xml")

LEG = ["hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll"]
ARM = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw"]
# Motor order of Unitree's LowCmd (unitree_mujoco g1_joint_index_dds.md, 29-DoF version)
BODY_JOINTS = (
    [f"left_{j}_joint" for j in LEG]
    + [f"right_{j}_joint" for j in LEG]
    + ["waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint"]
    + [f"left_{j}_joint" for j in ARM]
    + [f"right_{j}_joint" for j in ARM]
)
# Motor order of the Dex3-1 HandCmd (Dex3_1_Left/Right_JointIndex in Unitree's xr_teleoperate): left hand thumb 0-2, middle 0-1, index 0-1;
# right hand thumb 0-2, index 0-1, middle 0-1
HAND_JOINTS = dict(
    left=[
        f"left_hand_{n}_joint" for n in ("thumb_0", "thumb_1", "thumb_2", "middle_0", "middle_1", "index_0", "index_1")
    ],
    right=[
        f"right_hand_{n}_joint" for n in ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
    ],
)
FINGER_TORQUE_MAX = (
    1.37  # N·m, official Dex3-1 page, F-1515-108: actual maximum torque when back-driven (0.49 when driving)
)
# Ankle pitch, ankle roll, waist roll, waist pitch: Menagerie says 50, the official URDF (effort in unitree_ros g1_29dof_rev_1_0.urdf) 35; the real value 35 is used
URDF_35_NM = 35.0
URDF_35 = {f"{s}_ankle_{j}_joint" for s in ("left", "right") for j in ("pitch", "roll")} | {
    "waist_roll_joint",
    "waist_pitch_joint",
}
# N·m, set by this project: Menagerie gives all joints 0.3 (chosen for the large joints); the finger motors' active output is only
# 0.49, of which 0.3 would eat 60%; there is no official figure
FINGER_FRICTIONLOSS = 0.05
THUMB0_TORQUE_MAX = 2.45  # the thumb base keeps the Menagerie value (the official other model F-1515-214 has 0.86 driving / 3.1 back-driven; the official pages do not say which joint uses it)

# Mounting poses of the head sensors (official URDF unitree_ros/robots/g1_description/g1_29dof_rev_1_0.urdf, parent link torso_link)
D435_POS, D435_RPY = [0.0576235, 0.01753, 0.42987], [0.0, 0.8307767239493009, 0.0]
MID360_POS, MID360_RPY = [0.0002835, 0.00003, 0.428434], [np.pi, 0.05112069379091391, 0.0]
CAMERAS = dict(
    head_rgb=dict(
        model="Intel RealSense D435i colour", fov_deg=(69.4, 42.5), resolution=(1920, 1080), fps=30, status="published"
    ),
    head_depth=dict(
        model="Intel RealSense D435i depth",
        fov_deg=(87.0, 58.0),
        resolution=(1280, 720),
        fps=30,
        ideal_range_m=(0.3, 3.0),
        status="published",
    ),
)
LIDAR = dict(
    model="Livox MID-360",
    fov_deg=dict(horizontal=360.0, vertical=(-7.0, 52.0)),
    range_m=(0.1, 40.0),
    points_per_s=200000,
    frame_hz=10,
    site="mid360",
    status="published",
    note="vertical field of view relative to the lidar itself; on G1 it is mounted upside down (URDF roll π), so it looks mainly downwards",
)

PAD_NAMES = [
    "palm_0",
    "palm_1",
    "palm_2",
    "thumb_pad",
    "thumb_tip",
    "index_pad",
    "index_tip",
    "middle_pad",
    "middle_tip",
]
PAD_LINKS = dict(
    thumb_pad="thumb_1",
    thumb_tip="thumb_2",
    index_pad="index_0",
    index_tip="index_1",
    middle_pad="middle_0",
    middle_tip="middle_1",
)
PAD_ELEMENTS = dict(
    palm_0=4, palm_1=4, palm_2=4, thumb_pad=4, index_pad=4, middle_pad=4, thumb_tip=3, index_tip=3, middle_tip=3
)


def _quat_rpy(rpy):
    return Rotation.from_euler("xyz", rpy).as_quat(scalar_first=True)


def _cam_quat(rot):
    """Orientation from a URDF link frame (looking along x, z up) to a MuJoCo camera (looking along −z, +y up)."""
    fwd, up = rot[:, 0], rot[:, 2]
    right = np.cross(fwd, up)
    return Rotation.from_matrix(np.c_[right, up, -fwd]).as_quat(scalar_first=True)


def _add_camera(body, name, pos, rpy, fov_deg, resolution):
    rot = Rotation.from_euler("xyz", rpy).as_matrix()
    cam = body.add_camera(name=name, pos=list(pos), quat=list(_cam_quat(rot)))
    w, h = resolution
    pixel = 3e-6  # only converts the focal length in pixels to a length; the field of view depends only on focal length and resolution
    fx, fy = (w / 2) / np.tan(np.radians(fov_deg[0]) / 2), (h / 2) / np.tan(np.radians(fov_deg[1]) / 2)
    cam.resolution = [w, h]
    cam.sensor_size = [w * pixel, h * pixel]
    cam.focal_length = [fx * pixel, fy * pixel]
    cam.fovy = float(fov_deg[1])
    return cam


def _raw():
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return mujoco.MjSpec.from_file(SOURCE)


_PADS = None


def pad_boxes():
    """Measures the positions of the 9 pressure points of each hand: returns {side: {pad: (body name, centre, half size)}}, in the
    frame of that body. Method: open the hand and look from the grasp centre (the origin of hands.measure, mirrored left/right); the
    face of each finger link's collision mesh that faces the grasp centre is the inner side. A pressure point is a thin box on that
    face, from 2 mm outside to 4 mm inside the surface, covering 80% of the face laterally (on the fitted finger links all of it plus
    1 mm). The inner face of the palm is split into three along the direction in which the fingers sit side by side."""
    global _PADS
    if _PADS is not None:
        return _PADS
    from robocare.robots import hands

    info = hands.measure("g1")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = compile_spec(mujoco.MjSpec.from_file(SOURCE))
    data = mujoco.MjData(model)
    out = {}
    for side, sy in (("left", 1.0), ("right", -1.0)):
        wrist = model.body(f"{side}_wrist_yaw_link").id
        mujoco.mj_kinematics(model, data)
        centre_local = np.array(info["rel_p"]) * [1, sy, 1]
        centre = data.xpos[wrist] + data.xmat[wrist].reshape(3, 3) @ centre_local
        pads = {}

        def verts(body, only=None):
            fitted = _fitted_verts(model.body(body).name, only)
            if fitted is not None:
                return fitted
            pts = []
            for g in range(model.ngeom):
                if model.geom_bodyid[g] != body or (model.geom_contype[g] == 0 and model.geom_conaffinity[g] == 0):
                    continue
                if only and not (
                    model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH and only in model.mesh(model.geom_dataid[g]).name
                ):
                    continue
                gp, gr = model.geom_pos[g], Rotation.from_quat(model.geom_quat[g], scalar_first=True).as_matrix()
                if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                    mid = model.geom_dataid[g]
                    v = model.mesh_vert[model.mesh_vertadr[mid] : model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
                else:
                    half = model.geom_size[g]
                    v = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * half
                pts.append(v @ gr.T + gp)
            return np.concatenate(pts)

        def face(body, split=None, axes=(0, 1, 2), only=None):
            v = verts(body, only)
            rot, pos = data.xmat[body].reshape(3, 3), data.xpos[body]
            toward = rot.T @ (centre - pos)  # direction of the grasp centre in this link's frame
            axis = max(axes, key=lambda a: abs(toward[a]))
            sign = float(np.sign(toward[axis]))
            edge = v[:, axis].max() if sign > 0 else v[:, axis].min()
            near = v[np.abs(v[:, axis] - edge) < 0.006]  # vertices within 6 mm of the inner face
            lo, hi = near.min(0), near.max(0)
            boxes = []
            pieces = [(lo, hi)]
            if split is not None:
                other = [a for a in range(3) if a != axis]
                long_axis = (
                    max(other, key=lambda a: hi[a] - lo[a])
                    if split == "long"
                    else min(other, key=lambda a: hi[a] - lo[a])
                )
                cut = np.linspace(lo[long_axis], hi[long_axis], 4)
                pieces = []
                for k in range(3):
                    a, b = lo.copy(), hi.copy()
                    a[long_axis], b[long_axis] = cut[k], cut[k + 1]
                    pieces.append((a, b))
            # fitted finger links (REFIT): the whole face plus 1 mm, since the fitted face follows the rounded visual edge and the
            # block presses on it up to the edge (with 80% a middle-tip contact 2.6 mm past the patch edge went unread: 30.1 vs 33.8 N)
            whole = _fitted_verts(model.body(body).name, only) is not None
            for a, b in pieces:
                centre_box = (a + b) / 2
                half = (b - a) / 2 + 0.001 if whole else np.maximum((b - a) / 2 * 0.8, 0.003)
                centre_box[axis] = edge + sign * 0.001  # 2 mm outside to 4 mm inside the surface: centre 1 mm inside
                half[axis] = 0.003
                boxes.append((centre_box, half))
            return boxes

        palm = face(
            wrist, split="long", axes=(1,), only="palm"
        )  # palm: fingers extend along +x, the palm faces ∓y (the side the fingers bend towards)
        for k in range(3):
            pads[f"palm_{k}"] = (f"{side}_wrist_yaw_link",) + palm[k]
        for pad, link in PAD_LINKS.items():
            body = model.body(f"{side}_hand_{link}_link").id
            pads[pad] = (model.body(body).name,) + face(body)[0]
        out[side] = pads
    _PADS = out
    return out


def _fitted_verts(raw_body, only=None):
    """Vertices of the fitted collision pieces of a REFIT link (body frame of the Menagerie original; mesh vertices, the eight
    corners of a primitive's box), or None: the pressure points sit on the fitted inner face. The palm (only="palm") keeps
    measuring the Menagerie palm mesh, its face is unchanged within 5 mm."""
    if only or raw_body not in REFIT:
        return None
    fit = _fit(raw_body)
    if fit is None:
        return None
    out = []
    for p in fit["pieces"]:
        if p["type"] == "mesh":
            out.append(np.asarray(p["verts"], float))
        else:
            sz = np.asarray(p["size"], float)
            half = (
                sz
                if p["type"] == "box"
                else np.array([sz[0], sz[0], sz[1] + (sz[0] if p["type"] == "capsule" else 0.0)])
            )
            c = np.array([[a, b, c] for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]) * half
            out.append(c @ np.asarray(p["mat"], float).T + np.asarray(p["pos"], float))
    return np.concatenate(out)


def ee_frames():
    """Pose of the grasp frame of both hands in <side>_wrist_yaw_link: the left hand as measured by hands.measure("g1"), the right
    hand mirrored in the xz plane."""
    from robocare.robots import hands

    info = hands.measure("g1")
    p, r = np.array(info["rel_p"]), np.array(info["rel_r"])
    mirror = np.diag([1.0, -1.0, 1.0])
    right_r = mirror @ r @ mirror
    right_r[
        :, 1
    ] *= (
        -1
    )  # after mirroring, the closing direction still points thumb -> other two fingers; keeps a right-handed frame
    right_r[:, 0] = np.cross(right_r[:, 1], right_r[:, 2])
    return dict(left=(p, r), right=(mirror @ p, right_r))


def build():
    """The patched whole robot as an MjSpec. Root body base (free joint floating_base_joint), can be attached to a scene directly."""
    spec = _raw()
    spec.modelname = "g1"
    for key in list(spec.keys):
        spec.delete(key)
    for light in list(spec.worldbody.lights):
        spec.delete(light)
    base = spec.body("pelvis")
    base.name = "base"
    # 1. actuators: torque motors, torque limits kept
    for a in spec.actuators:
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED
        a.biastype = mujoco.mjtBias.mjBIAS_NONE
        a.gainprm[:3] = [1, 0, 0]
        a.biasprm[:3] = [0, 0, 0]
        a.dyntype = mujoco.mjtDyn.mjDYN_NONE
        a.ctrllimited = False
        a.ctrlrange = [0, 0]
        a.forcelimited = True
        if "_hand_" in a.name:
            top = THUMB0_TORQUE_MAX if "thumb_0" in a.name else FINGER_TORQUE_MAX
            a.forcerange = [-top, top]
        elif a.name in URDF_35:
            a.forcerange = [-URDF_35_NM, URDF_35_NM]
    for j in spec.joints:
        if "_hand_" in j.name:
            j.frictionloss = FINGER_FRICTIONLOSS
    # 2. head sensors
    torso = spec.body("torso_link")
    for name, cfg in CAMERAS.items():
        cam = _add_camera(torso, name, D435_POS, D435_RPY, cfg["fov_deg"], cfg["resolution"])
        if (
            name == "head_rgb"
        ):  # the depth origin (the left infrared imager) is at d435_link; the colour lens is 15 mm to its left
            right = Rotation.from_quat(list(cam.quat), scalar_first=True).as_matrix()[:, 0]
            cam.pos = (np.asarray(D435_POS) - 0.015 * right).tolist()
    torso.add_site(name="d435", pos=D435_POS, quat=list(_quat_rpy(D435_RPY)), size=[0.01, 0, 0], group=5)
    torso.add_site(name="mid360", pos=MID360_POS, quat=list(_quat_rpy(MID360_RPY)), size=[0.01, 0, 0], group=5)
    # 3. pressure points
    for side, pads in pad_boxes().items():
        for pad in PAD_NAMES:
            body, centre, half = pads[pad]
            site = spec.body(body).add_site(
                name=f"{side}_press_{pad}",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                pos=list(centre),
                size=list(half),
                group=5,
                rgba=[0.1, 0.6, 1.0, 0.4],
            )
            spec.add_sensor(
                name=f"{side}_press_{pad}",
                type=mujoco.mjtSensor.mjSENS_TOUCH,
                objtype=mujoco.mjtObj.mjOBJ_SITE,
                objname=site.name,
            )
    # end-effector frames
    for side, (p, r) in ee_frames().items():
        spec.body(f"{side}_wrist_yaw_link").add_site(
            name=f"{side}_ee",
            pos=list(p),
            quat=list(Rotation.from_matrix(r).as_quat(scalar_first=True)),
            size=[0.005, 0, 0],
            group=5,
        )
    # 7. complete the shell collision geoms
    _shells(spec)
    # 6. hand contact parameters: pads (two links of each of the three fingers) use the rubber grade of the material table, the other
    #    hand geoms the hard plastic grade; shared with the free-floating gripper through hands.apply_pad_contact (Menagerie has the
    #    soft parameters solref 0.02 1, solimp 0.9 0.95, friction 1.0). hands.measure("g1") still measures the Menagerie original, no circular call
    from robocare.robots import hands

    hands.apply_pad_contact(spec, "g1")
    _body_contact(spec)
    return spec


# ------------------------------------------------------------------------------------------------ 8. shell collision geoms and contact parameters
# Without them, the visuals of pelvis, feet, waist and shoulders stick out of the collision geoms by 17-55 mm (in a glancing collision
# with a bed or table the pelvis visual sinks 28 mm into the table top), and after a fall the body sinks 1.6-4.7 mm into the floor,
# 10-15 mm on impact. None of the added collision geoms has mass (all G1 bodies declare an inertial, so mass and inertia are unchanged).
SHELL_MAXHULLVERT = 48  # vertex limit of the added convex hulls: the visual meshes have thousands of vertices; a hull of 48 points is already within 1-2 mm
# Foot: the four sole spheres stay the floor contact (flat, same contact patch). The fitted foot pieces (REFIT) end FOOT_PIECE_LIFT
# above the lowest sole face, so standing on a level floor only the spheres touch; the pieces cover sole sides, toe, heel and instep.
FOOT_SOLE_Z = (
    -0.0354
)  # lowest face of the sole visual (ankle_roll_link frame), level with the lowest point of the spheres (-0.03 − 0.005)
FOOT_PIECE_LIFT = 0.0015  # underside of the foot pieces above FOOT_SOLE_Z (applied in _refit; the stored files are cut at 1.5 mm): recess there 1.5 mm.
# The rubber spheres sink up to 5 mm at a GR00T footfall (median 0.1 mm), so at 1.5 mm the pieces take part of some footfalls:
# walking 0.5 m/s, piece contact in 17 % of the steps, on average 0.6 N of 337 N (turning 4.0 N, sidestep 2.6 N); speeds, pelvis
# height and foot angles unchanged (within 0.1). The pieces have the spheres' contact (class "foot", _body_contact rubber branch).
# At 6 mm (the earlier foot hull) they stay off the floor but the sole underside is 6 mm recessed (hence 1.5 mm).
SHELL_EXCLUDES = (
    [("torso_link", "waist_yaw_link")]
    + [
        p
        for s in ("left", "right")
        for p in (
            (
                "base",
                f"{s}_hip_roll_link",
            ),  # pelvis hull and hip roll (the original pelvis_contour touched it only at extreme hip roll angles such as 2.9 rad)
            (f"{s}_knee_link", f"{s}_ankle_roll_link"),  # ankle part of the foot shell and the shank hull
            ("torso_link", f"{s}_shoulder_roll_link"),
        )
    ]
)  # shoulder roll hull and torso (the original small cylinders also pressed into the torso 15 times in a full joint sweep)
# Self-collision pairs that can never touch within the joint limits (two joints apart, so MuJoCo's parent-child filter does not drop
# them): a self-collision sweep (random poses, a per-pair grid over the joints between the two
# links and local search) found these pairs at least 9.5-50 mm apart at
# every reachable pose, so they are excluded to save the collision tests. Not excluded although close: base and torso_link (0.7 mm
# at the waist extremes), which can meet; thumb_1 and wrist_yaw: see HAND_EXCLUDES.
# With the fitted shoulders, hips and knees the same sweep finds these pairs too never closer than 3.6-17.7 mm while
# their pieces reach the narrow phase (0.7-34 % of the poses): shoulder roll / elbow 10.3, shoulder roll / wrist roll 16.4,
# shoulder yaw / wrist pitch 8.2, shoulder yaw / wrist roll 11.5, hip pitch / knee 4.0, hip roll / knee 3.6, ankle pitch / hip
# roll 16.1 mm. Pairs that can touch (hip yaw / pelvis, hip roll / waist yaw, shoulder yaw / torso) stay in contact.
# Re-swept after the speed pass (the reduced pieces): hip pitch / knee 3.8 (left) / 3.5 (right), hip roll / knee 3.8 /
# 3.1 mm, the others as above within 0.5 mm: all stay excluded.
SELF_EXCLUDES = [
    p
    for s in ("left", "right")
    for p in (
        (f"{s}_shoulder_pitch_link", f"{s}_shoulder_yaw_link"),
        (f"{s}_elbow_link", f"{s}_wrist_pitch_link"),
        (f"{s}_hip_pitch_link", f"{s}_hip_yaw_link"),
        (f"{s}_shoulder_roll_link", f"{s}_elbow_link"),
        (f"{s}_shoulder_roll_link", f"{s}_wrist_roll_link"),
        (f"{s}_shoulder_yaw_link", f"{s}_wrist_pitch_link"),
        (f"{s}_shoulder_yaw_link", f"{s}_wrist_roll_link"),
        (f"{s}_hip_pitch_link", f"{s}_knee_link"),
        (f"{s}_hip_roll_link", f"{s}_knee_link"),
        (f"{s}_hip_roll_link", f"{s}_ankle_pitch_link"),
    )
]
# Thumb_1 and the palm (wrist_yaw) visuals interpenetrate by 6.1 mm at every thumb posture (the thumb_1 knuckle sits in the palm
# shell; a second sweep: with the fitted thumb_1 the pair is 7.75 mm deep at every reachable pose, 100 % of the
# sweep). The Menagerie thumb_1 box only grazed the palm (0.27 mm), so this pair was kept in contact before; with collision that
# follows the visual it is a permanent contact that blocks the thumb (grip and opening tests fail), so it is excluded;
# thumb_2 / wrist_yaw stays in contact.
HAND_EXCLUDES = [(f"{s}_hand_thumb_1_link", f"{s}_wrist_yaw_link") for s in ("left", "right")]
# Links whose Menagerie collision (one convex hull of the visual, or a box for thumb_1) sticks out of the visual by 10-90 mm or is
# 24 mm inside it: replaced by a few pieces fitted to the visible meshes of the link, rows of collision.npz by Menagerie body (body
# frame of the Menagerie original). Limits of the fit: fingers biased inward, recess <= 2 mm and
# protrusion <= 0.5 mm (shrunk and patched hulls); wrist, elbow, palm, pelvis and torso recess <= 2 mm, protrusion
# <= 5 mm (primitives where they fit, else convex meshes MuJoCo keeps as they are, at most 64 vertices). Pelvis
# and torso are hollow shells: judged with openings <= 10 mm capped (specs.yaml collision_capped_openings); the torso is covered by
# octree wall pieces so no piece spans its open lower pocket, protrusion 6.1 / 7.1 mm (recorded exception, <= 8).
# Shoulders (roll, yaw), waist (yaw, roll), hips (pitch, roll, yaw), knees and feet (ankle roll) are fitted to the same limits
# (recorded exceptions in specs.yaml collision_fit_exceptions). Their Menagerie collision
# (hip, knee and foot hulls, the shoulder cylinders; the waist had none and the shoulder roll a hull of the visual) goes. The foot
# pieces are clipped flat FOOT_PIECE_LIFT above the sole and keep the sphere contacts (see FOOT_SOLE_Z).
# Colliding primitives of these links stay unless the file says drop_prims. Name of the Menagerie body -> name in this model.
REFIT = {
    **{
        f"{s}_{l}_link": f"{s}_{l}_link"
        for s in ("left", "right")
        for l in (
            "hand_index_0",
            "hand_index_1",
            "hand_middle_0",
            "hand_middle_1",
            "hand_thumb_1",
            "hand_thumb_2",
            "wrist_roll",
            "wrist_yaw",
            "elbow",
            "shoulder_roll",
            "shoulder_yaw",
            "hip_pitch",
            "hip_roll",
            "hip_yaw",
            "knee",
            "ankle_roll",
        )
    },
    "pelvis": "base",
    "torso_link": "torso_link",
    "waist_yaw_link": "waist_yaw_link",
    "waist_roll_link": "waist_roll_link",
}
REFIT_DROP_PRIMS = {
    f"{s}_hand_thumb_1_link" for s in ("left", "right")
}  # thumb_1's box (24 mm inside the visual) goes too
REFIT_MAXHULLVERT = 64  # the pieces are already reduced to MuJoCo's hull of at most 64 vertices (colgeom.capped_cover)
COLLISION = os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "collision.npz"
)  # {Menagerie body: its fitted pieces} (meshpack.fit_data)
_FITS = {}


def _fit(raw_body):
    """The fitted pieces of one REFIT link (collision.npz[raw_body]), or None; the file is read once per process."""
    if not _FITS:
        from robocare.robots import meshpack

        _FITS.update(meshpack.fit_data(COLLISION))
    return _FITS.get(raw_body)


_RAW_MODEL = None


def _raw_model():
    global _RAW_MODEL
    if _RAW_MODEL is None:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _RAW_MODEL = compile_spec(mujoco.MjSpec.from_file(SOURCE))
    return _RAW_MODEL


def _visual_verts(body, mesh):
    """Vertices of the visual mesh mesh on body in the Menagerie original (body frame)."""
    m = _raw_model()
    b = m.body(body).id
    for g in range(m.ngeom):
        if (
            m.geom_bodyid[g] == b
            and m.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH
            and m.mesh(m.geom_dataid[g]).name == mesh
            and m.geom_contype[g] == 0
        ):
            mid = m.geom_dataid[g]
            v = m.mesh_vert[m.mesh_vertadr[mid] : m.mesh_vertadr[mid] + m.mesh_vertnum[mid]].astype(float)
            R = Rotation.from_quat(m.geom_quat[g], scalar_first=True).as_matrix()
            return v @ R.T + m.geom_pos[g]
    raise KeyError(f"{body} has no visual mesh {mesh}")


def _material(geom, name):
    from robocare.physics import materials

    mu, tors, roll = materials.friction(name)
    c = materials.contact_class(materials.contact_of(name))
    geom.friction = [mu, tors, roll]
    geom.solref = [float(x) for x in c["solref"].split()]
    geom.solimp = [float(x) for x in c["solimp"].split()]


def _hull_mesh(spec, name, points):
    from scipy.spatial import ConvexHull

    h = ConvexHull(points)
    mesh = spec.add_mesh(name=name)
    mesh.uservert = points[h.vertices].ravel().tolist()
    mesh.maxhullvert = SHELL_MAXHULLVERT
    return name


def _add_shell(body, name, material="plastic_hard", **kw):
    """material None: the contact parameters come from the geom's default class (kw default=...)."""
    g = body.add_geom(name=name, group=3, contype=1, conaffinity=1, mass=0, rgba=[0.9, 0.5, 0.2, 0.4], **kw)
    if material is not None:
        _material(g, material)
    return g


def _shells(spec):
    for side in ("left", "right"):
        # foot: the fitted pieces of REFIT (named <side>_foot_shell, <side>_cNN_foot_shell, rubber)
        # shoulder pitch: Menagerie has a small cylinder (60 mm diameter) with the visual sticking out 17-18 mm; replaced by the hull of
        # the visual mesh (shoulder roll: fitted pieces, REFIT)
        for link in ("shoulder_pitch",):
            body = spec.body(f"{side}_{link}_link")
            for g in list(body.geoms):
                if g.type == mujoco.mjtGeom.mjGEOM_CYLINDER and (g.contype or g.conaffinity):
                    spec.delete(g)
            _add_shell(
                body,
                f"{side}_{link}_shell",
                type=mujoco.mjtGeom.mjGEOM_MESH,
                meshname=_hull_mesh(
                    spec, f"u1_{side}_{link}", _visual_verts(f"{side}_{link}_link", f"{side}_{link}_link")
                ),
            )
        # The first thumb link: its Menagerie box (20 × 30 × 20 mm, 24 mm inside the visual at the knuckle, the visual 5.6 mm out of it
        # on the grasping side) is replaced with the other finger links by the inward fit of REFIT
    # pelvis: Menagerie has only the hull of pelvis_contour_link; the upper part of the pelvis visual (the section below the waist
    # motor, z −28 to +2.5 mm) sticks out 30 mm and the side plates carrying the hip motors 18 mm. A hull of the whole pelvis visual is
    # added; it rubs the hip roll links while walking (1 mm measured), so pelvis and hip roll are excluded from contact (SHELL_EXCLUDES)
    # (now the pieces fitted to the pelvis visuals, see REFIT; the hull of the whole visual stuck out up to 9.7 mm)
    # waist yaw motor housing and waist roll: Menagerie has no collision geom for them; fitted pieces (REFIT)
    # Where a new collision geom already overlaps a neighbouring part one or two joints away at the zero pose (the hulls are fatter than
    # the real parts), the pair is excluded from contact; on the real robot the joint limits keep these parts apart. Both the rest pose
    # and a joint sweep show penetration for these pairs
    _refit(spec)
    for a, b in SHELL_EXCLUDES + SELF_EXCLUDES + HAND_EXCLUDES:
        spec.add_exclude(bodyname1=a, bodyname2=b)


def _refit(spec):
    """Replaces the collision of the REFIT links by the fitted pieces (collision.npz[<Menagerie body>]: boxes, capsules, cylinders and
    convex meshes in the body frame of the Menagerie original). The mesh collision geoms of the link go, and its colliding
    primitives too where the file says drop_prims (thumb_1's box). Contact parameters: pads and the rest of the hand are set
    afterwards by hands.apply_pad_contact, the body shell by _body_contact. The first pelvis piece keeps the name pelvis_shell; the
    foot pieces are <side>_foot_shell, <side>_cNN_foot_shell in Menagerie's sole class "foot" (friction, priority, condim of the sole
    spheres), and _body_contact gives them the spheres' contact grade, so a footfall has the same friction whichever part touches."""
    types = dict(
        box=mujoco.mjtGeom.mjGEOM_BOX,
        capsule=mujoco.mjtGeom.mjGEOM_CAPSULE,
        cylinder=mujoco.mjtGeom.mjGEOM_CYLINDER,
        sphere=mujoco.mjtGeom.mjGEOM_SPHERE,
        mesh=mujoco.mjtGeom.mjGEOM_MESH,
    )
    for raw, name in REFIT.items():
        fit = _fit(raw)
        body = spec.body(name)
        for g in list(body.geoms):
            if (g.contype or g.conaffinity) and (g.type == mujoco.mjtGeom.mjGEOM_MESH or fit.get("drop_prims")):
                spec.delete(g)
        for k, piece in enumerate(fit["pieces"]):
            gname = "pelvis_shell" if (raw == "pelvis" and k == 0) else f"{name.removesuffix('_link')}_c{k:02d}"
            material, cls = "plastic_hard", {}
            if raw.endswith("_ankle_roll_link"):
                side = raw.split("_")[0]
                gname, material, cls = (
                    (f"{side}_foot_shell" if k == 0 else f"{side}_c{k:02d}_foot_shell"),
                    None,
                    dict(default=spec.find_default("foot")),
                )
            if piece["type"] == "mesh":
                verts = np.asarray(piece["verts"], float)
                if raw.endswith(
                    "_ankle_roll_link"
                ):  # foot: underside FOOT_PIECE_LIFT above the sole face (no-op for the stored files)
                    verts[:, 2] = np.maximum(verts[:, 2], FOOT_SOLE_Z + FOOT_PIECE_LIFT)
                mesh = spec.add_mesh(name=f"u1_{raw}_c{k:02d}")
                mesh.uservert = verts.ravel().tolist()
                mesh.maxhullvert = REFIT_MAXHULLVERT
                _add_shell(body, gname, material, type=types["mesh"], meshname=mesh.name, **cls)
            else:
                q = Rotation.from_matrix(np.asarray(piece["mat"], float)).as_quat(scalar_first=True)
                _add_shell(
                    body,
                    gname,
                    material,
                    type=types[piece["type"]],
                    size=list(piece["size"]),
                    pos=list(piece["pos"]),
                    quat=list(q),
                    **cls,
                )


def _body_contact(spec):
    """The body shell (collision geoms other than the hands and the sole spheres) has MuJoCo's default contact in Menagerie (solref
    0.02 1, solimp 0.9 0.95, friction 1.0), much softer than the hard contact of the room: mixed with the floor, time constant 12.5 ms
    and impedance 0.945, so after a fall shoulders, knees and torso sink 1.6-4.7 mm statically and 10-15 mm on impact. It is set to
    the hard plastic grade of the material table (the G1 shell is plastic and aluminium).
    The four sole spheres get the rubber grade of the material table (shoe sole): with the default soft contact the soles sink 7-9 mm
    into the floor at each GR00T footfall and 0.8-1 mm when standing; friction 0.6, priority 1 and condim 3 stay as in Menagerie (the
    walking policy was tuned with them). The fitted foot pieces (<side>_*foot_shell, class "foot") get the same grade, so a footfall
    has the same contact whichever part of the sole touches."""
    from robocare.physics import materials

    hands_root = {f"{s}_wrist_yaw_link" for s in ("left", "right")}

    def under_hand(body):
        while body is not None and body.name not in ("", "world"):
            if body.name in hands_root:
                return True
            body = body.parent
        return False

    rubber = materials.CONTACT["rubber"]
    for body in spec.bodies:
        if body.name in ("", "world") or under_hand(body):
            continue
        for g in body.geoms:
            if not (g.contype or g.conaffinity):
                continue
            if (g.type == mujoco.mjtGeom.mjGEOM_SPHERE or g.name.endswith("_foot_shell")) and body.name.endswith(
                "ankle_roll_link"
            ):
                if FOOT_SOLE_RUBBER:
                    g.solref = [float(x) for x in rubber["solref"].split()]
                    g.solimp = [float(x) for x in rubber["solimp"].split()]
                continue
            _material(g, "plastic_hard")


FOOT_SOLE_RUBBER = True


def apply_physics(spec):
    """For using the whole robot on its own (outside the room): engine settings from PHYSICS in src/robocare/physics/model.py, the same
    as in the room."""
    from robocare.physics.model import copy_options

    copy_options(spec)  # every option of the room's head(), as Stretch's copy_physics
    spec.visual.global_.offwidth, spec.visual.global_.offheight = (
        1920,
        1080,
    )  # as in the room, so the 1920×1080 head colour camera can render off-screen
    return spec


def standalone(floor=True, extra=None):
    """The whole robot plus a floor, with the room's engine settings. extra(spec) can add more. Returns (model, data)."""
    spec = apply_physics(build())
    if floor:
        from robocare.physics import materials  # the room's floor: laminate friction, the hard default contact
        from robocare.physics.model import PHYSICS

        spec.worldbody.add_geom(
            name="floor",
            type=mujoco.mjtGeom.mjGEOM_PLANE,
            size=[30, 30, 0.1],
            friction=list(materials.friction(materials.FLOOR)),
            solref=[float(x) for x in PHYSICS["solref"].split()],
        )
    if extra:
        extra(spec)
    model = compile_spec(spec)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    return model, data
