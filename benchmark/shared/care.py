"""Shared care equipment and resident setup, independent of the room adapter."""

import json
import os
import re

import numpy as np
from scipy.spatial.transform import Rotation as R

from robocare import paths
from robocare.behaviors.devices import WHEELCHAIR_BRAKE_LOCK
from robocare.physics import selfcollide
from robocare.physics.asset import Asset

OPENINGS = paths.room_data("s01", "openings.json")  # the resident's published openings (joints.apply_opening)
BED_HEIGHT = -0.100
BED_DECK0 = 0.38  # deck height at height = 0 (measured)
BED_TOP_ABOVE_DECK = (
    0.157  # empty bed, sections flat: mattress top above the deck (measured 0.1569 mid-bed, 0.1565 at the edge)
)
BED_TOP = BED_DECK0 + BED_TOP_ABOVE_DECK + BED_HEIGHT  # height of the mattress surface (empty bed, sections flat)
BED_Y = -0.5  # the bed's centre line; the head end is against the west wall


def _published_opening(resident, state):
    """The resident in the published settled opening of `state` (joints.apply_opening; a missing or mismatching file is an
    error), pose frozen."""
    from robocare.resident import joints as _j2

    _j2.apply_opening(resident, state, OPENINGS)
    resident.freeze()


def pose_wheelchair(resident):
    """Sitting in the wheelchair (published opening wheelchair, placed relative to the wheelchair itself, so it also works after the
    robot has pushed the wheelchair elsewhere)."""
    import mujoco

    mujoco.mj_kinematics(resident.model, resident.data)
    _published_opening(resident, "wheelchair")


WC_LOCK = WHEELCHAIR_BRAKE_LOCK


def set_wheelchair(model, data, state):
    """The wheelchair's initial configuration in this state (wheelchair; all joints at 0 is unfolded, both brakes off, armrests
    down, footrests down, footrest hangers locked forward, anti-tip bars down).
    - Unoccupied and parked (lying, semi-reclined, bed edge, armchair): both brakes locked (lever 53°, self-locking 5° past the
      toggle's dead centre; shoe arm and pad at their locked values WC_LOCK, as measured on the bench once locked), everything else 0.
    - Wheelchair: both feet on the footrests (down), brakes off, since he propels the hand rims himself; locking the brakes and
      flipping the footrests is the robot's job, done by the task opening or the robot.
    The settled file holds the joint values after placing as here and resting 6 seconds.
    The brake angles are also written into model.qpos0 (this model's initial values): mj_resetData returns the locked state too,
    the settled file is checked against it, and the room checks do not mistake a locked brake for a joint knocked open.

    Note: MuJoCo hinge and slide joints use qpos - qpos0 in the kinematics (qpos0 is the joint's reference position ref), so
    changing only qpos0 moves the part's zero: with qpos0 = 53°, qpos = 53° would put the lever geometrically at the released 0°,
    the shoe 5 mm from the tyre, and the brake could not lock. So together with qpos0 the body's pose in its parent is rotated about
    the joint axis (moved along it for a slide joint) by the same amount: the kinematics stay exactly as before and only the initial
    value changes. The correction is by the increment of qpos0, so any number of calls is correct (calling again on a state change
    restores it)."""
    import mujoco

    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "wheelchair_frame_r") < 0:
        return
    from scipy.spatial.transform import Rotation as _R

    def set_ref(jname, target):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jname)
        if j < 0:
            return
        a, b = model.jnt_qposadr[j], model.jnt_bodyid[j]
        delta = float(target) - float(model.qpos0[a])
        if abs(delta) > 1e-12:
            Rb = _R.from_quat(model.body_quat[b], scalar_first=True)
            n = Rb.apply(model.jnt_axis[j])  # joint axis (parent body coordinates)
            if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_HINGE:
                p = model.body_pos[b] + Rb.apply(
                    model.jnt_pos[j]
                )  # a point on the joint axis (parent body coordinates)
                Rd = _R.from_rotvec(n * delta)
                model.body_pos[b] = p + Rd.apply(model.body_pos[b] - p)
                model.body_quat[b] = (Rd * Rb).as_quat(scalar_first=True)
            elif model.jnt_type[j] == mujoco.mjtJoint.mjJNT_SLIDE:
                model.body_pos[b] = model.body_pos[b] + n * delta
            else:
                raise ValueError(jname)
            model.qpos0[a] = target
        data.qpos[a] = target

    for s in "lr":
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"wheelchair_brake_{s}")
        locked = state != "wheelchair"
        set_ref(f"wheelchair_brake_{s}", float(model.jnt_range[j][1]) if (locked and j >= 0) else 0.0)
        # design A toggle: when locked the shoe arm is set to its locked angle (the lobe holds it there) and the pad to
        # its locked compression on its spring (bench values, WC_LOCK): left at 0 the arm would start on its open stop with the lobe
        # 11 mm inside its face, or the pad 8 mm inside the tyre
        set_ref(f"wheelchair_shoearm_{s}", WC_LOCK["shoearm"] if locked else 0.0)
        set_ref(f"wheelchair_shoe_{s}", WC_LOCK["shoe"] if locked else 0.0)


ROOM_STATE = paths.room_data("s01", "room_state.json")  # settled positions per posture, cord routes


def room_state(key):
    """One top-level entry of room_state.json (a posture name or "cords"); empty when the file or the entry is missing.
    Reads the module-level ROOM_STATE at call time, so a tool can point it at its own copy."""
    if not os.path.exists(ROOM_STATE):
        return {}
    with open(ROOM_STATE) as f:
        return json.load(f).get(key, {})


def settled(state):
    """The settled positions of `state`: {joint name: [qpos0 when it was settled, settled qpos]} (7 numbers for a free body)."""
    return room_state(state)


def make_resident(state="lying", prefix="p_", asleep=None):
    """The resident of this room. Barefoot in the bed states (slippers by the bed), wearing shoes in the armchair and the wheelchair.
    asleep: whether he is asleep at the opening (sleep.asleep of the task's role card). None = by state (glasses off lying, on
    otherwise); True = asleep, glasses off (also semi-reclined); False = awake, glasses on (also lying). Changes only what he wears,
    not joints or pose."""
    from robocare.resident.body_model import (
        RESIDENT_MALE_ASLEEP,
        RESIDENT_MALE_BAREFOOT,
        RESIDENT_MALE_CLOTH_SHOES,
        RESIDENT_SHAPE,
        RESIDENT_SHAPE_TARGETS,
        Human,
    )

    # barefoot lying and semi-reclined; cloth shoes on from the bed edge onwards (standing, armchair, wheelchair)
    outfit = (
        RESIDENT_MALE_ASLEEP
        if state == "lying"
        else RESIDENT_MALE_BAREFOOT
        if state == "semi"
        else RESIDENT_MALE_CLOTH_SHOES
    )
    if asleep is not None:
        base = RESIDENT_MALE_BAREFOOT if state in ("lying", "semi") else outfit
        outfit = dict(base, wear=[w for w in base["wear"] if not (asleep and "glasses" in w[0])])
    h = Human(
        prefix, **RESIDENT_SHAPE, shape_targets=RESIDENT_SHAPE_TARGETS, outfit=outfit
    )  # male, 82, 1.71 m, 70 kg (body shape parameters in human.RESIDENT_SHAPE)
    from robocare.resident import contact_body

    contact_body.install(
        h
    )  # collision shapes fitted to the body: installed before the model is built; off by default, switched on with the
    # dynamic body (resident_stepper)
    return h


def resident_stepper(model, data, resident):
    """Call after apply_state: returns the function to call after every physics step (mj_step).
    The resident becomes the dynamic body (robocare.resident.body.Body: body weight 70 kg, fitted collision shapes, muscle tone,
    range-of-motion limits, force records; the root joint's armature is zeroed in Body), and the function calls body.step()."""
    from robocare.resident import body as dynamic

    body = dynamic.Body(
        model, data, human=resident, posture=getattr(resident, "_state", None) or "auto", openings=OPENINGS
    )  # the posture name comes from the state apply_state recorded

    def fn():
        body.step()

    fn.body = body  # force records etc. are on fn.body (body.forces)
    return fn


class CareScene:
    """Physics and rendering inputs of a room, collected row by row."""

    def __init__(self, meta_equality=False):
        self.meta_equality = meta_equality
        self.task_objects = ()
        self.world, self.mesh, self.contact, self.looks, self.used = "", "", "", [], {}
        self._seen = set()
        self.equality = ""
        self.actuator = ""
        self.info = {}

    @property
    def equality(self):
        return self._equality

    @equality.setter
    def equality(self, value):
        """Scene.put already adds an object's own equalities from its meta; when other code (the resident library, test benches) appends
        the same text again with +=, the elements already present are dropped one by one so that duplicate names do not break
        compilation."""
        old = getattr(self, "_equality", "")
        if old and value.startswith(old):
            add = value[len(old) :]
            parts = re.findall(r"<[a-z]+\b[^<>]*/>", add)
            if parts and "".join(parts) == re.sub(r">\s+<", "><", add.strip()):
                value = old + "".join(p for p in parts if p not in old)
        self._equality = value

    def settled_poses(self):
        """The settled poses of this state's free bodies, {root body name: pose}; empty when room_state.json has none for it."""
        if not hasattr(self, "_settled"):
            d = settled(getattr(self, "state", "lying"))
            self._settled = {k[:-5]: q for k, (init, q) in d.items() if k.endswith("_free") and len(q) == 7}
        return self._settled

    def put(self, a, xy=(0, 0), yaw=0.0, z=0.0, fixed=True, mass=None, prefix=None, raw=False, pose=None, collide=True):
        """Place an object: a is its name or an Asset, prefix the name of this instance (the object's name when left out).
        raw=True places by the asset's own origin, otherwise its bounding box rests on z. pose=[x, y, z, qw, qx, qy, qz] gives the
        root body's pose directly (things laid down, e.g. scissors lying flat). collide=False: its collision shapes touch nothing.
        Returns the top height."""
        rp = None
        n0 = len(self.world)
        if isinstance(a, str):
            a = Asset(a)
        roots = [k for k, b in a.meta["bodies"].items() if not b["parent"]]
        if (
            mass is not None and len(roots) > 1 and self.meta_equality
        ):  # only in the whole room (s01.build); test benches unchanged
            # Objects with several root bodies (loose lids, stand-ins of screw caps): the body masses in the description are checked against
            # the real objects and include the stand-in cap; scaling to the scene's total mass would scale lid, stand-in and bottle
            # together, so these objects always use the meta masses
            mass = None
        if pose is not None:
            rp = {(prefix or a.name) + "_" + roots[0]: list(pose)}
            if (
                len(roots) > 1
            ):  # loose lids (several root bodies): the other roots follow with their pose relative to the first root in the asset
                T0 = np.eye(4)
                T0[:3, :3] = R.from_quat(pose[3:7], scalar_first=True).as_matrix()
                T0[:3, 3] = pose[:3]
                Tr = T0 @ np.linalg.inv(np.array(a.meta["bodies"][roots[0]]["T_world"]))
                for k in roots[1:]:
                    Tk = Tr @ np.array(a.meta["bodies"][k]["T_world"])
                    rp[(prefix or a.name) + "_" + k] = [
                        *Tk[:3, 3],
                        *R.from_matrix(Tk[:3, :3]).as_quat(scalar_first=True),
                    ]
        if getattr(self, "lite", False) and not fixed:
            nm = prefix or (a if isinstance(a, str) else a.name)
            if not nm.startswith(self.task_objects):
                fixed = True  # lite mode: only things the tasks use stay movable
                rp = (
                    self.settled_poses() or rp
                )  # fixed at the settled pose of the full mode, so it matches the things that still move
        if raw:
            frag = a.body_xml(pos=(xy[0], xy[1], z), yaw=yaw, fixed=fixed, prefix=prefix, mass=mass, root_pose=rp)
        else:
            frag = a.placed(xy, yaw=yaw, z=z, fixed=fixed, mass=mass, prefix=prefix, root_pose=rp)
        self.world += frag
        if a.name not in self._seen:
            self.mesh += a.asset_xml
            self._seen.add(a.name)
        self.used[prefix or a.name] = a
        self.info[prefix or a.name] = dict(
            asset=a.name, mass=mass, fixed=fixed, z=float(z), xy=[float(xy[0]), float(xy[1])]
        )
        self.contact += a.contact_xml()
        eq = a.meta.get("equality")
        if eq and self.meta_equality and not re.search(r"\{(?!P\})[A-Z]+\}", eq):
            # An object's own equalities (bed rail parallelogram, welds of slip-on and snap lids, the pedal bin and nail clipper
            # linkages, wheelchair folding, ...) enter the scene with it. Those with placeholders other than {P} (the cannula's {M},
            # {A}) need scene-specific substitution and are still added by the code that places them. Added only when meta_equality
            # is true (s01.build sets it); test benches build their own Scene() and add meta equalities by hand, so it is off by
            # default to avoid duplicate names
            self.equality += eq.replace("{P}", (prefix or a.name) + "_")
        # Parts of the same object collide by default, except the pairs computed per object in benchmark/s01/data/selfcollide.json;
        # parent-child parts that must block each other (lid on box, battery door on base) get explicit pairs. The rules and the
        # generation are in src/robocare/physics/selfcollide.py
        self.contact += selfcollide.contact_xml(a, prefix or a.name, fixed=fixed, body_xml=frag)
        self.looks.extend(a.look_assets())
        from . import soft

        soft.after_put(self, a, prefix)  # wheelchair cushion / pillow -> spring columns
        if not collide:  # a look only: its collision shapes touch nothing
            self.world = self.world[:n0] + self.world[n0:].replace('group="3"', 'group="3" contype="0" conaffinity="0"')
        return z + float(a.bounds[1][2] - a.bounds[0][2])

    def camera(self, name, pos, target, fovy=60):
        """A named camera at pos that looks at target."""
        self.world += (
            f'<body name="camera_target_{name}" pos="{target[0]} {target[1]} {target[2]}"/>'
            f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" mode="targetbody" target="camera_target_{name}" fovy="{fovy}"/>'
        )

    def add(self, row):
        """Add one row of the layout table: an object, a camera, a piece of model text, or a step done by code (STEPS)."""
        if "object" in row:
            self.put(
                row["object"],
                tuple(row.get("xy", (0.0, 0.0))),
                row.get("yaw", 0.0),
                row.get("z", 0.0),
                row.get("fixed", True),
                row.get("mass"),
                row.get("name"),
                row.get("raw", False),
                row.get("pose"),
                row.get("collide", True),
            )
        elif "camera" in row:
            self.camera(row["camera"], row["pos"], row["target"], row["fovy"])
        elif "xml" in row:
            setattr(self, row["into"], getattr(self, row["into"]) + row["xml"])
        else:
            self.step_row(row)

    def step_row(self, row):
        raise ValueError(f"Unknown procedural step: {row['step']}")


class ResidentPort:
    """Resident state, pose anchors and physical opening adjustments."""

    def __init__(self, res):
        self.R = res

    def after_physics(self):
        self.R.after_physics()

    def capture_state(self):
        return dict(self.R.body._w)

    def restore_state(self, state):
        self.R.body.update_shape(force=True, saved=state)

    def state(self):
        return self.R.state()

    @property
    def human(self):
        return self.R.h

    @property
    def eyes_closed(self):
        """Asleep at the opening: rendered with closed eyes (appearance only; render/hair_strands.with_eyes)."""
        return self.R.asleep

    def frame(self, name):
        """Anchors that follow his body: resident/head, resident/chest, bed/side (bed surface at his left)."""
        st = self.R.state()
        if name == "resident/head":
            return np.asarray(st["head"], float), np.eye(3)
        if name == "resident/chest":
            return (np.asarray(st["shoulders"]["L"], float) + np.asarray(st["shoulders"]["R"], float)) / 2, np.eye(3)
        if name == "bed/side":
            p = np.asarray(st["pos"], float)
            return np.array(
                [p[0] + 0.12, float(np.clip(p[1] + 0.30, BED_Y - 0.36, BED_Y + 0.36)), BED_TOP + 0.05]
            ), np.eye(3)
        return None

    def wear_hat_now(self, obj):
        from robocare.resident import person

        person.place_hat(self.R, obj)


def move_seated(data, xy, yaw_delta):
    """Move the occupied chair and cushion together around the right frame root."""
    origin = data.joint("wheelchair_frame_r_free").qpos[:3].copy()
    target = np.array([*xy, origin[2]])
    rot = R.from_euler("z", yaw_delta, degrees=True)
    for name in ("wheelchair_frame_r_free", "wheelchair_cushion_cushion_free", "p_root"):
        q = data.joint(name).qpos
        q[:3] = target + rot.apply(q[:3] - origin)
        q[3:] = (rot * R.from_quat(q[3:], scalar_first=True)).as_quat(scalar_first=True)


def offer(b, setup, pose):
    """Retain the receiving pose when transferring a room opening to the apartment."""
    setup["offered_pose"] = pose
    offer_hand(b.resident.R, pose)


def offer_hand(resident, pose):
    """Set the published hand pose and its supporting muscle tone together."""
    import mujoco

    from robocare.resident import resident_in_home

    model, data = resident.m, resident.d
    resident_in_home.apply_old_person_opening(resident.h, "old_person/" + pose)
    mujoco.mj_forward(model, data)
    resident.body = resident_in_home.old_person_body(model, data, resident.h)
    resident.body.update_shape(force=True)
    mujoco.mj_forward(model, data)


def seat_offered_item(b, key, body, *, actor=None):
    import mujoco

    from robocare.resident import handover

    # Only the loose offered root changes. Never displace the person or set a
    # contact force. Align by the COM and stop just above first contact.
    root = b.model.body(body).id
    owner = b.home if hasattr(b, "room_origin") else b
    m, d = owner.model, owner.data
    if actor is None:
        actor = b.resident.R.h
    site = np.asarray(handover.sites(actor, d)["receive.R"]["pos"])
    palm, fingers = handover.hand_geoms(m, actor, "R")
    qa, va = b.objects[key]["qadr"], b.objects[key]["dadr"]
    d.qvel[va : va + 6] = 0
    d.qpos[qa : qa + 3] += site - d.subtree_com[root]
    start = float(d.qpos[qa + 2])
    geoms = np.flatnonzero((m.body_rootid[m.geom_bodyid] == root) & ((m.geom_contype != 0) | (m.geom_conaffinity != 0)))

    def gap(dz):
        d.qpos[qa + 2] = start + dz
        mujoco.mj_fwdPosition(m, d)
        return min(mujoco.mj_geomDistance(m, d, int(a), int(c), 0.03, None) for a in geoms for c in palm | fingers)

    lo, hi = -0.025, 0.12
    if gap(hi) <= 0.0 or gap(lo) > 0.0:
        raise ValueError("Offered item is not above the expected support")
    for _ in range(17):
        mid = (lo + hi) / 2
        if gap(mid) < 0.00005:
            lo = mid
        else:
            hi = mid
    gap(hi)
    mujoco.mj_forward(m, d)
