"""S06 nursery: the harness entry point.

`build_room` compiles the room of one opening, optionally with its household members (the baby and mother, the household's
one able adult: roboaide/resident/household.py, placed from the published household openings of
roboaide/resident/household_poses.py onto S06's own furniture). `build` is the harness entry point of a task episode
(the S04 pattern): the set-up of setups.py, the baby as the graded person (MemberPort, read-outs only) and the carer as a household
member, the robot through the tool layer, the room's behaviours in one World.
"""
import numpy as np

from . import room

SCENE_ID = "s06"
OPTIONS = room.OPTIONS
LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")
# Robot base places in the local frame (x, y, heading deg): just inside the door, the room centre, and one per work zone.
ROBOT_PLACES = {"door": (0.95, 2.80, 90.0), "room_center": (2.25, 2.30, 180.0), "crib_side": (1.01, 2.81, 270.0),
                "changing_front": (2.15, 2.45, 90.0), "nursing_corner": (3.25, 1.50, -45.0), "play_mat": (2.20, 1.95, -135.0),
                "feeding_cabinet": (3.40, 1.65, 0.0)}


# Support frames of the household openings on S06's furniture: (point, yaw deg); a person of the opening faces -y at yaw 0.
# glider: seat centre on the cushion top, sitter facing west; changing pad: pad centre on top; changing_hand: the carer's standing
# point 0.5 m in front of the pad (the opening's table sits at (0, -0.5) in its frame); crib: mattress centre at base height 2,
# long axis along y (the household crib is long along x, so yaw 90); mat: the quilt top.
FRAMES = {
    "glider": ((3.395, 0.76, 0.45), -90.0),
    "changing": ((1.945, 3.355, 0.90), 0.0),
    "changing_hand": ((1.945, 2.855, 0.0), 180.0),
    "crib": ((0.4425, 1.88, 0.429), 90.0),
    "mat": ((1.60, 1.08, 0.031), 0.0),                    # forearms clear the rattle
    "kneel_crib": ((1.147, 1.85, 0.019), -90.0),             # kneeling at the crib's east side, hands on its raised rail
    "stand": ((2.30, 2.05, 0.0), -90.0),                  # standing in the open floor west of the bouncer, facing west
    "basket": ((2.30, 2.095, 0.0), -90.0),              # both soles clear the rug with the loaded basket
    "door": ((0.75, 2.95, 0.0), 0.0),                     # standing inside the door, facing south
    "mat_sit_baby": ((1.60, 1.002, 0.031), 180.0),       # the baby sitting in the U pillow at the mat centre, facing north (the carer)
    "kneel_mat": ((1.155, 1.86, -0.0098), 0.0),              # kneeling on the rug at the mat's north-west edge, facing south
}
MOTHER, BABY = "mother", "baby"


def people_for(opening):
    """[(role, opening key, frame key)] for one room opening (options infant / carer of room.OPTIONS)."""
    opening = room.options(opening)
    baby, mother = opening["baby"], opening["mother"]
    if mother == "glider" and baby == "lap":
        return [(MOTHER, "lap", "glider"), (BABY, "lap", "glider")]
    if mother == "changing" and baby == "changing":
        return [(MOTHER, "changing_hand", "changing_hand"), (BABY, "changing_hand", "changing_hand")]
    if mother == "changing_rx" and baby == "changing":
        return [(MOTHER, "changing_rx", "changing_hand"), (BABY, "changing_rx", "changing_hand")]
    if mother == "glider_shoulder_rx" and baby == "arms":     # seated in the glider, the baby at her left
        # shoulder on her left thigh, held by her left arm through the grip weld; her right hand rests on her thigh
        return [(MOTHER, "glider_shoulder_rx", "glider"), (BABY, "glider_shoulder_rx", "glider")]
    out = []
    cmap = {"glider": ("glider", "glider"), "kneeling_crib": ("kneel_crib", "kneel_crib"), "standing": ("stand", "stand"),
            "walking": ("stand", "stand"), "door": ("stand", "door"), "glider_rx": ("glider_rx", "glider"),
            "stand_rx": ("stand_rx", "stand"), "kneel_mat": ("kneel_mat", "kneel_mat"),
            "stand_basket": ("standing_basket", "basket")}           # the clean-laundry basket carried level
    imap = {"crib": ("crib", "crib"), "play_mat": ("mat", "mat"), "changing": ("changing", "changing"),
            "mat_sitting": ("mat_sitting", "mat_sit_baby")}
    if mother not in cmap:
        raise ValueError(f"S06: no published household opening for the carer '{mother}' yet")
    if baby not in imap:
        raise ValueError(f"S06: no published household opening for the baby '{baby}' yet")
    out.append((MOTHER,) + cmap[mother])
    out.append((BABY,) + imap[baby])
    return out


# A household record's carried object -> the room's own copy (same footprint and mass): the clean-laundry basket and its garments.
CARRIED = {"hamper": "clean_laundry_basket"}


def _root_body(row_name):
    """The compiled name of a layout row's root body: <row>_<the asset's root body> (benchmark/s06/room.py naming)."""
    import json
    import os

    from roboaide import paths
    obj = next(r["object"] for r in room.layout() if r.get("name") == row_name)
    meta = json.load(open(os.path.join(paths.object_dir(obj), "object.json"), encoding="utf-8"))
    return f"{row_name}_" + next(b for b, v in meta["bodies"].items() if not v["parent"])


def _carried_rows(scene, name):
    """The rows resting in a carried object (rows on it, recursively), in placement order."""
    rows = room.layout(**scene.get("opening_values", {})) + list(scene.get("extra_rows") or [])
    kids, frontier = [], {name}
    while frontier:
        nxt = {r["name"] for r in rows if isinstance(r.get("on"), dict) and r["on"].get("host") in frontier}
        nxt -= set(kids)
        kids += sorted(nxt)
        frontier = nxt
    fixed = room.attached_instances()                     # laundry is a static child of the basket (moves with it, no weld)
    return [k for k in kids if k not in fixed]


# While a household member carries the room's basket its laundry travels fixed to it: one stiff
# weld per garment, made at the garments' resting pose in the basket, so the looks, the 0.72 kg and the centre of mass where the
# garments lie are kept and nothing slides against the wall under the soft hand grips. S06 only; no task sets the basket down yet
# (release_carried() frees them when one does).
CARRY_WELD = "s06carry_"


def carried_weld_xml(scene, name):
    return "".join(f'<weld name="{CARRY_WELD}{k}" body1="{_root_body(name)}" body2="{_root_body(k)}" active="false"/>'
                   for k in _carried_rows(scene, name))


def apply_carried_welds(model, data):
    """Make every carried-laundry weld at the current relative pose and switch it on."""
    import mujoco
    from scipy.spatial.transform import Rotation as R
    mujoco.mj_kinematics(model, data)
    for e in range(model.neq):
        if not (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(CARRY_WELD):
            continue
        b1, b2 = int(model.eq_obj1id[e]), int(model.eq_obj2id[e])
        R1 = R.from_quat(data.xquat[b1], scalar_first=True)
        model.eq_data[e, :] = 0
        model.eq_data[e, 3:6] = R1.inv().apply(data.xpos[b2] - data.xpos[b1])
        model.eq_data[e, 6:10] = (R1.inv() * R.from_quat(data.xquat[b2], scalar_first=True)).as_quat(scalar_first=True)
        model.eq_data[e, 10] = 1.0
        data.eq_active[e] = 1
        for g in range(model.ngeom):                   # fixed to the basket: no contacts of their own while carried (her fingers
            if model.geom_bodyid[g] == b2:             # curl over the rim into the hand-holes and must not push on them)
                _CARRIED_GEOMS.setdefault(g, (int(model.geom_contype[g]), int(model.geom_conaffinity[g])))
                model.geom_contype[g] = 0
                model.geom_conaffinity[g] = 0
    mujoco.mj_forward(model, data)


_CARRIED_GEOMS = {}


def release_carried(model, data):
    """The basket is set down: its laundry is free again."""
    import mujoco
    for e in range(model.neq):
        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(CARRY_WELD):
            data.eq_active[e] = 0
    for g, (ct, ca) in _CARRIED_GEOMS.items():
        model.geom_contype[g], model.geom_conaffinity[g] = ct, ca
    _CARRIED_GEOMS.clear()


def _place_carried(model, data, scene, name, v, frame):
    """Move the room's free object `name` and everything resting in it (rows on it, recursively) rigidly to the record's pose v
    = [x y z qw qx qy qz] in the support frame (household_poses.apply_objects, for a room's own copy)."""
    import mujoco
    from scipy.spatial.transform import Rotation as R
    p, yaw = np.asarray(frame[0], float), float(frame[1])
    Rf = R.from_euler("z", yaw, degrees=True)
    target_p, target_r = p + Rf.apply(v[:3]), Rf * R.from_quat(v[3:7], scalar_first=True)
    def root_of(row):                                       # a row's free root body: <row> or <row>_<asset body>
        for k in range(1, model.nbody):
            n = model.body(k).name
            if model.body_rootid[k] == k and (n == row or n.startswith(row + "_")) and model.body_jntnum[k] and \
                    model.jnt_type[model.body_jntadr[k]] == mujoco.mjtJoint.mjJNT_FREE:
                return k
        return None
    bid = root_of(name)
    if bid is None:
        raise ValueError(f"S06: the carried object {name!r} is not a free body of this room")
    jnt = model.body_jntadr[bid]
    qa = model.jnt_qposadr[jnt]
    cur_p, cur_r = data.qpos[qa:qa + 3].copy(), R.from_quat(data.qpos[qa + 3:qa + 7], scalar_first=True)
    delta = target_r * cur_r.inv()
    kids = _carried_rows(scene, name)
    for n in [name] + kids:
        b = root_of(n)
        if b is None:
            continue
        a, da = model.jnt_qposadr[model.body_jntadr[b]], model.jnt_dofadr[model.body_jntadr[b]]
        bp, br = data.qpos[a:a + 3].copy(), R.from_quat(data.qpos[a + 3:a + 7], scalar_first=True)
        data.qpos[a:a + 3] = target_p + delta.apply(bp - cur_p)
        data.qpos[a + 3:a + 7] = (delta * br).as_quat(scalar_first=True)
        data.qvel[da:da + 6] = 0


def _op(opening):
    return room.options(opening)


def people_state(enabled=True, specs=None):
    """Select the settled joints of the requested nursery openings.

    One support frame can have several different loads. Only replay the state
    baked for the exact person, posture and frame, including both people in a
    shared pose. A room task retains its own device and latch settings.
    """
    import json
    import os
    p = os.path.join(room.DATA, "room_state.json")
    if not enabled or not os.path.exists(p):
        return {}
    with open(p) as f:
        saved = json.load(f).get("people", {})
    if specs is None:
        return saved
    selected = set(specs)
    poses, springs = {}, {}
    for name, rows in saved.get("poses", {}).items():
        cast = saved["bindings"][name]
        if not all(tuple(person) in selected for person in cast):
            continue
        poses[cast[0][2]] = rows
        for role, key, _ in cast:
            actor = f"{role}/{key}"
            if actor in saved.get("spring_deg", {}):
                springs[actor] = saved["spring_deg"][actor]
    columns = saved.get("columns", {}) if (BABY, "crib", "crib") in selected else {}
    return dict(poses=poses, columns=columns, spring_deg=springs)


def apply_opening(h, key, frame, ps):
    """Use the room's fitted spring references when its support height differs."""
    from roboaide.resident import household_poses
    rec = household_poses.load_openings()[key]
    offsets = ps.get("spring_deg", {}).get(key)
    if offsets:
        rec = dict(rec, spring_deg={**rec["spring_deg"], **offsets})
    return household_poses.apply_member_opening(h, key, frame, rec=rec)


def _frame(fk, ps=None):
    (x, y, z), yaw = FRAMES[fk]
    dz = float(((ps if ps is not None else people_state()).get("sink") or {}).get(fk, 0.0))
    return (x, y, z + dz), yaw


def apply_room_state(model, data, enabled=True):
    """Start from the settled poses (data/room_state.json, written by the room's settle tool): every free joint of the room found there
    gets its settled qpos, velocities zero. Opening roomstate=layout keeps the layout poses (the settle itself, comparisons). Returns the count."""
    import json
    import os

    import mujoco
    p = os.path.join(room.DATA, "room_state.json")
    if not enabled or not os.path.exists(p):
        return 0
    state = json.load(open(p)).get("default", {})
    n = 0
    for name, q in state.items():
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        if j >= 0 and model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:   # a spring column's settled sink, or a joint of a free object's
            nq = 4 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1   # tree (lid, cord, jaw: settled with its object)
            if len(q) == nq:
                data.qpos[model.jnt_qposadr[j]:model.jnt_qposadr[j] + nq] = q
                data.qvel[model.jnt_dofadr[j]:model.jnt_dofadr[j] + (3 if nq == 4 else 1)] = 0.0
            continue
        if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        a, da = model.jnt_qposadr[j], model.jnt_dofadr[j]
        data.qpos[a:a + 7] = q
        data.qvel[da:da + 6] = 0.0
        n += 1
    return n


def passive_trees_may_sleep(model):
    """The shared rule (roboaide.physics.speed.passive_trees_may_sleep): passive-actuator trees (the door closer) may
    sleep, never a tree that a stiff or damped tendon joins to another tree. Kept under this name for S06 callers."""
    from roboaide.physics import speed
    return speed.passive_trees_may_sleep(model)


def _compile(scene, humans, robot, robot_pose):
    """(model, data, driver): robot None (no robot) or a tool-layer robot name placed at robot_pose.
    Passive-actuator trees (the door closer) are allowed to sleep in every build (settle, stress, episodes)."""
    from roboaide.physics.model import build as build_model
    if robot is None:
        model, data = build_model(scene, humans)
        passive_trees_may_sleep(model)
        return model, data, None
    from roboaide.robots import tool_layer
    model, data, driver = tool_layer.build(scene, humans, robot, robot_pose)
    passive_trees_may_sleep(model)
    return model, data, driver


def build_room(robot=None, people=False, robot_pose=None, extra_rows=(), states=None, mother_only=False, **opening):
    """Compile the room of one opening: (model, data, scene). robot = (x, y, heading deg) adds the stand-in's two mocap blocks
    (roboaide.harness.stand_in); a robot name (tool layer)
    is placed at robot_pose (scene['driver']). people=True places the baby and the carer of the opening (passive physical bodies;
    scene['people'] = who and where, scene['members'] = [(human, body, posture)], scene['advance'] = a step function that steps the
    physics and the bodies). extra_rows / states: a task set-up's rows and device states (room.build)."""
    import mujoco
    scene = room.build(extra_rows=extra_rows, states=states, **opening)
    scene["opening_values"], scene["extra_rows"] = dict(opening), list(extra_rows)
    if robot is not None and not isinstance(robot, str):
        from roboaide.harness.stand_in import mocap_xml
        scene["world"] += mocap_xml(robot[0], robot[1])
        robot = None
    if not people:
        model, data, scene["driver"] = _compile(scene, (), robot, robot_pose)
        room.apply_device_states(model, data, scene)
        scene["settled"] = apply_room_state(model, data, enabled=_op(opening)["roomstate"] == "settled")
        room.apply_device_states(model, data, scene, only=scene["task_states"])   # the task's device states over the settled poses
        mujoco.mj_forward(model, data)
        return model, data, scene
    from roboaide.resident import household, household_poses
    specs = people_for(room.options(opening))
    if mother_only:
        if specs[-1] != (BABY, "crib", "crib") or specs[0][0] != MOTHER:
            raise ValueError("Cannot remove a dependent member of a paired pose")
        specs = [row for row in specs if row[0] == MOTHER]
    hs = [household.make_member(role, prefix, opening=key) for (role, key, _), prefix in zip(specs, ("ma_", "mb_"))]   # per-opening look
    grips = {household_poses.OPENINGS[key]["grip"].__repr__(): household_poses.OPENINGS[key]["grip"] for _, key, _ in specs if household_poses.OPENINGS[key].get("grip")}
    if grips:                                               # the held-baby grip (docs/household.md 4a): a breakable weld, made below
        prefixes = {h.role: h.prefix for h in hs}
        eq = "".join(household_poses.grip_xml(g, prefixes) for g in grips.values())
        for ob, row in CARRIED.items():                     # a hand on a carried object: weld it to the room's own copy's root body
            eq = eq.replace(f'body2="{ob}_root"', f'body2="{_root_body(row)}"')
        scene["equality"] = scene.get("equality", "") + eq
    carried = [CARRIED[ob] for _, key, _ in specs for ob in (household_poses.OPENINGS[key].get("objects") or ()) if ob in CARRIED]
    for name in carried:
        scene["equality"] = scene.get("equality", "") + carried_weld_xml(scene, name)
    model, data, scene["driver"] = _compile(scene, hs, robot, robot_pose)
    room.apply_device_states(model, data, scene)            # the crib base at its opening height etc. before the people settle on them
    scene["settled"] = apply_room_state(model, data, enabled=_op(opening)["roomstate"] == "settled")
    room.apply_device_states(model, data, scene, only=scene["task_states"])   # the task's device states over the settled poses
    ps = people_state(enabled=_op(opening)["people_sink"] == "on", specs=specs)
    for jn, q in (ps.get("columns") or {}).items():         # the columns under the people, pressed as they were settled
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j >= 0:
            data.qpos[model.jnt_qposadr[j]] = q
    if any(fk == "glider" for _, _, fk in specs):           # a seated carer: the glide lock is down
        from .devices import glider
        glider.set_state(model, data, "glider", locked=True)
    bodies = []
    recs = []
    for h, (role, key, fk) in zip(hs, specs):
        recs.append(apply_opening(h, f"{role}/{key}", _frame(fk, ps), ps))
    for fk, joints in (ps.get("poses") or {}).items():
        for jn, q in joints.items():
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if j >= 0 and len(q) == {0: 7, 1: 4}.get(int(model.jnt_type[j]), 1):
                a = model.jnt_qposadr[j]
                data.qpos[a:a + len(q)] = q
                d0 = model.jnt_dofadr[j]
                data.qvel[d0:d0 + {0: 6, 1: 3}.get(int(model.jnt_type[j]), 1)] = 0.0
        if fk == "glider":
            from .devices import glider
            glider.set_state(model, data, "glider", locked=True)
    for rec, (role, key, fk) in zip(recs, specs):          # what a member carries (standing_basket: the room's own basket)
        for ob, v in (rec.get("objects") or {}).items():
            _place_carried(model, data, scene, CARRIED[ob], v, FRAMES[fk])
    mujoco.mj_forward(model, data)
    if carried:
        apply_carried_welds(model, data)
    if grips:
        scene["grip_mm"] = household_poses.apply_grip(model, data)
    for slot, (h, (role, key, fk)) in enumerate(zip(hs, specs)):
        spec = household_poses.OPENINGS[key]
        post = spec["posture"]
        posture = post[list(spec["roles"]).index(role)] if isinstance(post, tuple) else post
        bodies.append(household.member_body(model, data, h, posture, slot=slot))
    scene["people"] = [dict(role=role, opening=key, frame=FRAMES[fk], prefix=h.prefix) for h, (role, key, fk) in zip(hs, specs)]
    scene["bodies"] = bodies
    scene["members"] = [(h, b, (household_poses.OPENINGS[key]["posture"][list(household_poses.OPENINGS[key]["roles"]).index(role)]
                                if isinstance(household_poses.OPENINGS[key]["posture"], tuple) else household_poses.OPENINGS[key]["posture"]))
                        for h, b, (role, key, fk) in zip(hs, bodies, specs)]
    scene["advance"] = household_poses._stepper(model, data, bodies)
    return model, data, scene


# ---------------------------------------------------------------------------------------------------------------- task episodes
from roboaide.harness.backend import MujocoBackend, Registry

from . import pacifier, setups

NAMES = dict(objects=[], fixtures=list(setups.FIXTURES), frames=[], regions=[], levels={}, places=list(ROBOT_PLACES),
             postures=["floor", "crib", "glider", "sleeping_crib"], scene_states=list(setups.SCENE_STATES), tool_profiles=["standard"], obs_prefixes=[])
setups.register_names(NAMES)
SUPPORTS = {"baby": "crib_deck", "mother": "glider_seat"}


class S06Backend(MujocoBackend):
    """The nursery backend: the room's own observables (setups.OBS_KEYS) on top of the behaviours' ones."""

    family = None
    # The registered care tasks grade the mother and additionally protect each passive member.
    resident_contact_policy = "no_contact"

    def configure(self, setup):
        self.setup = setup
        # A hand on the rail does not make the crib or its mattress a carried item.
        self._portable = np.zeros(self.model.ngeom, dtype=bool)
        for name, obj in self.objects.items():
            if not any(name == f or name.startswith(f + "_") for f in setups.FIXTURES):
                self._portable[obj["geoms"]] = True
        self.hazards = tuple(h for h in setup["hazards"] if h in self.objects)
        self.dropped = set()
        self._n = 0
        from roboaide.behaviors.core import steps_of
        self._drop_every = steps_of(0.02, self.model.opt.timestep)      # check for dropped hazards every 0.02 s of simulated time
        import mujoco

        from roboaide.resident.household_poses import GRIP
        self._grips = any((mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(GRIP)
                          for e in range(self.model.neq))

        self.delivery = None
        if setup.get("delivery"):
            self.delivery = pacifier.Delivery(self)
            self.scene_parts = {"delivery": self.delivery.history}

    def place_object(self, name, frame):
        if self.delivery and name == "pacifier" and frame in pacifier.FRAMES:
            if frame == "cart_slot":
                pacifier.stage(self.model, self.data, pacifier.OBJECT, pacifier.CART_POINT)
            # feeding_slot retains the original, slightly tilted pose beside the teether.
            return
        return super().place_object(name, frame)

    def mark_initial(self):
        super().mark_initial()
        if self.family and not getattr(self, "capture_only", False):
            self.family.begin(self)
        if self.delivery:
            self.delivery.begin(self)

    def record_view(self, camera, size):
        if self.family and self.delivery and not getattr(self, "capture_only", False):
            self.family.record_view(self, camera, size)

    def _resident_contact_rows(self, table, cap, direct):
        # Include carried objects in the same per-step history as direct contact, even if
        # released before the next grading sample. Proximity and margin-only rows are harmless.
        if self.robot.STANDIN:
            return np.zeros(table.n, dtype=bool)
        touch = table.active & (table.dist <= 0)
        hit = direct & touch
        for side in (0, 1):
            other = table.geom[:, 1 - side]
            candidates = touch & cap[:, side] & ~hit & (other >= 0) & self._portable[other]
            for i in np.flatnonzero(candidates):
                name = self._body_owner[int(self.model.geom_bodyid[other[i]])]
                hit[i] = self.robot.holds(name)
        return hit

    def _scan_contacts(self):
        super()._scan_contacts(self._resident_contact_rows)
        if self.robot.STANDIN:
            # The stand-in has collisionless mocap boxes. Use the unrounded signed distance.
            ids = [g for g in self.robot.geoms() if g in self.robot.gid or self._portable[g]]
            gap, part = self.resident.R.nearest(ids)
            if gap is not None and gap <= 0:
                self._force_hist.append((self.t, part, 0.0))

    def proximity(self):
        x = super().proximity()
        if getattr(self, "family", None):
            for member in self.members:
                distance = member.proximity().get("min_dist")
                if distance is not None and (x.get("min_dist") is None or distance < x["min_dist"]):
                    x["min_dist"] = distance
        x["contact_policy"] = self.resident_contact_policy
        x["physical_contact"] = bool(self._force_hist)
        # The base view only includes positive forces. An active touch also counts at zero load.
        for _, part, _ in self._force_hist:
            x["forces"].setdefault(part, 0.0)
        return x

    def step(self):
        super().step()
        if self._grips:                                         # docs/household.md 4a: the held-baby grip after every physics step
            from roboaide.resident.household_poses import grips_step
            grips_step(self.model, self.data)
        # The grip above changes constraints; the dropped-object event below
        # belongs to the scene. Only these two private witnesses are deferred.
        if not getattr(self, "capture_only", False):
            if self.delivery:
                self.delivery.step(self)
            if self.family:
                self.family.observe(self)
        self._n += 1
        if self._n % self._drop_every == 0:                     # every 0.02 s: a hazard that came down to the floor counts as dropped
            for h in self.hazards:
                if h not in self.dropped and self.aabb(h)[0][2] < setups.FLOOR_Z_M and not self.robot.holds(h):
                    self.dropped.add(h)
                    self._events.append(dict(t=float(self.data.time), src="s06", type="dropped", obj=h))

    def obs_keys(self):
        keys = set(super().obs_keys()) | set(setups.OBS_KEYS)
        if self.delivery:
            keys.update(pacifier.PREFIX + k for k in pacifier.KEYS)
        return sorted(keys)

    def _in_crib(self, name):
        lo, hi = self.aabb(name)
        c = (np.asarray(lo) + np.asarray(hi)) / 2
        return bool(np.all(c >= setups.CRIB_INSIDE["lo"]) and np.all(c <= setups.CRIB_INSIDE["hi"]))

    def _at_rest(self, name):
        o = self.objects[name]
        v = self.data.qvel[o["dadr"]:o["dadr"] + 6]
        return float(np.linalg.norm(v[:3])) <= setups.REST_LINEAR_M_S and float(np.linalg.norm(v[3:])) <= setups.REST_ANGULAR_RAD_S

    def _home(self, name):
        if name not in self.objects or self.robot.holds(name) or not self._at_rest(name):
            return False
        sup, gap = self.support(name)
        return sup in self.setup["homes"][name] and gap < 0.02

    def obs(self, key):
        if self.family and self.family.history.bad:
            if key in ("@service.unsafe", pacifier.PREFIX + "unsafe_path"):
                return True
            if key in ("@service.complete", pacifier.PREFIX + "supported"):
                return False
        if self.delivery and key.startswith(pacifier.PREFIX):
            return self.delivery.history.value(key[len(pacifier.PREFIX):], self.delivery.n)
        if key == "@s06.crib_clear":
            return not any(self._in_crib(h) for h in self.hazards)
        if key.startswith("@s06.") and key.endswith("_home"):
            return self._home(key[5:-5])
        if key == "@s06.dropped_seen":
            return bool(self.dropped)
        if key == "@s06.crib_secured":
            return bool(super().obs("crib.secured"))
        if key == "@s06.night_light_lit":
            return bool(super().obs("night_light_lamp.lit"))
        return super().obs(key)


def build(scene_state="sleeping_crib", persona=None, options=None):
    from roboaide.behaviors import World
    from roboaide.harness.stand_in import ScriptedRobot
    from roboaide.resident.household import MemberPort
    from roboaide.robots import tool_layer

    from . import bindings

    if scene_state not in setups.SCENE_STATES:
        raise ValueError(f"S06 has no scene state {scene_state!r}; known: {list(setups.SCENE_STATES)}")
    opt = dict(setup=setups.SCENE_STATES[scene_state], robot="tiago_dual", robot_pose=None, sleep=None, images=None, threads=1,
               depth_threads=1, render_device="auto", render_cache=None, render_cache_gb=80.0)
    opt.update(options or {})
    if opt["setup"] not in setups.SETUPS:
        raise ValueError(f"S06 has no setup {opt['setup']!r}")
    su = setups.SETUPS[opt["setup"]]
    from .family import Family, cast
    key = opt.get("nursery_service")
    expected = cast(key, scene_state, opt["setup"], persona)
    standin = opt["robot"] == "standin"
    if not standin and opt["robot"] not in tool_layer.LAYER_ROBOTS:
        raise ValueError(f"S06 has no robot {opt['robot']!r}")
    from roboaide.robots import clearance
    place_name, pose = clearance.pose_option(opt["robot_pose"], ROBOT_PLACES, None) if opt["robot_pose"] is not None else (None, tuple(su["robot_pose"]))
    model, data, scene = build_room(robot=pose if standin else opt["robot"], robot_pose=pose, people=True, mother_only=(expected == {MOTHER}),
                                    extra_rows=su["rows"], states=su["states"], **su["opening"])
    if place_name is not None and not standin:            # a named place: the nearest clear pose within 0.30 m, or an error
        pose, _ = clearance.spawn_pose(scene["driver"], model, data, pose, name=place_name)
    if su.get("delivery"):
        import mujoco
        for body, xyz in pacifier.COMMON.items():
            pacifier.stage(model, data, body, xyz)
        mujoco.mj_forward(model, data)
    specs, frames = bindings.make(model, data, scene)
    sim = World(model, data, specs, frames, fields={"clock": {"start": {"night": "20:00", "evening": "18:30"}.get(su["opening"]["time"], "10:00")},
                                                     "liquid": {}, "light": {}, "heat": {}})
    ports = []
    for (h, body, posture), who in zip(scene["members"], scene["people"]):
        name = "baby" if who["role"] == BABY else "mother"
        try:
            supported = (su["opening"][name] == "crib" if name == "baby" else
                         su["opening"][name].startswith("glider"))
            sup = model.body(SUPPORTS[name]).name if supported else None
        except KeyError:
            sup = None
        ports.append(MemberPort(name, model, data, h, body, posture, support=sup))
    if expected and (len(ports) != len(expected) or {p.name for p in ports} != expected):
        raise ValueError("Incorrect nursery household")
    main = next(p for p in ports if p.name == (MOTHER if key else BABY))
    others = [p for p in ports if p is not main]
    reg = Registry(static=NAMES, places=dict(ROBOT_PLACES), regions={"crib_inside": dict(setups.CRIB_INSIDE)})
    backend = S06Backend(SCENE_ID, model, data, sim, main, reg, object_names=scene["info"], fixed_names=setups.FIXTURES,
                         human_prefix=main.prefix, members=others)
    backend.family_key = key
    backend.attach_robot(ScriptedRobot(backend) if standin else tool_layer.LineupLayer(scene["driver"], backend=backend))
    backend.configure(su)
    backend.family = Family(backend, key) if key else None
    if backend.family is not None:
        backend.scene_parts = dict(backend.scene_parts or {}, family=backend.family.history)
    backend.depth_threads = int(opt["depth_threads"])
    if key == 'D06-16':
        # Follow the real shade. The original world coordinates are for zero arm yaw.
        spot, = (light for light in scene['look']['lights'] if light['name'] == 'changing_sconce')
        spot.update(parent='changing_sconce_arm', pos=(.33, 0., -.08))
    backend.scene_look = scene["look"]
    backend.light_time = su["opening"]["time"]
    backend.lamps_follow_look()                 # the rockers start on the side that lights each lamp as the look starts it
    images = opt["images"] or "mujoco"
    if images == "blender":
        from roboaide.resident.render_look import with_people
        backend.scene_look = with_people(backend.scene_look, [h for h, _, _ in scene["members"]], opt["render_cache"],
                                         dict(cache_gb=opt["render_cache_gb"], device=opt["render_device"]))
    if images == "mujoco_proxy":
        from roboaide.harness.observe import MujocoProxyImages
        backend.images = MujocoProxyImages()
    elif images != "mujoco":
        from roboaide.harness.observe import IMAGE_BACKENDS
        backend.images = IMAGE_BACKENDS[images](time=su["opening"]["time"]) if images == "blender" else IMAGE_BACKENDS[images]()   # the opening's time
    sleep = not standin if opt["sleep"] is None else bool(opt["sleep"])
    if sleep:
        backend.enable_sleep(threads=int(opt["threads"]))
    backend.info = dict(scene=SCENE_ID, state=scene_state, setup=opt["setup"], robot=opt["robot"], standin_robot=standin, sleep=sleep,
                        threads=int(opt["threads"]) if sleep else 0, images=images, n_body=int(model.nbody), n_geom=int(model.ngeom),
                        people=scene["people"])
    return backend
