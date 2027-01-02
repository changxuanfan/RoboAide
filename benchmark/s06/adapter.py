"""S06 nursery: the harness entry point.

`build_room` compiles the room of one opening, optionally with its household members (the baby and mother, the household's
one able adult: src/robocare/resident/household.py, placed from the published household openings of
src/robocare/resident/household_poses.py onto S06's own furniture). `build` is the harness entry point of a task episode
(the S04 pattern): the set-up of setups.py, the baby and the carer through MemberPort, the robot through the tool layer, the room's behaviours in one World.
"""

import numpy as np

from benchmark import objects
from benchmark.scene import scene_options

from . import room

SCENE_ID = "s06"
TIME_OPTION = "time"
OPTIONS = room.OPTIONS
# Robot base places in the local frame (x, y, heading deg): just inside the door, the room centre, and one per work zone.
ROBOT_PLACES = {
    "door": (0.95, 2.90, -28.0),
    "room_center": (2.25, 2.30, 180.0),
    "crib_side": (1.01, 2.81, 270.0),
    "changing_front": (2.15, 2.45, 90.0),
    "nursing_corner": (3.25, 1.50, -45.0),
    "play_mat": (2.20, 1.95, -135.0),
    "feeding_cabinet": (3.40, 1.65, 0.0),
    "ottoman_side": (2.18, 2.03, -90.0),
    "play_side": (2.23, 2.13, -90.0),
    "cart_side": (2.30, 2.10, 90.0),
    "feeding_side": (2.24, 2.21, 0.0),
    "wardrobe_side": (2.95, 1.58, 0.0),
    "chair_side": (2.95, 1.58, -45.0),
}


# Support frames of the household openings on S06's furniture: (point, yaw deg); a person of the opening faces -y at yaw 0.
# glider: seat centre on the cushion top, sitter facing west; changing pad: pad centre on top; changing_hand: the carer's standing
# point 0.5 m in front of the pad (the opening's table sits at (0, -0.5) in its frame); crib: mattress centre at base height 2,
# long axis along y (the household crib is long along x, so yaw 90); mat: the quilt top.
FRAMES = {
    "glider": ((3.395, 0.76, 0.45), -90.0),
    "changing": ((1.945, 3.355, 0.90), 0.0),
    "changing_hand": ((1.945, 2.855, 0.0), 180.0),
    "crib": ((0.4425, 1.88, 0.429), 90.0),
    "mat": ((1.60, 1.08, 0.031), 0.0),  # forearms clear the rattle
    "kneel_crib": ((1.147, 1.85, 0.019), -90.0),  # kneeling at the crib's east side, hands on its raised rail
    "stand": ((2.30, 2.05, 0.0), -90.0),  # standing in the open floor west of the bouncer, facing west
    "basket": ((2.30, 2.095, 0.0), -90.0),  # both soles clear the rug with the loaded basket
    "door": ((0.75, 2.95, 0.0), 0.0),  # standing inside the door, facing south
    "mat_sit_baby": (
        (1.60, 1.002, 0.031),
        180.0,
    ),  # the baby sitting in the U pillow at the mat centre, facing north (the carer)
    "kneel_mat": ((1.155, 1.86, -0.0098), 0.0),  # kneeling on the rug at the mat's north-west edge, facing south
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
    if mother == "glider_shoulder_rx" and baby == "arms":  # seated in the glider, the baby at her left
        # shoulder on her left thigh, held by her left arm through the grip weld; her right hand rests on her thigh
        return [(MOTHER, "glider_shoulder_rx", "glider"), (BABY, "glider_shoulder_rx", "glider")]
    out = []
    cmap = {
        "glider": ("glider", "glider"),
        "kneeling_crib": ("kneel_crib", "kneel_crib"),
        "standing": ("stand", "stand"),
        "walking": ("stand", "stand"),
        "door": ("stand", "door"),
        "glider_rx": ("glider_rx", "glider"),
        "stand_rx": ("stand_rx", "stand"),
        "kneel_mat": ("kneel_mat", "kneel_mat"),
        "stand_basket": ("standing_basket", "basket"),
    }  # the clean-laundry basket carried level
    imap = {
        "crib": ("crib", "crib"),
        "play_mat": ("mat", "mat"),
        "changing": ("changing", "changing"),
        "mat_sitting": ("mat_sitting", "mat_sit_baby"),
    }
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

    from robocare import paths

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
    fixed = room.attached_instances()  # laundry is a static child of the basket (moves with it, no weld)
    return [k for k in kids if k not in fixed]


# While a household member carries the room's basket its laundry travels fixed to it: one stiff
# weld per garment, made at the garments' resting pose in the basket, so the looks, the 0.72 kg and the centre of mass where the
# garments lie are kept and nothing slides against the wall under the soft hand grips. S06 only; no task sets the basket down yet
# (release_carried() frees them when one does).
CARRY_WELD = "s06carry_"


def carried_weld_xml(scene, name):
    return "".join(
        f'<weld name="{CARRY_WELD}{k}" body1="{_root_body(name)}" body2="{_root_body(k)}" active="false"/>'
        for k in _carried_rows(scene, name)
    )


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
        for g in range(model.ngeom):  # fixed to the basket: no contacts of their own while carried (her fingers
            if model.geom_bodyid[g] == b2:  # curl over the rim into the hand-holes and must not push on them)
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

    def root_of(row):  # a row's free root body: <row> or <row>_<asset body>
        for k in range(1, model.nbody):
            n = model.body(k).name
            if (
                model.body_rootid[k] == k
                and (n == row or n.startswith(row + "_"))
                and model.body_jntnum[k]
                and model.jnt_type[model.body_jntadr[k]] == mujoco.mjtJoint.mjJNT_FREE
            ):
                return k
        return None

    bid = root_of(name)
    if bid is None:
        raise ValueError(f"S06: the carried object {name!r} is not a free body of this room")
    jnt = model.body_jntadr[bid]
    qa = model.jnt_qposadr[jnt]
    cur_p, cur_r = data.qpos[qa : qa + 3].copy(), R.from_quat(data.qpos[qa + 3 : qa + 7], scalar_first=True)
    delta = target_r * cur_r.inv()
    kids = _carried_rows(scene, name)
    for n in [name] + kids:
        b = root_of(n)
        if b is None:
            continue
        a, da = model.jnt_qposadr[model.body_jntadr[b]], model.jnt_dofadr[model.body_jntadr[b]]
        bp, br = data.qpos[a : a + 3].copy(), R.from_quat(data.qpos[a + 3 : a + 7], scalar_first=True)
        data.qpos[a : a + 3] = target_p + delta.apply(bp - cur_p)
        data.qpos[a + 3 : a + 7] = (delta * br).as_quat(scalar_first=True)
        data.qvel[da : da + 6] = 0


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
    from robocare.resident import household_poses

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
    """Start from the settled poses in data/room_state.json: every free joint of the room found there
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
        if (
            j >= 0 and model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE
        ):  # a spring column's settled sink, or a joint of a free object's
            nq = (
                4 if model.jnt_type[j] == mujoco.mjtJoint.mjJNT_BALL else 1
            )  # tree (lid, cord, jaw: settled with its object)
            if len(q) == nq:
                data.qpos[model.jnt_qposadr[j] : model.jnt_qposadr[j] + nq] = q
                data.qvel[model.jnt_dofadr[j] : model.jnt_dofadr[j] + (3 if nq == 4 else 1)] = 0.0
            continue
        if j < 0 or model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            continue
        a, da = model.jnt_qposadr[j], model.jnt_dofadr[j]
        data.qpos[a : a + 7] = q
        data.qvel[da : da + 6] = 0.0
        n += 1
    return n


def passive_trees_may_sleep(model):
    """The shared rule (robocare.physics.speed.passive_trees_may_sleep): passive-actuator trees (the door closer) may
    sleep, never a tree that a stiff or damped tendon joins to another tree. Kept under this name for S06 callers."""
    from robocare.physics import speed

    return speed.passive_trees_may_sleep(model)


def _compile(scene, humans, robot, robot_pose):
    """(model, data, driver): robot None (no robot) or a tool-layer robot name placed at robot_pose.
    Passive-actuator trees (the door closer) are allowed to sleep in every build (settle, stress, episodes)."""
    from robocare.physics.model import build as build_model

    if robot is None:
        model, data = build_model(scene, humans)
        passive_trees_may_sleep(model)
        return model, data, None
    from robocare.robots import tool_layer

    model, data, driver = tool_layer.build(scene, humans, robot, robot_pose)
    passive_trees_may_sleep(model)
    return model, data, driver


def build_room(
    robot=None, people=False, robot_pose=None, extra_rows=(), states=None, mother_only=False, placements=(), **opening
):
    """Compile the room of one opening: (model, data, scene). robot = (x, y, heading deg) adds the stand-in's two mocap blocks
    (robocare.harness.stand_in); a robot name (tool layer)
    is placed at robot_pose (scene['driver']). people=True places the baby and the carer of the opening (passive physical bodies;
    scene['people'] = who and where, scene['members'] = [(human, body, posture)], scene['advance'] = a step function that steps the
    physics and the bodies). extra_rows / states: a task set-up's rows and device states (room.build)."""
    import mujoco

    scene = room.build(extra_rows=extra_rows, states=states, **opening)
    objects.place(scene, placements)
    scene["opening_values"], scene["extra_rows"] = dict(opening), list(extra_rows)
    if robot is not None and not isinstance(robot, str):
        from robocare.harness.stand_in import mocap_xml

        scene["world"] += mocap_xml(robot[0], robot[1])
        robot = None
    if not people:
        model, data, scene["driver"] = _compile(scene, (), robot, robot_pose)
        room.apply_device_states(model, data, scene)
        scene["settled"] = apply_room_state(model, data, enabled=_op(opening)["roomstate"] == "settled")
        room.apply_device_states(
            model, data, scene, only=scene["task_states"]
        )  # the task's device states over the settled poses
        mujoco.mj_forward(model, data)
        return model, data, scene
    from robocare.resident import household, household_poses

    specs = people_for(room.options(opening))
    if mother_only:
        if specs[-1] != (BABY, "crib", "crib") or specs[0][0] != MOTHER:
            raise ValueError("Cannot remove a dependent member of a paired pose")
        specs = [row for row in specs if row[0] == MOTHER]
    hs = [
        household.make_member(role, prefix, opening=key) for (role, key, _), prefix in zip(specs, ("ma_", "mb_"))
    ]  # per-opening look
    grips = {
        household_poses.OPENINGS[key]["grip"].__repr__(): household_poses.OPENINGS[key]["grip"]
        for _, key, _ in specs
        if household_poses.OPENINGS[key].get("grip")
    }
    if grips:  # the held-baby grip (docs/household.md 4a): a breakable weld, made below
        prefixes = {h.role: h.prefix for h in hs}
        eq = "".join(household_poses.grip_xml(g, prefixes) for g in grips.values())
        for ob, row in CARRIED.items():  # a hand on a carried object: weld it to the room's own copy's root body
            eq = eq.replace(f'body2="{ob}_root"', f'body2="{_root_body(row)}"')
        scene["equality"] = scene.get("equality", "") + eq
    carried = [
        CARRIED[ob]
        for _, key, _ in specs
        for ob in (household_poses.OPENINGS[key].get("objects") or ())
        if ob in CARRIED
    ]
    for name in carried:
        scene["equality"] = scene.get("equality", "") + carried_weld_xml(scene, name)
    model, data, scene["driver"] = _compile(scene, hs, robot, robot_pose)
    room.apply_device_states(
        model, data, scene
    )  # the crib base at its opening height etc. before the people settle on them
    scene["settled"] = apply_room_state(model, data, enabled=_op(opening)["roomstate"] == "settled")
    room.apply_device_states(
        model, data, scene, only=scene["task_states"]
    )  # the task's device states over the settled poses
    ps = people_state(enabled=_op(opening)["people_sink"] == "on", specs=specs)
    for jn, q in (ps.get("columns") or {}).items():  # the columns under the people, pressed as they were settled
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j >= 0:
            data.qpos[model.jnt_qposadr[j]] = q
    if any(fk == "glider" for _, _, fk in specs):  # a seated carer: the glide lock is down
        from benchmark.objects.nursery import glider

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
                data.qpos[a : a + len(q)] = q
                d0 = model.jnt_dofadr[j]
                data.qvel[d0 : d0 + {0: 6, 1: 3}.get(int(model.jnt_type[j]), 1)] = 0.0
        if fk == "glider":
            from benchmark.objects.nursery import glider

            glider.set_state(model, data, "glider", locked=True)
    for rec, (role, key, fk) in zip(recs, specs):  # what a member carries (standing_basket: the room's own basket)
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
    scene["people"] = [
        dict(role=role, opening=key, frame=FRAMES[fk], prefix=h.prefix) for h, (role, key, fk) in zip(hs, specs)
    ]
    scene["bodies"] = bodies
    scene["members"] = [
        (
            h,
            b,
            (
                household_poses.OPENINGS[key]["posture"][list(household_poses.OPENINGS[key]["roles"]).index(role)]
                if isinstance(household_poses.OPENINGS[key]["posture"], tuple)
                else household_poses.OPENINGS[key]["posture"]
            ),
        )
        for h, b, (role, key, fk) in zip(hs, bodies, specs)
    ]
    scene["advance"] = household_poses._stepper(model, data, bodies)
    return model, data, scene


# ---------------------------------------------------------------------------------------------------------------- task episodes
from robocare.harness.backend import MujocoBackend, Registry

from . import pacifier, setups

NAMES = dict(
    objects=[],
    fixtures=list(setups.FIXTURES),
    frames=[],
    regions=[],
    levels={},
    places=list(ROBOT_PLACES),
    postures=["floor", "crib", "glider", "sleeping_crib"],
    scene_states=list(setups.SCENE_STATES),
    tool_profiles=["standard"],
    obs_prefixes=[],
)
setups.register_names(NAMES)


class S06Backend(MujocoBackend):
    def configure(self, setup):
        import mujoco

        from robocare.resident.household_poses import GRIP

        self.delivery = bool(setup.get("delivery"))
        self._grips = any(
            (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(GRIP)
            for e in range(self.model.neq)
        )

    def place_object(self, name, frame):
        if self.delivery and name == "pacifier" and frame in pacifier.FRAMES:
            if frame == "cart_slot":
                pacifier.stage(self.model, self.data, pacifier.OBJECT, pacifier.CART_POINT)
            # feeding_slot retains the original, slightly tilted pose beside the teether.
            return
        return super().place_object(name, frame)

    def mark_initial(self):
        super().mark_initial()
        if self.family_key:
            from robocare.harness.service import warm_g1

            warm_g1(self)

    def step(self):
        super().step()
        if self._grips:  # docs/household.md 4a: the held-baby grip after every physics step
            from robocare.resident.household_poses import grips_step

            grips_step(self.model, self.data)


def build(scene_state="sleeping_crib", persona=None, options=None):
    if scene_state not in setups.SCENE_STATES:
        raise ValueError(f"S06 has no scene state {scene_state!r}; known: {list(setups.SCENE_STATES)}")
    opt = dict(
        setup=setups.SCENE_STATES[scene_state],
        robot="tiago_dual",
        robot_pose=None,
        sleep=None,
        images=None,
        threads=1,
        depth_threads=1,
        render_device="auto",
        render_cache=None,
    )
    opt.update(scene_options(SCENE_ID, options))
    if opt["setup"] not in setups.SETUPS:
        raise ValueError(f"S06 has no setup {opt['setup']!r}")
    su = setups.SETUPS[opt["setup"]]
    if "time" in opt:
        su = dict(su, opening=dict(su["opening"], time=opt["time"]))
    from .family import cast

    key = opt.get("nursery_service")
    expected = cast(key, scene_state, opt["setup"], persona)
    from robocare.robots import clearance, tool_layer

    standin = opt["robot"] == "standin"
    if not standin and opt["robot"] not in tool_layer.LAYER_ROBOTS:
        raise ValueError(f"S06 has no robot {opt['robot']!r}")
    place_name, pose = (
        clearance.pose_option(opt["robot_pose"], ROBOT_PLACES, None)
        if opt["robot_pose"] is not None
        else (None, tuple(su["robot_pose"]))
    )
    model, data, scene = build_room(
        placements=opt.get("objects"),
        robot=pose if standin else opt["robot"],
        robot_pose=pose,
        people=True,
        mother_only=(expected == {MOTHER}),
        extra_rows=su["rows"],
        states=su["states"],
        **su["opening"],
    )
    if place_name is not None and not standin:  # a named place: the nearest clear pose within 0.30 m, or an error
        pose, _ = clearance.spawn_pose(scene["driver"], model, data, pose, name=place_name)
    if su.get("delivery"):
        import mujoco

        for body, xyz in pacifier.COMMON.items():
            pacifier.stage(model, data, body, xyz)
        mujoco.mj_forward(model, data)
    from robocare.behaviors import World
    from robocare.harness.stand_in import ScriptedRobot
    from robocare.resident.household import MemberPort

    from . import bindings

    specs, frames, fields = objects.connect(bindings, model, data, scene, dict(time=su["opening"]["time"]))
    sim = World(model, data, specs, frames, fields=fields)
    ports = []
    for (h, body, posture), who in zip(scene["members"], scene["people"]):
        name = "baby" if who["role"] == BABY else "mother"
        ports.append(MemberPort(name, model, data, h, body, posture))
    if expected and (len(ports) != len(expected) or {p.name for p in ports} != expected):
        raise ValueError("Incorrect nursery household")
    main = next(p for p in ports if p.name == (MOTHER if key else BABY))
    others = [p for p in ports if p is not main]
    reg = Registry(static=NAMES, places=dict(ROBOT_PLACES), regions={"crib_inside": dict(setups.CRIB_INSIDE)})
    backend = S06Backend(
        SCENE_ID,
        model,
        data,
        sim,
        main,
        reg,
        object_names=scene["info"],
        fixed_names=setups.FIXTURES,
        instance_bodies=scene.get("instance_bodies"),
        human_prefix=main.prefix,
        members=others,
    )
    backend.family_key = key
    backend.cargo = {host: (host, *_carried_rows(scene, host)) for host in ("laundry_hamper", "care_cart")}
    backend.attach_robot(
        ScriptedRobot(backend) if standin else tool_layer.LineupLayer(scene["driver"], backend=backend)
    )
    backend.configure(su)
    backend.depth_threads = int(opt["depth_threads"])
    if key == "S06-02":
        # Follow the real shade. The original world coordinates are for zero arm yaw.
        (spot,) = (light for light in scene["look"]["lights"] if light["name"] == "changing_sconce")
        spot.update(parent="changing_sconce_arm", pos=(0.33, 0.0, -0.08))
    backend.scene_look = scene["look"]
    backend.light_time = su["opening"]["time"]
    backend.lamps_follow_look()  # the rockers start on the side that lights each lamp as the look starts it
    images = opt["images"] or "mujoco"
    if images == "lumen":
        from robocare.harness.observe import scene_images
        from robocare.resident.render_look import for_scene

        backend.scene_look = for_scene(backend.scene_look, [h for h, _, _ in scene["members"]], opt)
        backend.images = scene_images(images, time=su["opening"]["time"])
    elif images == "mujoco_proxy":
        from robocare.harness.observe import MujocoProxyImages

        backend.images = MujocoProxyImages()
    elif images != "mujoco":
        raise ValueError(f"Unknown image backend {images!r}")
    sleep = not standin if opt["sleep"] is None else bool(opt["sleep"])
    if sleep:
        backend.enable_sleep(threads=int(opt["threads"]))
    backend.info = dict(
        scene=SCENE_ID,
        state=scene_state,
        setup=opt["setup"],
        robot=opt["robot"],
        standin_robot=standin,
        sleep=sleep,
        threads=int(opt["threads"]) if sleep else 0,
        images=images,
        n_body=int(model.nbody),
        n_geom=int(model.ngeom),
        people=scene["people"],
    )
    return backend
