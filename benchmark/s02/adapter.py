"""S02 (kitchen and dining) for the benchmark framework: name tables, the registry of frames, regions, places and cameras, and
build().

Openings (data/openings.json): "empty" has no person; the "old_person_*" openings put the old person (the S01 resident, S01's body and published
contact shapes) in S01's wheelchair at one of his places P1-P6 with a published household posture (docs/household.md): the
wheelchair rows of the layout, its brakes locked (benchmark.s01.room.set_wheelchair "parked"), resident_in_home.apply_old_person_opening, then
his dynamic body (resident_in_home.old_person_body) stepped after every physics step through the resident port (person.Resident). Wheelchair v2:
the published record without its stale chair entries (CHAIR_STALE), then data/room_state.json (people) (as the home build seats him).

Robot (options["robot"]):
  "standin" (default)                  two mocap boxes (tests only)
  g1 / stretch3 / tiago_dual / rby1a   the four robots through the one robot tool (robots/tool_layer.py)
"""
import os
from copy import deepcopy

import mujoco
import numpy as np

from benchmark.common import wheel_rolling
from roboaide.behaviors import World
from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot
from roboaide.physics import model as physics

from . import bindings, room
from .devices import breakfast

SCENE_ID = "s02"
LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")
SCENE_STATES = list(room.openings())
DEFAULT_OPTIONS = dict(massing=False)

# places the stand-in robot can go to (x, y, heading deg) in the room's local frame
ROBOT_PLACES = {"entry": (4.55, 1.30, 180.0), "work_aisle": (1.20, 1.60, 90.0), "dining": (3.00, 3.25, -20.0)}   # room 5.0 x 4.0;
#   dining = the W approach zone, facing the table (layout.ROBOT_ZONES)

NAMES = dict(objects=list(breakfast.BREAKFAST_ITEMS), fixtures=["s02_shell"], frames=[], regions=[], levels={}, places=sorted(ROBOT_PLACES),
             postures=["floor", *[s for s in SCENE_STATES if s != "empty"]], scene_states=SCENE_STATES, tool_profiles=[ScriptedRobot.PROFILE, "camera_skills", "standard", "oracle"],
             obs_prefixes=["@s02.", "@liquid.", "water_cup.", "fridge."])


class KitchenBackend(MujocoBackend):
    _grips = None                               # household_poses.grips_step when the scene has grip welds, else False
    """The S02 backend: clear-breakfast's evidence and impact history when the breakfast items are in the scene."""
    breakfast = None
    evidence = None

    def mark_initial(self):
        super().mark_initial()
        if self.breakfast is not None:
            self.breakfast.begin()

    def step(self):
        h = self.breakfast
        if h is None or not h.state:
            super().step()
        else:
            incoming = h.incoming()
            super().step()
            h.impacts(incoming)
        if self._grips is None:                 # docs/household.md 4a: grips_step after every physics step in scenes with people openings
            from roboaide.resident import household_poses as HO
            self._grips = HO.grips_step if any((mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(HO.GRIP)
                                               for e in range(self.model.neq)) else False
        if self._grips:
            self._grips(self.model, self.data)

    def capture(self):
        state = super().capture()
        if self.breakfast is not None:
            state["breakfast"] = deepcopy(self.breakfast.state)
        return state

    def restore(self, state):
        super().restore(state)
        if self.breakfast is not None:
            self.breakfast.state = deepcopy(state.get("breakfast", {}))

    def obs_keys(self):
        extra = set(breakfast.OBSERVATIONS) if self.evidence is not None else set()
        return sorted(set(super().obs_keys()) | extra)

    def obs(self, key):
        if self.evidence is not None and key in breakfast.OBSERVATIONS:
            name = key.removeprefix("@s02.")
            for suffix in ("_in_sink", "_in_food_box"):
                name = name.removesuffix(suffix)
            return self.evidence.read(name)
        return super().obs(key)


class NoResident:
    """The skeleton opening has no person in it."""
    body_contact = False
    human = None
    eyes_closed = False

    def after_physics(self):
        pass

    def set_robot_geoms(self, ids):
        pass

    def contact_parts(self):
        return {}

    def frame(self, name):
        return None

    def state(self):
        return dict(opening=None, posture=None, hands=[], shoulders={}, arm_len={}, pos=None, head=None, moved_m=0.0, tilt_deg=0.0)

    def proximity(self):
        return dict(min_dist=None, closing=0.0, part=None)


def registry(cameras):
    r = Registry()
    r.places = dict(ROBOT_PLACES)
    r.cameras = {n: dict(pos=c["pos"], look_at=c["look_at"], fovy=c["fovy"], desc=c.get("desc", ""), mj_camera=n, shift_y=c.get("shift_y", 0.0))
                 for n, c in cameras.items()}
    r.labels = {}
    r.static = NAMES
    return r


# wheelchair v2: entries of an older chair record that are NOT applied: the brake, its new
# shoe arm and roller, the pad (now its spring compression), the chair's internals and the cushion. set_wheelchair("parked") locks the
# brakes (lever, shoe arm, pad at WC_LOCK, in qpos0) and the cushion stays at its layout pose, centred on the seat rails.
CHAIR_STALE = ("wheelchair_brake_", "wheelchair_shoe_", "wheelchair_shoearm_", "wheelchair_roller_", "wheelchair_fold",
               "wheelchair_brace_", "wheelchair_sling_", "wheelchair_back_", "wheelchair_cushion")
PEOPLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "room_state.json")      # its "people"




ROBOT_CLEAR_M = 0.10      # a lineup robot starts at least this far from people, furniture, things and the wheelchair (the floor slab aside)


def robot_clearance(model, data, cutoff=ROBOT_CLEAR_M + 0.02, floors=("s02_shell_floor",)):
    """(distance m, robot body, other body) of the closest pair between the robot's colliding geoms and anything else that collides,
    the floor slab aside; cutoff when nothing is nearer. The robot geoms' margin is raised to cutoff for one collision pass (restored)."""
    import mujoco
    rg = np.array([model.body(int(model.geom_bodyid[g])).name.startswith("robot/") for g in range(model.ngeom)])
    fl = np.array([model.geom(g).name in floors for g in range(model.ngeom)])
    keep = model.geom_margin.copy()
    model.geom_margin[rg] = np.maximum(model.geom_margin[rg], cutoff)
    try:
        mujoco.mj_forward(model, data)
        best = (cutoff, "", "")
        for i in range(data.ncon):
            c = data.contact[i]
            g1, g2 = int(c.geom[0]), int(c.geom[1])
            if rg[g1] == rg[g2] or fl[g1] or fl[g2]:
                continue
            dist = float(mujoco.mj_geomDistance(model, data, g1, g2, cutoff, None))
            if dist < best[0]:
                r, o = (g1, g2) if rg[g1] else (g2, g1)
                best = (dist, model.body(int(model.geom_bodyid[r])).name, model.body(int(model.geom_bodyid[o])).name)
    finally:
        model.geom_margin[:] = keep
        mujoco.mj_forward(model, data)
    return best


def free_robot_pose(rob, model, data, pose, step=0.05, reach=2.0):
    """The nearest start pose to `pose` (same heading) where the robot is ROBOT_CLEAR_M clear of everything (robot_clearance): the pose
    itself, then the named places, then rings of `step` around it inside the room. Places the robot there; returns (pose, clearance)."""
    import math

    import mujoco
    W, D = room.geometry()["size"]
    cands = [tuple(pose)] + sorted((tuple(p[:2]) + (pose[2],) for p in ROBOT_PLACES.values()),
                                   key=lambda p: math.hypot(p[0] - pose[0], p[1] - pose[1]))
    n = int(round(reach / step))
    ring = sorted(((i * step, j * step) for i in range(-n, n + 1) for j in range(-n, n + 1) if (i or j)), key=lambda v: math.hypot(*v))
    cands += [(pose[0] + dx, pose[1] + dy, pose[2]) for dx, dy in ring
              if 0.25 <= pose[0] + dx <= W - 0.25 and 0.25 <= pose[1] + dy <= D - 0.25]
    q0, v0 = data.qpos.copy(), data.qvel.copy()
    for p in cands:
        data.qpos[:], data.qvel[:] = q0, v0
        rob.place(p[0], p[1], math.radians(p[2]))
        mujoco.mj_forward(model, data)
        c = robot_clearance(model, data)
        if c[0] >= ROBOT_CLEAR_M:
            return tuple(round(float(x), 4) for x in p), c
    raise RuntimeError(f"no start pose within {reach} m of {pose} is {ROBOT_CLEAR_M} m clear for robot {rob.name}")


def people_snapshot(state):
    """The opening's settled people snapshot (data/room_state.json (people): {"person": {p_*: q}, "wheelchair": {wheelchair_*: q}}) or {}."""
    import json
    if not os.path.exists(PEOPLE_FILE):
        return {}
    with open(PEOPLE_FILE, encoding="utf-8") as f:
        return ((json.load(f).get("people") or {}).get("openings") or {}).get(state) or {}


def apply_people(model, data, snap):
    """Write a people snapshot (free joints in the room frame) into data.qpos; the wheelchair roller is never forced. Returns the count."""
    import mujoco
    n = 0
    for part in ("wheelchair", "person"):
        for jn, q in (snap.get(part) or {}).items():
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
            if j < 0 or jn.startswith("wheelchair_roller_"):
                continue
            a = model.jnt_qposadr[j]
            data.qpos[a:a + len(q)] = q
            n += 1
    return n


def _seat_old_person(model, data, h, spec, state=None, snapshot=True):
    """Brakes locked, the old person posed in his wheelchair from the published opening (without its stale chair entries, CHAIR_STALE), then
    the opening's settled people snapshot when there is one (as HOME's people.py does), his dynamic body; returns the resident port."""
    import mujoco

    from benchmark.s01 import room as s01
    from roboaide.resident import resident_in_home
    from roboaide.resident.person import Resident
    h.bind(model, data)
    s01.set_wheelchair(model, data, "parked")             # before the opening: it moves the brake levers' reference
    rec = dict(resident_in_home.load_openings()[spec["opening"]])
    rec["support_qpos"] = {k: v for k, v in rec["support_qpos"].items() if not k.startswith(CHAIR_STALE)}
    resident_in_home.apply_old_person_opening(h, spec["opening"], rec=rec)
    if snapshot and state is not None:
        apply_people(model, data, people_snapshot(state))
    mujoco.mj_forward(model, data)
    body = resident_in_home.old_person_body(model, data, h)
    return Resident(model, data, h, body, "wheelchair")


def build(scene_state="empty", persona=None, options=None):
    """Build an S02 opening. options: robot, robot_pose, massing (planning blocks), gate (design-gate block-out), images ("mujoco" / "blender"), sleep, threads,
    time (day / evening / night, for the look), lights (None: time-of-day presets; "all_on" / "one_on:<light>": task lighting)."""
    opt = dict(robot="standin", robot_pose=None, massing=False, gate=False, images="mujoco", sleep=None, threads=1, time="day", settled=True, lights=None,
               people_snapshot=True)
    opt.update(options or {})
    if scene_state not in SCENE_STATES:
        raise ValueError(f"no S02 opening {scene_state!r}; available: {SCENE_STATES}")
    if opt["robot"] != "standin" and opt["robot"] not in LINEUP_ROBOTS:
        raise KeyError(f"no robot {opt['robot']!r}; available: standin, {', '.join(LINEUP_ROBOTS)}")
    scene = room.build(opening=scene_state, massing=bool(opt["massing"]), time=opt["time"], gate=bool(opt["gate"]),
                       lights=opt["lights"])
    pose = tuple(opt["robot_pose"] or ROBOT_PLACES["entry"])
    rob = None
    spec = room.openings()[scene_state]
    humans = []
    if spec.get("person") == "old_person":
        from roboaide.resident import resident_in_home
        h = resident_in_home.make_old_person("p_")
        scene["equality"] += resident_in_home.weld_xml(h)
        humans = [h]
    if opt["robot"] == "standin":
        x, y, _ = pose
        from roboaide.harness.stand_in import mocap_xml
        scene["world"] += mocap_xml(x, y)
        model, data = physics.build(scene, humans)
    else:
        import math

        import mujoco

        from roboaide.robots import tool_layer
        model, data, rob = tool_layer.build(scene, humans, opt["robot"], pose)
        rob.place(pose[0], pose[1], math.radians(pose[2]))
        mujoco.mj_forward(rob.m, rob.d)
    if humans:
        wheel_rolling(model, ("s02_shell_floor",))
    n_settled = room.apply_settled(model, data) if opt["settled"] else (0, 0)
    if opt["settled"] and scene_state != "empty":       # the opening's own settled poses (its own rows, and the room around the person)
        n_open = room.apply_settled(model, data, key=scene_state)
        n_settled = (n_settled[0] + n_open[0], n_settled[1] + n_open[1])
    resident = NoResident()
    if humans:
        resident = _seat_old_person(model, data, humans[0], spec, state=scene_state, snapshot=bool(opt["settled"] and opt["people_snapshot"]))
    robot_clear = None
    if rob is not None and opt["robot_pose"] is None:   # the default place: moved to the nearest free one (the old person sits at P4/P5
        pose, robot_clear = free_robot_pose(rob, model, data, pose)     # in the slider / entry openings, 0.14 m into "entry")
    b_rows, frames, fields = bindings.make(model, data, lights=[L["name"] for L in scene["scene"].lights],
                                           wiring=(scene.get("shell") or {}).get("wiring"))
    bf_rows, bf_frames = breakfast.rows(model)
    b_rows, frames = b_rows + bf_rows, {**frames, **bf_frames}
    sim = World(model, data, b_rows, frames=frames, fields=fields)
    b = KitchenBackend(SCENE_ID, model, data, sim, resident, registry(scene["cameras"]), object_names=list(scene["info"]),
                       fixed_names=list(scene["fixtures"]))
    if rob is None:
        b.attach_robot(ScriptedRobot(b))
    else:
        from roboaide.robots.tool_layer import LineupLayer
        b.attach_robot(LineupLayer(rob, backend=b))
    b.scene_look = scene["look"]
    if scene_state == "breakfast":                      # clear-breakfast: evidence of the @s02. observations, drop history
        b.evidence = breakfast.Evidence(b)
        b.breakfast = breakfast.History(b)
    if opt["images"] == "blender":
        from roboaide.harness.observe import BlenderImages
        b.images = BlenderImages(time=opt["time"])
    elif opt["images"] != "mujoco":
        raise ValueError(f"unknown image backend {opt['images']!r}")
    sleep = opt["sleep"] if opt["sleep"] is not None else rob is not None
    if sleep:
        b.enable_sleep(5e-3, threads=int(opt["threads"]))
    b.info = dict(scene=SCENE_ID, state=scene_state, robot=opt["robot"], standin_robot=rob is None, sleep=bool(sleep), images=opt["images"],
                  robot_pose=list(pose), robot_clear=(None if robot_clear is None else [round(robot_clear[0], 4), *robot_clear[1:]]),
                  n_body=int(model.nbody), n_geom=int(model.ngeom), instances=len(scene["info"]), massing=bool(opt["massing"]),
                  person=spec.get("person"), opening=spec.get("opening"), settled=list(n_settled))
    return b
