"""S02 (kitchen and dining) for the benchmark framework: name tables, the registry of frames, regions, places and cameras, and
build().

Openings (data/openings.json): "empty" has no person; the "old_person_*" openings put the old person (the S01 resident, S01's body and published
contact shapes) in S01's wheelchair at one of his places P1-P6 with a published household posture (docs/household.md): the
wheelchair rows of the layout, its brakes locked (benchmark.shared.care.set_wheelchair "parked"), resident_in_home.apply_old_person_opening, then
his dynamic body (resident_in_home.old_person_body) stepped after every physics step through the resident port (person.Resident). Wheelchair v2:
the published record without its stale chair entries (CHAIR_STALE), then data/room_state.json (people) (as the home build seats him).

Robot (options["robot"]):
  "standin" (default)                  two mocap boxes (tests only)
  g1 / stretch3 / tiago_dual / rby1a   the four robots through the one robot tool (robots/tool_layer.py)
"""

import os

import mujoco

from benchmark import objects
from benchmark.common import wheel_rolling
from benchmark.composition import KITCHEN_STACK
from benchmark.scene import LINEUP_ROBOTS, scene_options
from robocare.behaviors import World
from robocare.harness.backend import MujocoBackend, Registry
from robocare.harness.stand_in import ScriptedRobot
from robocare.physics import model as physics
from robocare.resident.person import Resident

from . import bindings, room

SCENE_ID = "s02"
SCENE_STATES = list(room.openings())
DEFAULT_OPTIONS = dict(massing=False)

# places the stand-in robot can go to (x, y, heading deg) in the room's local frame
ROBOT_PLACES = {
    "entry": (4.55, 1.30, 180.0),
    "entry_north": (4.65, 1.65, 180.0),
    "entry_south": (4.45, 1.00, 180.0),
    "work_aisle": (1.20, 1.60, 90.0),
    "dining": (3.00, 3.25, -20.0),
    "sink_aisle": (1.25, 2.72, 90.0),
    "sink_to_pantry": (1.21, 2.46, -98.0),
    "dishwasher_side": (1.20, 2.10, 108.0),
    "prep_side": (1.21, 2.30, 0.0),
    "tea_side": (3.75, 1.12, 83.0),
    "cart_side": (2.96, 1.03, 90.0),
    "fridge_side": (2.24, 1.26, -90.0),
    "chair_side": (4.54, 1.53, 125.0),
}
# the default start per opening: "entry", except where the old person sits in it (the wheelchair is 0.14 m into "entry" in the
# slider and entry openings; no pose within 0.30 m of it is clear there for every robot)
DEFAULT_PLACE = {"old_person_entry": "entry_north", "old_person_slider": "entry_south"}


def opening_objects(state, options):
    """Movable layout instances in this opening, without the disabled twins of sealed jar lids."""
    from robocare.behaviors.library.jar_and_egg_tools import JARS

    twins = {name + "_cap" for name in JARS}
    rows = room.layout(opening=state, massing=bool(options.get("massing")), gate=bool(options.get("gate")))
    return [
        row.get("name") or row["object"]
        for row in rows
        if "object" in row and not row.get("fixed") and not row.get("attach") and row.get("name") not in twins
    ]


NAMES = dict(
    objects=sorted({name for state in SCENE_STATES for name in opening_objects(state, {})}),
    fixtures=["s02_shell"],
    frames=[],
    regions=[],
    levels={},
    places=sorted(ROBOT_PLACES),
    postures=["floor", *[s for s in SCENE_STATES if s != "empty"]],
    scene_states=SCENE_STATES,
    tool_profiles=[ScriptedRobot.PROFILE, "camera_skills", "standard", "oracle"],
    obs_prefixes=["@liquid.", "water_cup.", "fridge."],
)


class KitchenBackend(MujocoBackend):
    _grips = None  # household_poses.grips_step when the scene has grip welds, else False

    def step(self):
        super().step()
        if (
            self._grips is None
        ):  # docs/household.md 4a: grips_step after every physics step in scenes with people openings
            from robocare.resident import household_poses

            self._grips = (
                household_poses.grips_step
                if any(
                    (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_EQUALITY, e) or "").startswith(
                        household_poses.GRIP
                    )
                    for e in range(self.model.neq)
                )
                else False
            )
        if self._grips:
            self._grips(self.model, self.data)


class NoResident:
    """The skeleton opening has no person in it."""

    human = None
    eyes_closed = False

    def after_physics(self):
        pass

    def frame(self, name):
        return None

    def state(self):
        return dict(opening=None, posture=None, hands=[], shoulders={}, pos=None, head=None)


def spawn_floors(model, data):
    """The geoms a robot start may touch (robocare.robots.clearance.spawn_pose): the floor slab."""
    return ("s02_shell_floor",)


def registry(cameras):
    r = Registry()
    r.places = dict(ROBOT_PLACES)
    r.cameras = {
        n: dict(
            pos=c["pos"],
            look_at=c["look_at"],
            fovy=c["fovy"],
            desc=c.get("desc", ""),
            mj_camera=n,
            shift_y=c.get("shift_y", 0.0),
        )
        for n, c in cameras.items()
    }
    r.labels = {}
    r.static = NAMES
    return r


# The current wheelchair: entries of an older chair record that are NOT applied: the brake, its new
# shoe arm and roller, the pad (now its spring compression), the chair's internals and the cushion. set_wheelchair("parked") locks the
# brakes (lever, shoe arm, pad at WC_LOCK, in qpos0) and the cushion stays at its layout pose, centred on the seat rails.
CHAIR_STALE = (
    "wheelchair_brake_",
    "wheelchair_shoe_",
    "wheelchair_shoearm_",
    "wheelchair_roller_",
    "wheelchair_fold",
    "wheelchair_brace_",
    "wheelchair_sling_",
    "wheelchair_back_",
    "wheelchair_cushion",
)
PEOPLE_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "room_state.json")  # its "people"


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
            data.qpos[a : a + len(q)] = q
            n += 1
    return n


def _seat_old_person(model, data, h, spec, state=None, snapshot=True):
    """Brakes locked, the old person posed in his wheelchair from the published opening (without its stale chair entries, CHAIR_STALE), then
    the opening's settled people snapshot when there is one (as HOME's people.py does), his dynamic body; returns the resident port."""
    import mujoco

    from benchmark.shared import care
    from robocare.resident import resident_in_home

    h.bind(model, data)
    care.set_wheelchair(model, data, "parked")  # before the opening: it moves the brake levers' reference
    rec = dict(resident_in_home.load_openings()[spec["opening"]])
    rec["support_qpos"] = {k: v for k, v in rec["support_qpos"].items() if not k.startswith(CHAIR_STALE)}
    resident_in_home.apply_old_person_opening(h, spec["opening"], rec=rec)
    if snapshot and state is not None:
        apply_people(model, data, people_snapshot(state))
    mujoco.mj_forward(model, data)
    body = resident_in_home.old_person_body(model, data, h)
    return Resident(model, data, h, body, "wheelchair")


TIME_OPTION = (
    "time"  # the scene option of the look's time of day (runner.clock_time_options fills it from the task's clock)
)


def build(scene_state="empty", persona=None, options=None):
    """Build an S02 opening. options: robot, robot_pose, massing (planning blocks), gate (design-gate block-out), images ("mujoco" / "lumen" / diagnostic "mujoco_proxy"), sleep, threads,
    render_device ("auto" for Vulkan), time (day / evening / night, for the look), lights (None: time-of-day presets; "all_on" / "one_on:<light>": task lighting)."""
    opt = dict(
        robot="standin",
        robot_pose=None,
        massing=False,
        gate=False,
        images="mujoco",
        sleep=None,
        threads=1,
        time="day",
        settled=True,
        lights=None,
        people_snapshot=True,
    )
    opt.update(scene_options(SCENE_ID, options))
    if scene_state not in SCENE_STATES:
        raise ValueError(f"no S02 opening {scene_state!r}; available: {SCENE_STATES}")
    if opt["robot"] != "standin" and opt["robot"] not in LINEUP_ROBOTS:
        raise KeyError(f"no robot {opt['robot']!r}; available: standin, {', '.join(LINEUP_ROBOTS)}")
    scene = room.build(
        opening=scene_state,
        massing=bool(opt["massing"]),
        time=opt["time"],
        gate=bool(opt["gate"]),
        lights=opt["lights"],
    )
    objects.place(scene, opt.get("objects"))
    from robocare.robots import clearance

    place_name, pose = clearance.pose_option(opt["robot_pose"], ROBOT_PLACES, DEFAULT_PLACE.get(scene_state, "entry"))
    rob = None
    spec = room.openings()[scene_state]
    humans = []
    if spec.get("person") == "old_person":
        from robocare.resident import resident_in_home

        h = resident_in_home.make_old_person("p_")
        scene["equality"] += resident_in_home.weld_xml(h)
        humans = [h]
    if opt["robot"] == "standin":
        x, y, _ = pose
        from robocare.harness.stand_in import mocap_xml

        scene["world"] += mocap_xml(x, y)
        model, data = physics.build(scene, humans)
    else:
        import math

        from robocare.robots import tool_layer

        model, data, rob = tool_layer.build(scene, humans, opt["robot"], pose)
        rob.place(pose[0], pose[1], math.radians(pose[2]))
        mujoco.mj_forward(rob.m, rob.d)
    if humans:
        wheel_rolling(model, ("s02_shell_floor",))
    for name in KITCHEN_STACK:
        data.joint(name).qpos[0] = model.joint(name).range[1]
    mujoco.mj_forward(model, data)
    n_settled = room.apply_settled(model, data) if opt["settled"] else (0, 0)
    if (
        opt["settled"] and scene_state != "empty"
    ):  # the opening's own settled poses (its own rows, and the room around the person)
        n_open = room.apply_settled(model, data, key=scene_state)
        n_settled = (n_settled[0] + n_open[0], n_settled[1] + n_open[1])
    resident = NoResident()
    if humans:
        resident = _seat_old_person(
            model, data, humans[0], spec, state=scene_state, snapshot=bool(opt["settled"] and opt["people_snapshot"])
        )
    robot_clear = None
    if (
        rob is not None and place_name is not None
    ):  # the default or a named place: the nearest clear pose within 0.30 m, or an error
        pose, robot_clear = clearance.spawn_pose(rob, model, data, pose, spawn_floors(model, data), place_name)
    b_rows, frames, fields = objects.connect(
        bindings,
        model,
        data,
        scene,
        dict(
            light_names=[light["name"] for light in scene["scene"].lights],
            wiring=(scene.get("shell") or {}).get("wiring"),
        ),
    )
    sim = World(model, data, b_rows, frames=frames, fields=fields)
    b = KitchenBackend(
        SCENE_ID,
        model,
        data,
        sim,
        resident,
        registry(scene["cameras"]),
        object_names=list(scene["info"]),
        instance_bodies=scene.get("instance_bodies"),
        fixed_names=list(scene["fixtures"]),
    )
    if rob is None:
        b.attach_robot(ScriptedRobot(b))
    else:
        from robocare.robots.tool_layer import LineupLayer

        b.attach_robot(LineupLayer(rob, backend=b))
    if "depth_threads" in opt:
        b.depth_threads = int(opt["depth_threads"])
    b.scene_look = scene["look"]
    b.light_time = opt["time"]
    b.lamps_follow_look()  # the rockers start on the side that lights each lamp as the look starts it
    if opt["images"] == "lumen":
        from robocare.harness.observe import scene_images
        from robocare.resident.render_look import for_scene

        b.scene_look = for_scene(b.scene_look, humans, opt)
        b.images = scene_images(opt["images"], time=opt["time"])
    elif opt["images"] == "mujoco_proxy":
        from robocare.harness.observe import MujocoProxyImages

        b.images = MujocoProxyImages()
    elif opt["images"] != "mujoco":
        raise ValueError(f"unknown image backend {opt['images']!r}")
    sleep = opt["sleep"] if opt["sleep"] is not None else rob is not None
    if sleep:
        b.enable_sleep(threads=int(opt["threads"]))
    b.info = dict(
        scene=SCENE_ID,
        state=scene_state,
        robot=opt["robot"],
        standin_robot=rob is None,
        sleep=bool(sleep),
        images=opt["images"],
        threads=int(opt["threads"]) if sleep else 0,
        robot_pose=list(pose),
        robot_clear=(None if robot_clear is None else [round(robot_clear[0], 4), *robot_clear[1:]]),
        n_body=int(model.nbody),
        n_geom=int(model.ngeom),
        instances=len(scene["info"]),
        massing=bool(opt["massing"]),
        person=spec.get("person"),
        opening=spec.get("opening"),
        settled=list(n_settled),
    )
    return b
