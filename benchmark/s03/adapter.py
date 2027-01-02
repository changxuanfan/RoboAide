"""S03 (living room, foyer, balcony, entry porch) for the benchmark framework: name tables, frames, regions, cameras, build().

Registered automatically (src/robocare/harness/task.py discovers benchmark/<name>/adapter.py). The room is benchmark/s03/room.py.

The room loads with the stand-in robot or one of the four robots; the household is optional (`resident`: "none", or people specs
of docs/household.md; see build()).
"""

import json

import mujoco

from benchmark import objects
from benchmark.objects.lounge import flexcloth, parcel
from benchmark.scene import LINEUP_ROBOTS, scene_options
from robocare.harness.backend import MujocoBackend, Registry, container_regions
from robocare.harness.stand_in import ScriptedRobot

from . import room

SCENE_ID = "s03"
SCENE_STATES = list(room.OPTIONS["state"])
POSTURES = ["floor"] + list(SCENE_STATES)  # "empty": openings without a person (e.g. tap-left-running)
OBJECTS = []  # filled from the layout's object rows at import (names the tasks may use)
FIXTURES = []
# robot parking places (local frame: x, y, heading deg)
ROBOT_PLACES = {
    "living_centre": (2.0, 1.4, 90.0),
    "foyer": (6.2, 0.9, 180.0),
    "balcony_door": (1.55, 2.9, 90.0),
    "s01_door": (1.6, 0.6, -90.0),
    "media_wall": (2.95, 1.2, -90.0),
    "reading_corner": (1.3, 2.7, 180.0),
}


def spawn_floors(model, data):
    """The geoms a robot start may touch (robocare.robots.clearance.spawn_pose): floors, rugs and mats."""
    from robocare.robots import clearance

    return clearance.floor_geoms(model, data)


# joints with named levels (degrees for hinges, metres for slides) that task files may set by name
LEVELS = {
    "utility_basin_lever": {"closed": 0.0, "half": 45.0, "open": 90.0},
    "insect_screen_slide": {"parked": 0.0, "drawn": 1.45},
    "shell_balcony_slider_door": {"closed": 0.0, "open": 1.2},
    **{f"curio_{d}": {"closed": 0.0, "open": 90.0} for d in ("door_l", "door_r", "glass_l", "glass_r")},
}
NAMES = dict(
    objects=OBJECTS,
    fixtures=FIXTURES,
    frames=[],
    regions=[
        "floor/turning_circle_s01",
        "floor/turning_circle_foyer",
        "floor/living",
        "floor/foyer",
        "floor/balcony",
        "floor/porch",
        "indoors/living",
    ],
    levels={k: sorted(v) for k, v in LEVELS.items()},
    places=sorted(ROBOT_PLACES),
    postures=POSTURES,
    scene_states=SCENE_STATES,
    tool_profiles=[ScriptedRobot.PROFILE, "camera_skills", "standard", "oracle"],
    obs_prefixes=[
        "utility_tap.",
        "insect_screen.",
        "crank_rack.",
        "tv.",
        "intercom.",
        "front_door",
        "balcony_slider",
        "media_unit_",
        "bookshelf_",
        "coffee_table_",
    ],
)


def _layout_names():
    with open(room.LAYOUT, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    for r in rows:
        if "object" in r:
            (FIXTURES if r.get("fixed", True) else OBJECTS).append(r.get("name", r["object"]))


_layout_names()


def _residents(options):
    spec = options.get("resident")
    return [] if spec in ("none", None) else ([spec] if isinstance(spec, str) else list(spec))


def opening_objects(state, options):
    from . import people

    specs = _residents(options)
    fixed = {r["instance"] for r in room.soft_items()}
    drop = people.cleared(specs) | fixed
    rows = room.layout(state=state, raining=bool(options.get("raining")), time=options.get("time", "day"))
    return [
        row.get("name", row["object"])
        for row in rows + people.extra_rows(specs)
        if "object" in row and not row.get("fixed", True) and row.get("name") not in drop
    ]


def _containers():
    with open(room.LAYOUT, encoding="utf-8") as f:
        return container_regions(json.load(f)["rows"])


CONTAINERS = _containers()
NAMES["regions"] += sorted(CONTAINERS)


class NoResident:
    """Port for openings without a resident: the framework's resident interface with nobody in the room."""

    def __init__(self):
        self.s = dict(posture="absent")

    def state(self):
        far = [100.0, 100.0, 0.0]
        return dict(posture="absent", hands=["L", "R"], pos=far, shoulders={"L": far, "R": far}, head=far)

    def after_physics(self):
        pass

    def capture_state(self):
        return dict(self.s)

    def restore_state(self, st):
        self.s = dict(st)


class S03Backend(MujocoBackend):
    parcel_service = False

    def apply_initial(self, init, realized, C, before_settle=None):
        if self.parcel_service:
            parcel.prepare(self.data, realized["episode"])
        super().apply_initial(init, realized, C, before_settle=before_settle)


def _circle(c, d):
    lx, ly = room.local(c)
    r = d / 2
    return dict(lo=[lx - r, ly - r, 0.0], hi=[lx + r, ly + r, 0.3])


def registry(model, data):
    r = Registry()
    H = room.home()
    tc = {t["note"]: t for t in H["turning_circles"]}
    r.regions = {
        "floor/turning_circle_s01": _circle(tc["outside the S01 door"]["at"], tc["outside the S01 door"]["d_m"]),
        "floor/turning_circle_foyer": _circle(tc["foyer"]["at"], tc["foyer"]["d_m"]),
    }
    for zone, key in (("living", "living"), ("foyer", "foyer")):
        lo, hi = H["rooms"]["s03"]["zones"][key]
        r.regions[f"floor/{zone}"] = dict(lo=[*room.local(lo), 0.0], hi=[*room.local(hi), 0.3])
    for zone in ("balcony", "porch"):
        lo, hi = H["rooms"][zone]["interior"]
        r.regions[f"floor/{zone}"] = dict(lo=[*room.local(lo), 0.0], hi=[*room.local(hi), 0.3])
    lo, hi = H["rooms"]["s03"]["zones"][
        "living"
    ]  # the whole living room, floor to ceiling (laundry brought in may hang or lie anywhere)
    r.regions["indoors/living"] = dict(lo=[*room.local(lo), 0.0], hi=[*room.local(hi), 2.7])
    r.regions.update(
        {k: v for k, v in CONTAINERS.items() if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, v["body"]) >= 0}
    )
    r.places = dict(ROBOT_PLACES)
    r.levels = {j: dict(v) for j, v in LEVELS.items() if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) >= 0}
    r.cameras = {
        k: dict(pos=v["pos"], look_at=v["look_at"], fovy=v["fovy"], desc=f"{v['purpose']} camera")
        for k, v in room._cameras().items()
    }
    r.static = NAMES
    return r


TIME_OPTION = (
    "time"  # the scene option of the look's time of day (runner.clock_time_options fills it from the task's clock)
)


def build(scene_state="empty", persona=None, options=None):
    """Build S03. options: robot ("standin" or one of LINEUP_ROBOTS), robot_pose (local x, y, heading deg), resident ("none"),
    raining, time (day / evening / night), sleep, threads, images ("mujoco" / "lumen"),
    materials_root (folder of the design kit's library materials; default the pack's)."""
    opt = dict(
        robot="standin",
        robot_pose=None,
        resident="none",
        raining=False,
        time="day",
        sleep=None,
        threads=1,
        images=None,
        materials_root=None,
        hdri_file=None,
        meta_equality=True,
        wet_garment=False,
        lights=None,
    )
    opt.update(scene_options(SCENE_ID, options))
    if opt["robot"] != "standin" and opt["robot"] not in LINEUP_ROBOTS:
        raise KeyError(f"no robot {opt['robot']!r}; available: standin, {', '.join(LINEUP_ROBOTS)}")
    # the household (docs/household.md): resident = "none" or one spec / a list of specs "<who>/<opening>@<place>" (benchmark/s03/people.py)
    from . import people

    specs = _residents(opt)
    if opt["sleep"] is None:
        opt["sleep"] = opt["robot"] != "standin"
    if opt["images"] is None:
        opt["images"] = "mujoco" if opt["robot"] == "standin" else "lumen"
    scene = room.build(
        state=scene_state,
        raining=bool(opt["raining"]),
        time=opt["time"],
        materials_root=opt["materials_root"],
        hdri_file=opt["hdri_file"],
        meta_equality=opt["meta_equality"],
        extra_rows=people.extra_rows(specs),
        drop=people.cleared(specs),
        wet_garment=bool(opt["wet_garment"]),
        lights=opt["lights"],
    )
    objects.place(scene, opt.get("objects"))
    humans = people.make_humans(specs)
    hs = [h for _, h in humans]
    if hs:  # the people's (inactive) settle welds, as the household small scenes have them
        from robocare.resident import household_poses as ho

        scene["equality"] += "".join(
            f'<weld name="{ho.WELD}{h.prefix}" body1="world" body2="{h.prefix}root" active="false"/>' for h in hs
        )
    rob = None
    if opt["robot"] == "standin":
        from robocare.harness.stand_in import mocap_xml
        from robocare.physics.model import build as build_model

        scene["world"] += mocap_xml(2.0, 1.4)
        model, data = build_model(scene, hs)
    else:
        import math

        from robocare.robots import clearance, tool_layer

        place_name, pose = clearance.pose_option(opt["robot_pose"], ROBOT_PLACES, "living_centre")
        model, data, rob = tool_layer.build(scene, hs, opt["robot"], pose)
        rob.place(pose[0], pose[1], math.radians(pose[2]))
    room.apply_joint_defaults(model, data, opt.get("joints"), time=opt["time"], lights=opt["lights"])
    if opt["wet_garment"]:  # per-vertex air damping of the flex garment
        flexcloth.after_compile(model)
    settled = room.settled(f"{scene_state}|{'wet' if opt['raining'] else 'dry'}")
    if specs:
        # the people opening's own settle moved the room's things that are near the person and the chair (the
        # pouf beside the coffee place sat 43 mm inside the parked chair's left brake with the empty opening's poses):
        # its room entries win, as the whole home's build applies them (benchmark/home/people._place_s03)
        own = room.settled(f"{scene_state}|{'wet' if opt['raining'] else 'dry'}|" + "+".join(specs))
        settled = dict(settled, **{j: q for j, q in own.items() if not j.startswith(people.PEOPLE_JOINTS)})
    applied = set()
    # free roots first, then the other joints of free-object trees (cords, bends, jaws, lids); a tree joint is used only when
    # its tree's root entry was used (as S02's room.apply_settled)
    for jn, q in sorted(settled.items(), key=lambda kv: len(kv[1]) != 7):
        j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn)
        if j < 0:
            continue
        if model.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            rj = int(model.body_jntadr[int(model.body_rootid[model.jnt_bodyid[j]])])
            if rj < 0 or model.joint(rj).name not in applied:
                continue
        a = model.jnt_qposadr[j]
        data.qpos[a : a + len(q)] = q
        applied.add(jn)
    mujoco.mj_forward(model, data)
    key = f"{scene_state}|{'wet' if opt['raining'] else 'dry'}|" + "+".join(specs)
    resident, members = people.place_people(model, data, humans, settled=room.settled(key)) if humans else (None, [])
    mujoco.mj_forward(model, data)
    robot_clear = None
    # the default or a named place: the nearest clear pose within 0.30 m, or an error (living_centre put the TIAGo base 50 mm and
    # RB-Y1's 30 mm into the floor cushion, which the first steps threw across the room)
    if rob is not None and place_name is not None:
        pose, robot_clear = clearance.spawn_pose(rob, model, data, pose, spawn_floors(model, data), place_name)
    from robocare.behaviors import World as SimWorld

    from . import bindings

    B_, FR_, FL_ = objects.connect(
        bindings,
        model,
        data,
        scene,
        dict(
            light_names=[light["name"] for light in scene["scene"].lights],
            wiring=(scene.get("shell") or {}).get("wiring"),
        ),
    )
    sim = SimWorld(model, data, B_, frames=FR_, fields=FL_)
    b = S03Backend(
        SCENE_ID,
        model,
        data,
        sim,
        resident or NoResident(),
        registry(model, data),
        object_names=list(scene["info"]),
        members=members,
        instance_bodies=scene.get("instance_bodies"),
        fixed_names=FIXTURES + ["shell"],
    )
    if rob is None:
        robot = ScriptedRobot(b)
    else:
        from robocare.robots.tool_layer import LineupLayer

        robot = LineupLayer(rob, backend=b)
    b.attach_robot(robot)
    if "depth_threads" in opt:
        b.depth_threads = int(opt["depth_threads"])
    b.parcel_service = bool(opt.get("parcel_service", False))
    b.scene_look = scene.get("look")
    b.shell_look = scene.get("shell_look")
    b.light_time = opt["time"]
    b.lamps_follow_look()  # the rockers start on the side that lights each lamp as the look starts it
    if opt["images"] == "lumen":
        from robocare.harness.observe import scene_images
        from robocare.resident.render_look import for_scene

        b.scene_look = for_scene(b.scene_look, hs, opt)

        def look(backend):
            return room.preset_look(backend.scene_look, scene.get("shell_look"), "agent", opt["time"])

        b.images = scene_images(opt["images"], time=opt["time"], look_fn=look)
    if opt["sleep"]:
        from robocare.physics import speed  # the shared play tolerance and passive-tree rule

        b.enable_sleep(speed.SLEEP_TOL, threads=int(opt["threads"]))
        speed.passive_trees_may_sleep(model)
    b.info = dict(
        scene=SCENE_ID,
        state=scene_state,
        n_body=int(model.nbody),
        n_geom=int(model.ngeom),
        robot=opt["robot"],
        robot_pose=(list(pose) if rob is not None else None),
        standin_robot=rob is None,
        threads=int(opt["threads"]) if opt["sleep"] else 0,
        robot_clear=(None if robot_clear is None else [round(robot_clear[0], 4), *robot_clear[1:]]),
        sleep=bool(opt["sleep"]),
        objects_used=len(scene.get("used", ())),
        images=opt["images"],
        resident=opt["resident"],
    )
    return b
