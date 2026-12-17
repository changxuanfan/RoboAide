"""S05 (the child's room of the whole home) for the benchmark framework: name tables, regions, places, cameras, the resident port and
build().

The helicopter search and service openings use the occupied household standing opening. Other openings keep
their original room-only resident port and camera configuration.
"""
import copy

import mujoco
import numpy as np

from benchmark.s05 import room
from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot

SCENE_ID = "s05"
POSTURES = ["floor"] + [p for p in room.OPTIONS["posture"] if p != "absent"]
SCENE_STATES = list(room.OPTIONS["posture"])
LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")

# Places a robot can go to (x, y, heading deg), local frame. Design targets of the zone plan.
ROBOT_PLACES = {
    "door": (1.60, 3.10, -90.0),
    "room_center": (1.90, 1.60, -90.0),
    "desk": (1.60, 1.10, 180.0),
    "bedside": (2.35, 1.30, 0.0),
    "wardrobe": (2.05, 3.00, 0.0),
    "nook": (1.45, 2.75, 180.0),
    "window": (1.95, 0.75, -90.0),
}


NAMES = dict(
    objects=["p3_helicopter", "p3_diecast", "p3_stopwatch", "toy_basket", "rug_xylophone_r3"], object_prefixes=[], fixtures=[],
    frames=[], regions=sorted(f"zone/{z}" for z in room.ZONES) + ["floor/all"],                       # frames: filled below (FRAMES)
    levels={}, places=sorted(ROBOT_PLACES), postures=POSTURES, scene_states=SCENE_STATES,
    tool_profiles=[ScriptedRobot.PROFILE, "camera_skills", "standard", "oracle"],
    obs_prefixes=["@", "@s05.", "desk_lamp.", "desk_", "star_projector.", "aquarium", "wardrobe", "craft_cabinet", "window_seat",
                  "window_", "bedside", "bed_", "chair", "pegboard", "ceiling_", "night_light", "entry_bench"],
)


NAMES["frames"] = []                         # set after FRAMES is defined (below)


class AbsentResident:
    """Resident port while no household member is in the opening (room skeleton). Same interface as S01's ResidentPort; all state is
    plain JSON, so checkpoints stay complete."""

    def __init__(self, posture="absent", persona=None):
        self.persona = persona or {}
        self.s = dict(posture=posture)

    def state(self):
        return dict(posture=self.s["posture"], present=False, hands=list(self.persona.get("hands", ("L", "R"))), pos=None,
                    moved_m=0.0, tilt_deg=0.0)

    def proximity(self):
        return dict(min_dist=None, closing=0.0, part=None)

    def frame(self, name):
        return None

    def set_robot_geoms(self, ids):
        pass

    def after_physics(self):
        pass

    def capture_state(self):
        return copy.deepcopy(self.s)

    def restore_state(self, st):
        self.s = copy.deepcopy(st)


# Named spots for task openings: local x, y and the support height z of where an object is set down (floor, rug,
# desk top, bed top, craft table, window seat). place_object puts the object's base there.
FRAMES = {
    "floor/rug_a": (1.50, 0.72, 0.012), "floor/rug_b": (1.80, 0.62, 0.012), "floor/rug_c": (2.15, 0.78, 0.012),
    "floor/rug_d": (2.40, 1.12, 0.012), "floor/rug_e": (1.68, 1.28, 0.012), "floor/rug_f": (2.10, 1.38, 0.012),
    "floor/door_path_a": (1.55, 3.18, 0.0), "floor/door_path_b": (1.82, 3.02, 0.0), "floor/door_path_c": (1.36, 2.98, 0.0),
    "floor/bedside": (2.62, 1.55, 0.0), "floor/desk_foot": (1.00, 0.50, 0.0), "floor/entry_mat": (2.95, 3.25, 0.0),
    "desk/spot_a": (0.55, 0.55, 0.66), "desk/spot_b": (0.55, 1.05, 0.66), "desk/spot_c": (0.40, 0.80, 0.66),
    "bed/foot_top": (3.35, 2.00, 0.56), "bed/pillow_side": (3.30, 0.60, 0.56), "bed/middle_top": (3.35, 1.30, 0.56),
    "craft_table/top_a": (1.20, 1.85, 0.50), "craft_table/top_b": (1.45, 2.05, 0.50),
    "window_seat/top_a": (2.00, 0.25, 0.49), "window_seat/top_b": (2.70, 0.25, 0.49),
}


NAMES["frames"] = sorted(FRAMES)


def registry(cameras):
    r = Registry()
    r.frames = {k: (lambda b, p=v: (np.array(p, float), np.eye(3))) for k, v in FRAMES.items()}
    r.regions = {f"zone/{z}": dict(lo=[*v["lo"], 0.0], hi=[*v["hi"], room.H]) for z, v in room.ZONES.items()}
    r.regions["floor/all"] = dict(lo=[0.0, 0.0, -0.05], hi=[room.W, room.D, 0.12])
    r.places = dict(ROBOT_PLACES)
    r.labels = {}
    # review and storage cameras are for review and the census only; the robot never gets room cameras
    r.cameras = {k: dict(pos=v["pos"], look_at=v["look_at"], fovy=v["fovy"], desc=v["desc"], **{s: v[s] for s in ("shift_x", "shift_y") if v.get(s)})
                 for k, v in cameras.items()}
    r.static = NAMES
    return r



from roboaide.behaviors.devices import bindings_window  # window locks
from roboaide.physics.speed import SLEEP_TOL, passive_trees_may_sleep  # the shared rule and play tolerance:

# passive-actuator trees (the door_room closer) may sleep, never a tree a stiff or damped tendon ties to another.


TIME_OPTION = "time"       # the scene option of the look's time of day (runner.clock_time_options fills it from the task's clock)


def build(scene_state="absent", persona=None, options=None):
    """Build S05 in single-room mode. options: robot ("standin" or one of LINEUP_ROBOTS), robot_pose (local x, y, heading deg; default
    the "door" place), time ("day" | "evening" | "night"), adult (bool), sleep (default on with a robot), threads, images
    ("mujoco" | "blender"; default mujoco with the stand-in, blender with a robot)."""
    import math

    from roboaide.behaviors import World
    from roboaide.physics.model import build as build_model
    opt = dict(robot="standin", robot_pose=None, time="day", adult=False, sleep=None, threads=1, images=None)
    opt.update(options or {})
    if opt["robot"] != "standin" and opt["robot"] not in LINEUP_ROBOTS:
        raise KeyError(f"no robot {opt['robot']!r}; available: standin, {', '.join(LINEUP_ROBOTS)}")
    if opt["sleep"] is None:
        opt["sleep"] = opt["robot"] != "standin"
    if opt["images"] is None:
        opt["images"] = "mujoco" if opt["robot"] == "standin" else "blender"
    sc = room.build(posture=scene_state, time=opt["time"], adult=bool(opt["adult"]))
    search = opt.get("helicopter_search", False)
    occupied = search or opt.get("s05_child", False)
    humans = []
    if occupied:
        if scene_state != "standing":
            raise ValueError("this service requires a standing child")
        from benchmark.home import people
        gesture = "stand_rx" if opt.get("s05_open_hand", False) else "stand"
        if search and gesture != "stand":
            raise ValueError("The helicopter opening requires neutral arms")
        plan = people.resolve(dict(child=f"s05/{gesture}@floor"))
        cast = people.humans(plan)
        humans = [h for _, h in cast]
    from roboaide.robots import clearance
    place_name, pose = clearance.pose_option(opt["robot_pose"], ROBOT_PLACES, "door")
    rob = None
    if opt["robot"] == "standin":
        x, y, _ = pose
        from roboaide.harness.stand_in import mocap_xml
        sc["world"] += mocap_xml(x, y, 0.5, 1.2)
        model, data = build_model(sc, humans)
    else:
        from roboaide.robots import tool_layer
        model, data, rob = tool_layer.build(sc, humans, opt["robot"], pose)
        rob.place(pose[0], pose[1], math.radians(pose[2]))
    for name, value in sc["qinit"].items():
        joint = model.joint(name)
        data.joint(name).qpos[0] = math.radians(value) if joint.type[0] == mujoco.mjtJoint.mjJNT_HINGE else value
    mujoco.mj_forward(model, data)
    if occupied:
        from roboaide.resident.household import MemberPort

        from .helicopter import SearchBackend
        row = people.place(model, data, plan, cast, {"rooms": {"s05": {"origin": [0., 0.]}}}, {})["child"]
        res = MemberPort("child", model, data, row["human"], row["body"], scene_state)
    else:
        res = AbsentResident(scene_state, persona)
    # Check the default or named spawn after the child is in place.
    if rob is not None and place_name is not None:
        pose, _ = clearance.spawn_pose(rob, model, data, pose, name=place_name)
    binds = list(sc.get("bindings", []))
    if sc.get("shell") is not None:             # window locks: the shell places win_s05_s (joints shell_win_s05_s_*);
        # two-position detents on handle0/1 (unlocked | locked) and restrictor0/1 (engaged | folded), an open reader per sash. Rest pose:
        # shut, unlocked, restrictor engaged. The readers carry the row name: win_s05_s_handle0.label, win_s05_s_sash0.open, ...
        binds += [b for b, _ in bindings_window(model, "shell_win_s05_s", name="win_s05_s")]
    sim = World(model, data, binds, frames=sc.get("frames", {}), fields={})
    backend = SearchBackend if search else MujocoBackend
    b = backend(SCENE_ID, model, data, sim, res, registry(sc["cameras"]), object_names=sorted(sc["used"]),
                human_prefix=res.prefix if occupied else "p_", fixed_names=["standin_shell"])
    if rob is None:
        b.attach_robot(ScriptedRobot(b))
    else:
        from roboaide.robots.tool_layer import LineupLayer
        b.attach_robot(LineupLayer(rob, backend=b))
    if "depth_threads" in opt:
        b.depth_threads = int(opt["depth_threads"])
    b.scene_look = sc["look"]
    b.light_time = opt["time"]
    b.lamps_follow_look()                 # the rockers start on the side that lights each lamp as the look starts it
    if opt["images"] == "blender":
        from roboaide.harness.observe import BlenderImages
        if occupied:
            from roboaide.resident.render_look import with_people
            b.scene_look = with_people(b.scene_look, humans, opt.get("render_cache"))
        if opt.get("render_device") == "cpu":
            b.scene_look = dict(b.scene_look, machine=dict(b.scene_look.get("machine") or {}, device="cpu"))
        b.images = BlenderImages(time=opt["time"])
    if opt["sleep"]:
        b.enable_sleep(SLEEP_TOL, threads=int(opt["threads"]))
        passive_trees_may_sleep(model)
    b.info = dict(scene=SCENE_ID, state=scene_state, time=opt["time"], adult=bool(opt["adult"]), n_body=int(model.nbody),
                  n_geom=int(model.ngeom), objects_used=len(sc["used"]), standin_shell=True, robot=opt["robot"], sleep=bool(opt["sleep"]),
                  images=opt["images"], resident="standing child" if occupied else "absent (child openings: the room's openings tool)")
    if occupied:
        b.info["child_opening"] = gesture
    return b
