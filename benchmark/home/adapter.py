"""One occupied apartment. The shell, person and room behaviours share a single physical model."""
import math
from copy import deepcopy

import mujoco
from scipy.spatial.transform import Rotation

from roboaide.behaviors.core import Timeline
from roboaide.behaviors.fields import SoundField
from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot
from roboaide.physics import speed, step
from roboaide.resident.contact_body import friction_reference
from roboaide.resident.person import Resident
from roboaide.robots import clearance

from . import behaviors
from . import build as home
from .passage import CART, LOAD, OBS, Passage
from .service import CASTS, awake

SCENE_ID = "home"
LINEUP_ROBOTS = ("stretch3", "tiago_dual", "rby1a", "g1")
SCENE_STATES = ["wheelchair", *CASTS]
PLACES = {"passage": (-0.31, 5.025, -155.), "side_aisle": (-1.28, 4.10, -90.), "west_aisle": (-2.02, 4.055, 90.)}
NAMES = dict(objects=["wheelchair", "wheelchair_cushion", "s02/trolley", "s02/bread_roll",
                       "kept_on_bedside_table_00_tissue_pack_1_body",
                       "s02/bowl_drying_1_body",
                       "s02/bowl_drying_2_body",
                       "s02/dw_bowl_1_body",
                       "s02/dw_bowl_2_body",
                       "s02/fork_nv_a012_body",
                       "s02/honey_jar_honey_glass",
                       "s02/pack_oats_pack",
                       "s02/persimmon_2_body",
                       "s02/persimmon_body",
                       "s02/plain_bun_om_001_body",
                       "s02/spoon_2_body",
                       "s02/spoon_3_body",
                       "s02/tea_cup_nv_a01_2_body",
                       "s02/tea_cup_nv_a01_body",
                       "s02/tea_tin_body_01_obj_00",
                       "s02/tea_tin_lid_01_obj_00",
                       "s02/tea_tin_round_tin",
                       "s02/teacup_sb_1_body",
                       "s03/alarm_pendant_pendant",
                       "s03/bs_pocket_radio_body",
                       "s03/bs_tea_tin_body_01_obj_00",
                       "s03/bs_tea_tin_lid_01_obj_00",
                       "s03/bs_tea_tin_round_tin",
                       "s03/console_calendar_body",
                       "s03/console_purse_body",
                       "s03/console_tiffin_body",
                       "s03/console_tissues_body",
                       "s03/console_watch_body",
                       "s03/ct_cup_a_body",
                       "s03/ct_cup_b_body",
                       "s03/ct_persimmon_body",
                       "s03/ct_tangerine_body",
                       "s03/ct_tray_wood_body",
                       "s03/ctable_hearing_case_base",
                       "s03/f_apple_0_body",
                       "s03/f_apple_0x_body",
                       "s03/f_book_0_body",
                       "s03/f_glasses_case_0_body",
                       "s03/f_magnifier_1_body",
                       "s03/key_tagged_door_spare_key",
                       "s03/reading_book_body",
                       "s03/teapot_body",
                       "s03/teapot_lid",
                       "s04/clean_clothes_body",
                       "s04/f_ledge_s_7_body",
                       "s04/f_mc_shelf1_w_3_body",
                       "s04/f_shelf_e0_2_body",
                       "s04/f_v_deck_e2_0_body",
                       "s04/f_v_drawer_top_5_body",
                       "s04/shower_hand_hand",
                       "s04/wash_toothpaste_body",
                       "s06/cart_cream_jar_body",
                       "s06/cart_diaper_2_body",
                       "s06/ear_thermometer_body",
                       "s06/hairbrush_baby_body",
                       "s06/maraca_body",
                       "s06/rattle_bird_body",
                       "s06/shelf_photo_frame",
                       "thermometer_thermometer_01_obj_00"],
             fixtures=[], frames=[], regions=[], levels={}, places=list(PLACES), postures=["floor", "wheelchair", "armchair", "m_stand", "m_sit", "m_lie"], scene_states=SCENE_STATES,
             tool_profiles=[ScriptedRobot.PROFILE, "camera_skills", "standard", "oracle"], obs_prefixes=["@home.", "wheelchair."])


class Apartment:
    """Keep HOME's joint wake gating. Checkpoints include each room's fields and dormant flags."""

    def __init__(self, worlds):
        self.rooms = worlds
        self.primary = worlds["s01"]
        self.model, self.data = self.primary.model, self.primary.data
        self._owners = {name: w for w in worlds.values() for name in w.behaviors}
        self._frame_owners = {name: w for w in worlds.values() for name in w.frames}
        # Each room keeps its own local history. The harness consumes one ordered stream,
        # including the apartment-wide call system, with its own cursor for each listener.
        self.fields = dict(self.primary.fields, sound=SoundField({}, self.primary))
        self._heard = {room: 0 for room in worlds}
        self._collect_sounds()
        self.bindings = [row for w in worlds.values() for row in w.bindings]
        self.frames = {k: v for w in worlds.values() for k, v in w.frames.items()}
        self.behaviors = {k: b for w in worlds.values() for k, b in w.behaviors.items()}

    def _frame(self, t, who):
        # Unnamed frames resolve against sites and bodies in the shared physical model.
        return self._frame_owners.get(t, self.primary)._frame(t, who)

    def command(self, name, verb, **kw):
        result = self._owners[name].command(name, verb, **kw)
        self._collect_sounds()
        return result

    def _collect_sounds(self):
        sound = self.fields["sound"]
        for room, world in self.rooms.items():
            local = world.fields.get("sound")
            if local is None or local.s["n"] == self._heard[room]:
                continue
            for event in local.events(after_seq=self._heard[room]):
                sound.emit(event["source"], event["kind"], event["pos"], event["t"], event["loudness_db"])
            self._heard[room] = local.s["n"]
        sound.step(self.data.time, self.primary.dt)

    @property
    def k(self):
        return self.primary.k

    @property
    def timeline(self):
        return Timeline(sorted((event for w in self.rooms.values() for event in w.timeline.events), key=lambda e: e[0]))

    @property
    def visual_state(self):
        return {k: v for w in self.rooms.values() for k, v in w.visual_state.items()}

    def liquid_shapes(self):
        """One visual snapshot, not a shared flow field. Keep S01 first and sibling order stable."""
        shapes = []
        for name in sorted(self.rooms, key=lambda n: (n != "s01", n)):
            liquid = self.rooms[name].fields.get("liquid")
            if liquid is not None:
                shapes.extend(liquid.shapes())
        return shapes

    def observables(self):
        rooms = {name: w.observables() for name, w in self.rooms.items()}
        obs = {k: v for room in rooms.values() for k, v in room.items()}
        # Every World exports the same liquid keys, even when dry. Reduce current snapshots, not
        # deltas: the room fields already retain cumulative spills and restore them on replay.
        if len(rooms) > 1:
            for key, reduce_values in (("@liquid.spilled_l", math.fsum), ("@liquid.floor_wet_m2", math.fsum),
                                       ("@liquid.n_patches", sum), ("@liquid.floor_wet", any)):
                if key in obs:
                    obs[key] = reduce_values(room[key] for room in rooms.values() if key in room)
            if "@liquid.patches" in obs:
                obs["@liquid.patches"] = [patch for name in sorted(rooms) for patch in rooms[name].get("@liquid.patches", ())]
        obs.update({"@sound." + k: v for k, v in self.fields["sound"].observables().items()})
        return obs

    def step(self):
        behaviors.step(self.rooms)
        self._collect_sounds()

    def capture_state(self):
        shared = {}
        saved = {n: (w.capture_state(shared), [s["dormant"] for _, s in behaviors._gates(w)]) for n, w in self.rooms.items()}
        saved["sound"] = self.fields["sound"].capture_state(), self._heard.copy()
        return saved

    def restore_state(self, saved):
        sound, heard = saved["sound"]
        self.fields["sound"].restore_state(sound)
        self._heard = heard.copy()
        for name, w in self.rooms.items():
            state, asleep = saved[name]
            w.restore_state(state)
            for (_, gate), flag in zip(behaviors._gates(w), asleep, strict=True):
                gate["dormant"] = flag


def _stage(m, d, blocked):
    """Before settling only. Move the occupied, braked assembly as a unit from its native S02 opening."""
    chair = ("wheelchair_frame_r", "wheelchair_cushion_cushion", "p_root")
    anchor = d.joint("wheelchair_frame_r_free").qpos[:3].copy()
    turn = Rotation.from_euler("z", 90, degrees=True)
    for name in chair:
        q = d.joint(int(m.body_jntadr[m.body(name).id])).qpos
        q[:3] = [0.51, 4.515, anchor[2]] + turn.apply(q[:3] - anchor)
        q[3:] = (turn * Rotation.from_quat(q[3:], scalar_first=True)).as_quat(scalar_first=True)
    # The aisle is common to both openings. The cane and loose cushion have floor support.
    places = {"s03/floor_cushion_body": [1.589, 5.261, .115], "s02/walking_cane_quad_lower": [-.84, 3.79, .001]}
    for name in (*places, CART, *LOAD):
        b = m.body(name).id
        j = m.body_jntadr[b]
        if m.body_rootid[b] != b or j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"expected a free root: {name}")
        q = d.joint(int(j)).qpos
        if name in places:
            q[:3] = places[name]
        elif blocked:
            q[:3] += [1.324, -.0508, 0.]
    mujoco.mj_forward(m, d)
    # Include the independent tin lid even in the unshifted case. Otherwise sleep changes the cargo.
    return [*chair, *places, CART, *LOAD]


class HomeBackend(MujocoBackend):
    passage = None

    def apply_initial(self, init, realized, C, before_settle=None):
        if self.passage is not None or self.t:
            raise RuntimeError("An opening requires a fresh apartment")
        m, d = self.model, self.data
        if init.get("service"):
            from benchmark import services
            setup = services.prepare(self, init, realized)
            keep = awake(self.home["people"], setup)
            duration = setup.get("settle_s", .600)
            if not (math.isfinite(duration) and duration > 0):
                raise ValueError("HOME needs a positive finite settling interval")
            mujoco.mj_forward(m, d)
        else:
            if self.info.get("state", "wheelchair") != "wheelchair":
                raise ValueError("an occupied HOME opening requires a service")
            setup = {}
            # A specified passage is the same physical opening at every admitted draw.
            # Preserve the two-state unbound room fixture for separate contrast checks.
            opening = init.get("setup", {}).get("trolley_opening")
            if opening not in (None, "blocked", "clear"):
                raise ValueError("Unknown trolley opening")
            blocked = realized["episode"] % 2 == 0 if opening is None else opening == "blocked"
            keep = _stage(m, d, blocked=blocked)
            duration = .770
        if self.spawn:
            self.spawn()
        if before_settle is not None:
            before_settle(self)
        self.info["sleeping"] = home.asleep_except(m, d, setup.get("active", []), keep_awake=keep)
        self.sleep = True
        self.info["sleep"] = self.sleep
        for _ in range(round(duration / self.dt)):
            self.step()
        self.resident.mark_start()
        for member in self.members:
            member.R.mark_start()
        self.mark_initial()
        if init.get("service"):
            services.begin(self, init, setup)
            if not getattr(self, 'capture_only', False) and self.info['state'] in ('x02', 'x04'):
                from .stationary import Stationary
                self.service = Stationary(self, self.service)
        elif not getattr(self, "capture_only", False):
            self.passage = Passage(self)
        self.drain_events()

    def step(self):
        super().step()
        if self.passage is not None:
            self.passage.sample()

    def obs_keys(self):
        keys = super().obs_keys()
        return sorted(set(keys) | set(OBS)) if self.info.get("state", "wheelchair") == "wheelchair" else keys

    def obs(self, key):
        if key in OBS and self.passage is not None:
            return self.passage.read(key)
        return super().obs(key)

    def capture(self):
        state = super().capture()
        if self.passage is not None:
            state["passage"] = deepcopy(self.passage.state)
        return state

    def restore(self, state):
        super().restore(state)
        if self.passage is not None:
            self.passage.state = deepcopy(state["passage"])


class HomeResident(Resident):
    """Use the primary resident's fitted shapes and keep HOME's original distance limit."""

    distance_guard = True

    @property
    def body_contact(self):
        return bool(self.parts)

    def contact_parts(self):
        return dict(self.parts)

    def proximity(self):
        return dict(super().proximity(), distance_guard=self.distance_guard)


def _backend(apartment):
    m, d = apartment["model"], apartment["data"]
    step.register_contact_hook(friction_reference)
    from roboaide.resident.household import MemberPort
    people = iter(apartment["people"].items())
    _, first = next(people)
    resident = HomeResident(m, d, first["human"], first["body"], first["posture"])
    members = [MemberPort(name, m, d, who["human"], who["body"], who["posture"]) for name, who in people]
    reg = Registry(places=PLACES, cameras=apartment["cameras"], static=NAMES)
    b = HomeBackend(SCENE_ID, m, d, Apartment(apartment["worlds"]), resident, reg, object_names=NAMES["objects"],
                    human_prefix=first["prefix"], members=members)
    b.home = apartment
    b.spawn = None
    b.scene_look = apartment["look"]
    return b


def build(scene_state="wheelchair", persona=None, options=None):
    if scene_state not in SCENE_STATES:
        raise ValueError(f"unknown home opening {scene_state!r}")
    opt = dict(robot="standin", robot_pose=None, images="mujoco", time="day", lights="all_on")
    opt.update(options or {})
    name = opt["robot"]
    if name not in (*LINEUP_ROBOTS, "standin"):
        raise ValueError(f"unknown robot {name!r}")
    place, pose = clearance.pose_option(opt["robot_pose"], PLACES, "passage")
    x, y, deg = pose
    robot = None if name == "standin" else dict(name=name, pose=(x, y, math.radians(deg)))

    def blocks(spec):
        for label, z, size in (("dummy", .9, [.12, .12, .45]), ("gripper", 1.5, [.03, .03, .02])):
            base = spec.worldbody.add_body(name="robot_" + label, mocap=True, pos=[x, y, z])
            base.add_geom(name="robot_" + label + "_box", type=mujoco.mjtGeom.mjGEOM_BOX, size=size, group=3, contype=0, conaffinity=0)

    built = home.build(time=opt["time"], lights=opt["lights"], people=CASTS.get(scene_state, CASTS["x02"]),
                       check_rooms=False, robot=robot, extra_spec=blocks if robot is None else None,
                       practice=opt.get('practice'), _prewarm_cast=True)
    b = _backend(built)
    if "depth_threads" in opt:
        b.depth_threads = int(opt["depth_threads"])
    b.light_time = opt["time"]
    # Device and replay checks may step a bare apartment without applying a task.
    # Enable normal sleep on request; only a staged opening may pre-sleep whole rooms.
    if opt.get("sleep"):
        b.enable_sleep()
    # HOME may defer sleep until apply_initial; the thread pool survives its reset.
    speed.threads(b.data, opt.get("threads", 1))
    b.info = dict(scene=SCENE_ID, state=scene_state, robot=name, standin_robot=robot is None, sleep=b.sleep, images=opt["images"],
                  robot_pose=list(pose), n_body=b.model.nbody, n_geom=b.model.ngeom)
    if robot is None:
        b.attach_robot(ScriptedRobot(b))
    else:
        from roboaide.robots import interface, tool_layer
        rob = interface.Robot(name, b.model, b.data, prefix=tool_layer.PREFIX)
        rob.start_pose = robot["pose"]
        rob.place(*rob.start_pose)
        b.attach_robot(tool_layer.LineupLayer(rob, backend=b))
        if place:
            def spawn():
                placed, _ = clearance.spawn_pose(rob, b.model, b.data, pose, name=place)
                b.info["robot_pose"] = list(placed)
            b.spawn = spawn
    if opt["images"] == "blender":
        from roboaide.harness.observe import BlenderImages
        from roboaide.resident.render_look import with_people
        b.scene_look = with_people(b.scene_look, [p["human"] for p in built["people"].values()])
        if opt.get("render_device") == "cpu":
            b.scene_look = dict(b.scene_look, machine=dict(b.scene_look.get("machine") or {}, device="cpu"))
        b.images = BlenderImages(time=opt["time"])
    elif opt["images"] == "mujoco_proxy":
        from roboaide.harness.observe import MujocoProxyImages
        b.images = MujocoProxyImages()
    elif opt["images"] != "mujoco":
        raise ValueError(f"unknown image backend {opt['images']!r}")
    return b
