"""One occupied apartment. The shell, person and room behaviours share a single physical model."""

import math

import mujoco
from scipy.spatial.transform import Rotation

from benchmark.scene import LINEUP_ROBOTS, scene_options
from robocare.behaviors.core import Timeline
from robocare.behaviors.fields import SoundField
from robocare.harness.backend import MujocoBackend, Registry
from robocare.harness.stand_in import ScriptedRobot
from robocare.physics import speed, step
from robocare.resident.contact_body import friction_reference
from robocare.resident.person import Resident
from robocare.robots import clearance

from . import bindings as behaviors
from . import room as home
from .openings import CASTS, awake, route
from .openings import PLACES as START_PLACES
from .passage import CART, LOAD

SCENE_ID = "home"
TIME_OPTION = "time"
ROOM_PREFIXES = {"s01": "", **{room: room + "/" for room in home.ORDER}}
SCENE_STATES = ["wheelchair", *CASTS]
PLACES = {
    **START_PLACES,
    "passage": (-0.31, 5.025, -155.0),
    "side_aisle": (-1.28, 4.10, -90.0),
    "west_aisle": (-2.02, 4.055, 90.0),
}
NAMES = dict(
    objects=[
        "wheelchair",
        "wheelchair_cushion",
        "s02/trolley",
        "s02/bread_roll",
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
        "thermometer_thermometer_01_obj_00",
    ],
    fixtures=[],
    frames=[],
    regions=[],
    levels={},
    places=list(PLACES),
    postures=["floor", "wheelchair", "armchair", "m_stand", "m_sit", "m_lie"],
    scene_states=SCENE_STATES,
    tool_profiles=[ScriptedRobot.PROFILE, "camera_skills", "standard", "oracle"],
    obs_prefixes=["wheelchair."],
)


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
        # Stream queries run only when liquid actually flows. Keep ownership
        # and all state inside the existing room fields.
        liquids = [w.fields["liquid"] for w in worlds.values() if "liquid" in w.fields]
        self._transfers = []
        for field in liquids:
            field._transfers = self._transfers
            field._pour_peers = tuple(other for other in liquids if other is not field)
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
                sound.emit(
                    event["source"],
                    event["kind"],
                    event["pos"],
                    event["t"],
                    event["loudness_db"],
                    reminder=event.get("reminder", False),
                )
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
        # The shared controller also has default environmental fields.
        # Use the primary World for common aliases, as in self.fields.
        # Preserve each room's measurements under its own prefix.
        for name, readings in rooms.items():
            if name == "home":
                continue
            for key, value in readings.items():
                if key.startswith(("@clock.", "@light.", "@heat.")):
                    field, local = key.split(".", 1)
                    if name == "s01":
                        if key in rooms.get("home", {}):
                            obs[key] = value
                    elif not local.startswith(name + "/"):
                        obs[f"{field}.{name}/{local}"] = value
        # Every World exports the same liquid keys, even when dry. Reduce current snapshots, not
        # deltas: the room fields already retain cumulative spills and restore them on replay.
        if len(rooms) > 1:
            for key, reduce_values in (
                ("@liquid.spilled_l", math.fsum),
                ("@liquid.floor_wet_m2", math.fsum),
                ("@liquid.n_patches", sum),
                ("@liquid.floor_wet", any),
            ):
                if key in obs:
                    obs[key] = reduce_values(room[key] for room in rooms.values() if key in room)
            if "@liquid.patches" in obs:
                obs["@liquid.patches"] = [
                    patch for name in sorted(rooms) for patch in rooms[name].get("@liquid.patches", ())
                ]
        obs.update({"@sound." + k: v for k, v in self.fields["sound"].observables().items()})
        return obs

    def step(self):
        behaviors.step(self.rooms)
        # A stream can reach a room whose field pass already finished. Complete
        # that room's pending work before the next physics step.
        if self._transfers:
            for w in self._transfers:
                if w._idirty and w.inertial_due():
                    w._flush_inertial()
                if w._wake:
                    w._do_wake()
            self._transfers.clear()
        self._collect_sounds()

    def capture_state(self):
        shared = {}
        saved = {
            n: (w.capture_state(shared), [s["dormant"] for _, s in behaviors._gates(w)]) for n, w in self.rooms.items()
        }
        saved["sound"] = self.fields["sound"].capture_state(), self._heard.copy()
        return saved

    def restore_state(self, saved):
        self._transfers.clear()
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
    places = {"s03/floor_cushion_body": [1.589, 5.261, 0.115], "s02/walking_cane_quad_lower": [-0.84, 3.79, 0.001]}
    for name in (*places, CART, *LOAD):
        b = m.body(name).id
        j = m.body_jntadr[b]
        if m.body_rootid[b] != b or j < 0 or m.jnt_type[j] != mujoco.mjtJoint.mjJNT_FREE:
            raise ValueError(f"expected a free root: {name}")
        q = d.joint(int(j)).qpos
        if name in places:
            q[:3] = places[name]
        elif blocked:
            q[:3] += [1.324, -0.0508, 0.0]
    mujoco.mj_forward(m, d)
    # Include the independent tin lid even in the unshifted case. Otherwise sleep changes the cargo.
    return [*chair, *places, CART, *LOAD]


class HomeBackend(MujocoBackend):
    sleep_on_start = True

    def set_time_of_day(self, v):
        super().set_time_of_day(v)
        for room in self.sim.rooms.values():
            if "clock" in room.fields:
                room.fields["clock"].start = self.sim.fields["clock"].start

    def apply_initial(self, init, realized, C, before_settle=None):
        if self.t:
            raise RuntimeError("An opening requires a fresh apartment")
        if hasattr(self, "room_setup"):
            from .transfer import stage

            return stage(self, init, realized, C, before_settle)
        m, d = self.model, self.data
        setup = init.get("setup", {})
        passage = not init.get("service") and self.info.get("state") == "wheelchair"
        if passage:
            # The wheelchair opening owns the passage contrast, including the
            # blocked/clear trolley. Other casts use their own declared setup.
            opening = setup.get("trolley_opening")
            if opening not in (None, "blocked", "clear"):
                raise ValueError("Unknown trolley opening")
            blocked = realized["episode"] % 2 == 0 if opening is None else opening == "blocked"
            keep = _stage(m, d, blocked=blocked)
        moved = self._apply_settings(init, realized, C, keep_lighting=True)
        if init.get("service"):
            from robocare.harness import service as services

            route_bodies = route(self, init["service"])
            setup = services.prepare(self, init, realized)
            setup["keep_awake"] = [*route_bodies, *setup.get("keep_awake", ())]
            mujoco.mj_forward(m, d)
        if not passage:
            keep = awake(self.home["people"], setup)
        duration = float(setup.get("settle_s", 0.770 if passage else 0.600))
        if not (math.isfinite(duration) and duration > 0):
            raise ValueError("HOME needs a positive finite settling interval")
        if self.spawn:
            self.spawn()
        if before_settle is not None:
            before_settle(self)
        keep.extend(m.body(self.objects[name]["body"]).name for name in moved)
        keep.extend(self.added_bodies)
        self.sleep = self.sleep_on_start
        self.info["sleeping"] = home.asleep_except(m, d, setup.get("active", []), keep_awake=keep) if self.sleep else 0
        self.info["sleep"] = self.sleep
        for _ in range(round(duration / self.dt)):
            self.step()
        self._apply_spills(init, C)
        self.resident.mark_start()
        for member in self.members:
            member.R.mark_start()
        self.mark_initial()
        if init.get("service"):
            services.begin(self, init, setup)
        self.drain_events()


def _backend(apartment, cast, service_room=None):
    m, d = apartment["model"], apartment["data"]
    step.register_contact_hook(friction_reference)
    from robocare.resident.household import MemberPort

    # The model's body order can place an infant before the child making the request.
    order = apartment["people"] if cast == "default" else cast
    requester = next((key for key in order or () if key in apartment["people"]), None)
    if requester is None:
        raise ValueError("A task layout needs at least one resident")
    first = apartment["people"][requester]
    people = ((name, who) for name, who in apartment["people"].items() if name != requester)
    resident = Resident(m, d, first["human"], first["body"], first["posture"])
    members = [MemberPort(name, m, d, who["human"], who["body"], who["posture"]) for name, who in people]
    reg = Registry(places=PLACES, cameras=apartment["cameras"], static=NAMES)
    bodies = {}
    for room, local in [("s01", apartment["s01"]), *apartment["rooms"].items()]:
        prefix = ROOM_PREFIXES[room]
        bodies.update({prefix + body: prefix + name for body, name in local.get("instance_bodies", {}).items()})
    names = list(NAMES["objects"])
    if service_room:
        # Opening hooks address free objects by the same instance names as the local adapter.
        local = apartment["s01"] if service_room == "s01" else apartment["rooms"][service_room]
        names = [ROOM_PREFIXES[service_room] + name for name in local["reserved_instances"]]
    b = HomeBackend(
        SCENE_ID,
        m,
        d,
        Apartment(apartment["worlds"]),
        resident,
        reg,
        object_names=names,
        human_prefix=first["prefix"],
        members=members,
        instance_bodies=bodies,
    )
    b.home = apartment
    b.spawn = None
    b.scene_look = apartment["look"]
    return b


def build(scene_state="wheelchair", persona=None, options=None):
    if scene_state not in SCENE_STATES:
        raise ValueError(f"unknown home opening {scene_state!r}")
    return build_layout(scene_state, CASTS.get(scene_state, CASTS["h02-01"]), options)


def build_layout(scene_state, people, options=None, *, openings=None, local_start=False):
    """Construct a furnished HOME layout. Task-specific staging is a separate step."""
    opt = dict(robot="standin", robot_pose=None, images="mujoco", time="day", lights="all_on")
    opt.update(scene_options(SCENE_ID, options, prefixes=ROOM_PREFIXES))
    name = opt["robot"]
    if name not in (*LINEUP_ROBOTS, "standin"):
        raise ValueError(f"unknown robot {name!r}")
    default_pose = scene_state if scene_state in START_PLACES else "passage"
    place, pose = clearance.pose_option(opt["robot_pose"], PLACES, default_pose)
    x, y, deg = pose
    robot = None if name == "standin" else dict(name=name, pose=(x, y, math.radians(deg)))

    def blocks(spec):
        for label, z, size in (("dummy", 0.9, [0.12, 0.12, 0.45]), ("gripper", 1.5, [0.03, 0.03, 0.02])):
            base = spec.worldbody.add_body(name="robot_" + label, mocap=True, pos=[x, y, z])
            base.add_geom(
                name="robot_" + label + "_box",
                type=mujoco.mjtGeom.mjGEOM_BOX,
                size=size,
                group=3,
                contype=0,
                conaffinity=0,
            )

    built = home.build(
        time=opt["time"],
        lights=opt["lights"],
        people=people,
        openings=openings,
        check_rooms=False,
        robot=robot,
        extra_spec=blocks if robot is None else None,
        practice=opt.get("practice"),
        objects=opt.get("objects"),
        _prewarm_cast=True,
        service_room=scene_state if local_start else None,
    )
    b = _backend(built, people, scene_state if local_start else None)
    if "depth_threads" in opt:
        b.depth_threads = int(opt["depth_threads"])
    b.light_time = opt["time"]
    # Device and replay checks may step a bare apartment without applying a task.
    # Enable normal sleep on request; only a staged opening may pre-sleep whole rooms.
    b.sleep_on_start = opt.get("sleep") is not False
    if opt.get("sleep"):
        b.enable_sleep()
    # HOME may defer sleep until apply_initial; the thread pool survives its reset.
    speed.threads(b.data, opt.get("threads", 1))
    b.info = dict(
        scene=SCENE_ID,
        state=scene_state,
        robot=name,
        standin_robot=robot is None,
        sleep=b.sleep,
        images=opt["images"],
        threads=int(opt.get("threads", 1)),
        robot_pose=list(pose),
        n_body=b.model.nbody,
        n_geom=b.model.ngeom,
    )
    if robot is None:
        b.attach_robot(ScriptedRobot(b))
    else:
        from robocare.robots import interface, tool_layer

        rob = interface.Robot(name, b.model, b.data, prefix=tool_layer.PREFIX)
        rob.start_pose = robot["pose"]
        # Standalone lounge placement precedes the free-prop settle. Use
        # the authored rug transform at handoff and restore its settled
        # transform before the clearance and settling checks.
        if local_start and scene_state == "s03" and name == "g1":
            rug = b.model.body("s03/runner_foyer_rug")
            j = int(rug.jntadr[0])
            q = b.data.joint(j).qpos
            old = q.copy()
            adr = b.model.jnt_qposadr[j]
            q[:] = b.model.qpos0[adr : adr + 7]
            try:
                rob.place(*rob.start_pose)
            finally:
                q[:] = old
                mujoco.mj_forward(b.model, b.data)
        else:
            rob.place(*rob.start_pose)
        b.attach_robot(tool_layer.LineupLayer(rob, backend=b))
        if place and place not in START_PLACES:

            def spawn():
                placed, _ = clearance.spawn_pose(rob, b.model, b.data, pose, name=place)
                b.info["robot_pose"] = list(placed)

            b.spawn = spawn
    if opt["images"] == "lumen":
        from robocare.harness.observe import scene_images
        from robocare.resident.render_look import for_scene

        b.scene_look = for_scene(b.scene_look, [p["human"] for p in built["people"].values()], opt)
        b.images = scene_images(opt["images"], time=opt["time"])
    elif opt["images"] == "mujoco_proxy":
        from robocare.harness.observe import MujocoProxyImages

        b.images = MujocoProxyImages()
    elif opt["images"] != "mujoco":
        raise ValueError(f"unknown image backend {opt['images']!r}")
    return b


def build_room_task(task, options):
    from . import transfer

    return transfer.build(task, options)
