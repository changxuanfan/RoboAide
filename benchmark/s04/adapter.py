"""Connect the S04 care bathroom (occupied wheelchair opening) to the benchmark and its private grader."""

import mujoco
import numpy as np

from benchmark.s01.adapter import ResidentPort
from roboaide.behaviors import World
from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot
from roboaide.physics import contacts
from roboaide.render.agent_view import BlenderImages
from roboaide.robots import tool_layer

from . import bindings, room, setups
from .devices.shower import bind_shower
from .devices.towel import OBS_KEYS, FlexTowel

FIXTURES = ("room_shell", "shower_seat", "shower_mount", "shower_column", "vanity")
NAMES = dict(objects=["wheelchair", "shower_handle"], fixtures=list(FIXTURES),
             frames=[], regions=[], levels={}, places=[], postures=["floor", "wheelchair", "toilet", "shower_seat"],
             scene_states=["wheelchair", "toilet", "shower_seat"], tool_profiles=["standard", ScriptedRobot.PROFILE],
             obs_prefixes=["wheelchair.", "@liquid.", "door_bath."])
setups.register_names(NAMES)

# The pilot's wet patch represents an open fixed shower falling onto tile.
# This authored flow rate is only used if the robot opens the flow valve.
SHOWER_FLOW_L_S = 0.08


class S04BlenderImages(BlenderImages):
    @staticmethod
    def _state(backend):
        from .devices.vessels import fit_dipper_water

        state = BlenderImages._state(backend)
        return fit_dipper_water(state, backend) if state else state

    def _view(self, backend, **kw):          # kw: the render side's own options (wait=False when pre-warming)
        previous = self.av
        view = super()._view(backend, **kw)
        if view is not previous and backend.scene_look["machine"]["device"] == "cpu":
            view.br.exec("sc.cycles.device = 'CPU'")
        return view

    def unresolved(self):
        return list((getattr(getattr(self.av, "br", None), "last_stat", None) or {}).get("unresolved", ()))


class S04Backend(MujocoBackend):
    def configure_shower(self, shower, scene):
        self.shower = shower
        self.seated = setups.SeatedReach(self.resident_state(), self.frame(setups.SEATED_REFERENCE_FRAME))
        self.scene_parts = {"shower_history": setups.ShowerHistory()}
        origin = next(r["origin"] for r in room.rows("step") if r["step"] == "shower")
        self.water_landing = np.asarray(origin) + [0.65, 0, 0.15]
        self.provision_geoms = {geom: name for name in setups.PROVISIONS for geom in self.objects[name]["geoms"]}
        self.grasp_frames = {name: scene["used"][name].meta.get("frames", {}).get("grasp") for name in setups.PROVISIONS}

        # The floor panels leave the actual grate's slot open. Low shell and
        # shower geoms also count as floor when a provision lands on them.
        self.floor_geoms = {geom for geom in range(self.model.ngeom)
                            if self.model.geom_bodyid[geom] == 0
                            and self.model.geom(geom).name in ("floor", "floor_west", "floor_slot_south", "floor_slot_north")}
        self.seat_geoms = set()
        for geom in range(self.model.ngeom):
            body_id = int(self.model.geom_bodyid[geom])
            body = self.model.body(body_id).name
            center, half = self.model.geom_aabb[geom, :3], self.model.geom_aabb[geom, 3:]
            rotation = self.data.geom_xmat[geom].reshape(3, 3)
            upper = self.data.geom_xpos[geom, 2] + rotation[2] @ center + abs(rotation[2]) @ half
            if body.startswith(("room_shell_", "shower_tile_", "shower_drain_")) and upper <= 0.025:
                self.floor_geoms.add(geom)
            if body.startswith("shower_seat_"):
                self.seat_geoms.add(geom)

    def _floor_dry(self):
        return not self.sim.fields["liquid"].floor_patches()

    towel = None

    def step(self):
        water_before = self.shower.observables()["@s04.water_on"]
        with self.shower.forces():
            super().step()
        if self.towel is not None:
            self.towel.step(self.dt, self._towel_actors())
        water_on = self.shower.observables()["@s04.water_on"]
        if water_on:
            self.sim.fields["liquid"].spill(self.water_landing, SHOWER_FLOW_L_S * self.dt)
        now = set()
        T = contacts.table(self.model, self.data)
        floor, prov = self._ground_masks()
        g = np.where(T.geom >= 0, T.geom, len(floor) - 1)          # a flex side (-1) reads the trailing False
        fa, fb, pa, pb = floor[g[:, 0]], floor[g[:, 1]], prov[g[:, 0]], prov[g[:, 1]]
        # the rows the loop below can act on (a floor geom against a provision, touching), found for all contacts at once; the
        # loop then runs on those alone, in table order, with the same test
        for k in np.flatnonzero((T.dist <= 0.0) & ((fb & pa) | (~fb & fa & pb))).tolist():
            a, b = map(int, T.geom[k])
            if b in self.floor_geoms:
                a, b = b, a
            if a in self.floor_geoms and b in self.provision_geoms and T.dist[k] <= 0.0:
                if mujoco.mj_geomDistance(self.model, self.data, a, b, 0.002, None) <= 0.0:
                    now.add(self.provision_geoms[b])
        self.scene_parts["shower_history"].observe_step(
            self, water_on=water_before or water_on, floor_dry=self._floor_dry(), grounded_supplies=now)

    _ground_key = None

    def _ground_masks(self):
        """Boolean masks over geoms (one extra False entry for a flex side) of floor_geoms and provision_geoms, rebuilt when either
        table is replaced or changes size."""
        key = (id(self.floor_geoms), len(self.floor_geoms), id(self.provision_geoms), len(self.provision_geoms))
        if self._ground_key != key:
            n = self.model.ngeom + 1
            floor, prov = np.zeros(n, bool), np.zeros(n, bool)
            floor[list(self.floor_geoms)] = True
            prov[list(self.provision_geoms)] = True
            self._ground, self._ground_key = (floor, prov), key
        return self._ground

    _actor_static = None

    def _towel_actors(self):
        """Geoms whose contact means the towel is still held: the robot's (with what it holds) and the people's."""
        if self._actor_static is None:
            bodies = list(self.robot_bodies | self.human)
            self._actor_static = np.isin(self.model.geom_bodyid, bodies)
        return self._actor_static | self._rob

    def obs_keys(self):
        return sorted(set(super().obs_keys()) | set(setups.OBS_KEYS) | (set(OBS_KEYS) if self.towel is not None else set()))

    def obs(self, key):
        if key in OBS_KEYS and self.towel is not None:
            return self.towel.observables()[key]
        if key in setups.HISTORY_KEYS:
            return self.scene_parts["shower_history"].observables()[key]
        if key == "@s04.floor_dry":
            return self._floor_dry()
        if key in setups.PROVISION_READY_KEYS:
            return self._provision_ready(setups.PROVISION_READY_KEYS[key])
        readings = self.shower.observables()
        if key in readings:
            value = readings[key]
            if key == "@s04.handle_secure":
                return value and not self.robot.holds("shower_handle")
            if key == "@s04.seat_ready":
                return value and not any(
                    (int(a) in self.seat_geoms and self._rob[int(b)]) or
                    (int(b) in self.seat_geoms and self._rob[int(a)])
                    for a, b in contacts.table(self.model, self.data).geom.tolist() if a >= 0 and b >= 0
                )
            return value
        return super().obs(key)

    def _supported(self, name):
        obj = self.objects[name]
        geoms = set(obj["geoms"])
        upward_force = 0.0
        T = contacts.table(self.model, self.data)      # an item asleep on its support keeps that contact and its force
        for index in range(T.n):
            a, b = map(int, T.geom[index])
            nz = float(T.frame[index, 2])
            if a in geoms:
                a, b, nz = b, a, -nz
            if b not in geoms or a < 0 or a in self.floor_geoms or nz < 0.7:
                continue
            support = int(self.model.geom_bodyid[a])
            if support in self.human or support in self.robot_bodies:
                continue
            speed = np.empty(6)
            mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_BODY, support, speed, 0)
            if np.linalg.norm(speed[3:]) > setups.REST_LINEAR_M_S or np.linalg.norm(speed[:3]) > setups.REST_ANGULAR_RAD_S:
                continue
            upward_force += T.normal(index) * nz
        return upward_force >= 0.5 * obj["mass"] * abs(self.model.opt.gravity[2])

    def _grasp_candidates(self, name):
        frame = self.grasp_frames[name]
        if frame:
            body = self.model.body(f"{name}_{frame['body']}").id
            point = self.data.xpos[body] + self.data.xmat[body].reshape(3, 3) @ frame["pos"]
            return [point]
        # The two published folded cloths lack grasp metadata. Probe the edge
        # facing the seated shoulder and the upper face using their colliders.
        lo, hi = self.aabb(name)
        center = (lo + hi) / 2
        return [np.array([center[0], hi[1], center[2]]), np.array([*center[:2], hi[2]]), center]

    def _grasp_surface(self, name, point):
        """The first exposed surface along the seated shoulder's grasp ray."""
        origin = self.seated.state["shoulders"]["R"]
        ray = point - origin
        length = np.linalg.norm(ray)
        if length <= 1e-6:
            return None
        geom = np.full(1, -1, dtype=np.int32)
        group = np.zeros(6, dtype=np.uint8)
        group[3] = 1
        direction = ray / length
        hit = mujoco.mj_ray(self.model, self.data, origin, direction, group, 1, -1, geom)
        if geom[0] in self.objects[name]["geoms"]:
            return origin + hit * direction
        return None

    def _provision_ready(self, name):
        if not self._supported(name):
            return False
        for target in self._grasp_candidates(name):
            point = self._grasp_surface(name, target)
            if point is not None and setups.provision_ready(self, self.seated, name, grasp_m=point,
                                                            supported=True, grasp_clear=True):
                return True
        return False


TIME_OPTION = "lighting_time"       # the scene option of the look's time of day (runner.clock_time_options fills it from the task's clock)


def build(scene_state="wheelchair", persona=None, options=None):
    if scene_state not in room.openings():
        raise ValueError(f"S04 has no opening {scene_state!r}")
    opt = dict(setup="prepare-shower", robot="tiago_dual", robot_pose=None, sleep=None, images=None, threads=1,
               depth_threads=1, render_device="auto", render_cache=None, render_cache_gb=80.0, lighting_time="day",
               resident_asleep=False)
    opt.update(options or {})
    lighting_mode = room.lighting_mode(opt["lighting_time"])
    if opt["setup"] != "prepare-shower":
        raise ValueError(f"S04 has no setup {opt['setup']!r}")
    if opt["robot"] != "standin" and opt["robot"] not in tool_layer.LAYER_ROBOTS:
        raise ValueError(f"S04 has no robot {opt['robot']!r}")

    standin = opt["robot"] == "standin"
    hands = tuple(hand for hand in (persona or {}).get("hands", ("R",)) if hand == "R")
    model, data, resident, scene, driver = room.compile_occupied(
        robot=None if standin else opt["robot"], robot_pose=opt["robot_pose"],
        asleep=bool(opt["resident_asleep"]), hands=hands, standin=standin, lighting_time=opt["lighting_time"],
        opening=scene_state, lights=opt["lights"] if isinstance(opt.get("lights"), str) else None)
    # all_on | one_on:<light> (lights.json); a non-string "lights" option (callers' own light lists) is not a preset
    lights = opt["lights"] if isinstance(opt.get("lights"), str) else room.openings()[scene_state].get("lights")
    sim = World(model, data, bindings.make(model, lighting_mode, lights), bindings.frames(model),
                fields={"clock": {"start": "06:50"}, "liquid": {}, "light": {"zones": ["bath"]}})

    seated = room.openings()[scene_state]["seated_pelvis"]
    reg = Registry(static=NAMES, frames={
        setups.SEATED_REFERENCE_FRAME: lambda _: (seated, np.eye(3)),
    })
    backend = S04Backend("s04", model, data, sim, ResidentPort(resident), reg, object_names=scene["info"],
                         fixed_names=FIXTURES)
    backend.attach_robot(ScriptedRobot(backend) if standin else tool_layer.LineupLayer(driver, backend=backend))
    shower = bind_shower(model, data)
    shower.world = sim                          # the grab bar's GrabBarState is read through the behaviour world
    backend.configure_shower(shower, scene)
    backend.towel = FlexTowel.bind(model, data)     # the cloth-task opening's flex towel (towel.py); None elsewhere
    backend.depth_threads = int(opt["depth_threads"])
    backend.scene_look = scene["look"]
    backend.light_time = opt["lighting_time"]
    images = opt["images"] or ("mujoco" if standin else "blender")
    if images == "blender":
        from roboaide.render import presets
        from roboaide.resident.render_look import with_people

        backend.scene_look = with_people(backend.scene_look, [resident.h], opt["render_cache"],
                                         dict(cache_gb=opt["render_cache_gb"], device=opt["render_device"]))
        settings = presets.settings("agent", exposure=room.LIGHT_EXPOSURE, white_balance=None)     # auto exposure on (S01 limits)
        if opt["render_device"] == "cpu":
            settings["denoise_gpu"] = False
        backend.images = S04BlenderImages(look=backend.scene_look, settings=settings, lowres_settings=settings)
    elif images != "mujoco":
        from roboaide.harness.observe import IMAGE_BACKENDS

        backend.images = IMAGE_BACKENDS[images]()
    sleep = not standin if opt["sleep"] is None else bool(opt["sleep"])
    if sleep:
        backend.enable_sleep(threads=int(opt["threads"]))
        room.allow_sleep(model)
    backend.info = dict(scene="s04", state=scene_state, setup=opt["setup"], robot=opt["robot"], standin_robot=standin,
                        sleep=sleep, threads=int(opt["threads"]) if sleep else 0, images=images,
                        n_body=int(model.nbody), n_geom=int(model.ngeom))
    return backend
