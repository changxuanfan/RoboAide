"""Connect the S04 care bathroom (occupied wheelchair opening) to the benchmark and its private grader."""
from pathlib import Path

import mujoco
import numpy as np

from benchmark.s01.adapter import ResidentPort
from roboaide.behaviors import World
from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot
from roboaide.render.agent_view import BlenderImages
from roboaide.robots import tool_layer

from . import bindings, room, setups
from .devices.shower import bind_shower
from .devices.towel import OBS_KEYS as TOWEL_KEYS
from .devices.towel import FlexTowel

FIXTURES = ("room_shell", "shower_seat", "shower_mount", "shower_column", "vanity")
NAMES = dict(objects=["wheelchair", "shower_handle"], fixtures=list(FIXTURES),
             frames=[], regions=[], levels={}, places=[], postures=["floor", "wheelchair", "toilet", "shower_seat"],
             scene_states=["wheelchair", "toilet", "shower_seat"], tool_profiles=["standard", ScriptedRobot.PROFILE],
             obs_prefixes=["wheelchair.", "@liquid.", "door_bath."])
setups.register_names(NAMES)

# The pilot's wet patch represents an open fixed shower falling onto tile.
# This authored flow rate is only used if the robot opens the flow valve.
SHOWER_FLOW_L_S = 0.08
SUPPORT_QUERY_M = 0.004
SUPPORT_ROUNDOFF_M = 1e-6


class S04BlenderImages(BlenderImages):
    @staticmethod
    def _state(backend):
        from .devices.vessels import fit_dipper_water

        state = BlenderImages._state(backend)
        return fit_dipper_water(state, backend) if state else state

    def _view(self, backend):
        previous = self.av
        view = super()._view(backend)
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
        self._fixture_support_geoms = {name: [] for name in FIXTURES}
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
            if geom not in self.floor_geoms and body_id not in self.human and body_id not in self.robot_bodies:
                fixture = self._fixture_support_geoms.get(self.owner(body_id))
                if fixture is not None and (self.model.geom_contype[geom] or self.model.geom_conaffinity[geom]):
                    fixture.append(geom)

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
        for contact in self.data.contact[:self.data.ncon]:
            a, b = map(int, contact.geom)
            if b in self.floor_geoms:
                a, b = b, a
            if a in self.floor_geoms and b in self.provision_geoms and contact.dist <= 0.0:
                if mujoco.mj_geomDistance(self.model, self.data, a, b, 0.002, None) <= 0.0:
                    now.add(self.provision_geoms[b])
        self.scene_parts["shower_history"].observe_step(
            self, water_on=water_before or water_on, floor_dry=self._floor_dry(), grounded_supplies=now)

    _actor_static = None

    def _towel_actors(self):
        """Geoms whose contact means the towel is still held: the robot's (with what it holds) and the people's."""
        if self._actor_static is None:
            bodies = list(self.robot_bodies | self.human)
            self._actor_static = np.isin(self.model.geom_bodyid, bodies)
        return self._actor_static | self._rob

    def obs_keys(self):
        return sorted(set(super().obs_keys()) | set(setups.OBS_KEYS) | (set(TOWEL_KEYS) if self.towel is not None else set()))

    def obs(self, key):
        if key in TOWEL_KEYS and self.towel is not None:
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
                    for a, b in self.data.contact.geom[:self.data.ncon] if a >= 0 and b >= 0
                )
            return value
        return super().obs(key)

    def _supported(self, name):
        obj = self.objects[name]
        geoms = set(obj["geoms"])
        upward_force = 0.0
        force = np.zeros(6)
        for index, contact in enumerate(self.data.contact[:self.data.ncon]):
            a, b = map(int, contact.geom)
            nz = float(contact.frame[2])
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
            mujoco.mj_contactForce(self.model, self.data, index, force)
            upward_force += force[0] * nz
        if upward_force >= 0.5 * obj["mass"] * abs(self.model.opt.gravity[2]):
            return True
        if self.sleep:
            tree = self.model.body_treeid[obj["body"]]
            if tree >= 0 and self.data.tree_asleep[tree] >= 0:
                return self._sleeping_fixture_support(name, geoms)
        return False

    def _sleeping_fixture_support(self, name, geoms):
        """Follow resting provision contacts to a fixture when solver rows are absent."""
        seen = {name}
        while True:
            # The downward ray identifies a candidate, but its AABB gap does
            # not describe the contact. Verify geometry separately at each link.
            support, _ = self.support(name)
            fixture_geoms = self._fixture_support_geoms.get(support)
            if fixture_geoms is not None:
                return self._has_resting_support(geoms, fixture_geoms)
            if support not in setups.PROVISIONS or support in seen or self.robot.holds(support):
                return False
            lower = self.objects[support]
            speed = self.data.qvel[lower["dadr"]:lower["dadr"] + 6]
            if np.linalg.norm(speed[:3]) > setups.REST_LINEAR_M_S or np.linalg.norm(speed[3:]) > setups.REST_ANGULAR_RAD_S:
                return False
            if not self._has_resting_support(geoms, lower["geoms"]):
                return False
            seen.add(support)
            name, geoms = support, lower["geoms"]

    def _has_resting_support(self, geoms, support_geoms):
        """Check exact upward contact against stationary, eligible support geoms."""
        model, data = self.model, self.data
        witness, speed = np.empty(6), np.empty(6)
        for support in support_geoms:
            body = int(model.geom_bodyid[support])
            mujoco.mj_objectVelocity(model, data, mujoco.mjtObj.mjOBJ_BODY, body, speed, 0)
            if np.linalg.norm(speed[3:]) > setups.REST_LINEAR_M_S or np.linalg.norm(speed[:3]) > setups.REST_ANGULAR_RAD_S:
                continue
            for geom in geoms:
                if not ((model.geom_contype[support] & model.geom_conaffinity[geom])
                        or (model.geom_conaffinity[support] & model.geom_contype[geom])):
                    continue
                gap = mujoco.mj_geomDistance(model, data, support, geom, SUPPORT_QUERY_M, witness)
                if not -setups.REST_PENETRATION_M <= gap <= SUPPORT_ROUNDOFF_M:
                    continue
                # The witness must lie below this collider's centre. Inside
                # the support the ordered witness segment points backwards.
                if witness[2] >= data.geom_xpos[geom, 2]:
                    continue
                delta = witness[3:] - witness[:3]
                length = np.linalg.norm(delta)
                if length > 1e-9:
                    if np.copysign(1.0, gap) * delta[2] >= 0.7 * length:
                        return True
                else:
                    # Coincident witnesses have no direction. Check the normal
                    # of the same surface at the contact point from above.
                    origin = witness[:3] + [0.0, 0.0, SUPPORT_QUERY_M]
                    hit = np.empty(1, dtype=np.int32)
                    normal = np.empty(3)
                    distance = mujoco.mj_ray(model, data, origin, np.array([0.0, 0.0, -1.0]), None, True,
                                             int(model.geom_bodyid[geom]), hit, normal)
                    if hit[0] == support and abs(distance - SUPPORT_QUERY_M) <= SUPPORT_ROUNDOFF_M and normal[2] >= 0.7:
                        return True
        return False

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
    sim = World(model, data, bindings.make(model, lighting_mode, lights), bindings.frames(),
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
    images = opt["images"] or ("mujoco" if standin else "blender")
    if images == "blender":
        from roboaide.render import DEFAULT_RENDER_CACHE, presets

        cache = Path(opt["render_cache"] or DEFAULT_RENDER_CACHE).resolve()
        skins = resident.h.look(cache_dir=cache / "skin_uv")
        backend.scene_look = dict(backend.scene_look, skins={**backend.scene_look.get("skins", {}), **skins},
                                  machine=dict(cache_dir=str(cache), cache_gb=float(opt["render_cache_gb"]),
                                               device=opt["render_device"]))
        settings = presets.settings("agent", exposure=room.LIGHT_EXPOSURE, white_balance=None)     # auto exposure on (S01 limits)
        if opt["render_device"] == "cpu":
            settings["denoise_gpu"] = False
        backend.images = S04BlenderImages(look=backend.scene_look, settings=settings, lowres_settings=settings)
    elif images != "mujoco":
        from roboaide.harness.observe import IMAGE_BACKENDS

        backend.images = IMAGE_BACKENDS[images]()
    sleep = not standin if opt["sleep"] is None else bool(opt["sleep"])
    if sleep:
        backend.enable_sleep(5e-3, threads=int(opt["threads"]))
        room.allow_sleep(model)
    backend.info = dict(scene="s04", state=scene_state, setup=opt["setup"], robot=opt["robot"], standin_robot=standin,
                        sleep=sleep, threads=int(opt["threads"]) if sleep else 0, images=images,
                        n_body=int(model.nbody), n_geom=int(model.ngeom))
    return backend
