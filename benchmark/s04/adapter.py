"""Connect the S04 care bathroom (occupied wheelchair opening) to the benchmark."""

import numpy as np

from benchmark.s01.adapter import ResidentPort
from roboaide.behaviors import World
from roboaide.harness.backend import MujocoBackend, Registry
from roboaide.harness.stand_in import ScriptedRobot
from roboaide.render.agent_view import BlenderImages
from roboaide.robots import tool_layer

from . import bindings, room, setups
from .devices.shower import bind_shower
from .devices.towel import FlexTowel

FIXTURES = ("room_shell", "shower_seat", "shower_mount", "shower_column", "vanity")
NAMES = dict(objects=["wheelchair", "shower_handle"], fixtures=list(FIXTURES),
             frames=[], regions=[], levels={}, places=[], postures=["floor", "wheelchair", "toilet", "shower_seat"],
             scene_states=list(room.openings()), tool_profiles=["standard", ScriptedRobot.PROFILE],
             obs_prefixes=["wheelchair.", "@liquid.", "door_bath."])
NAMES["objects"].extend(setups.PROVISIONS)
NAMES["frames"].append(setups.SEATED_REFERENCE_FRAME)


class S04BlenderImages(BlenderImages):
    @staticmethod
    def _state(backend):
        from .devices.vessels import fit_dipper_water

        state = BlenderImages._state(backend)
        return fit_dipper_water(state, backend) if state else state

    def unresolved(self):
        return list((getattr(getattr(self.av, "br", None), "last_stat", None) or {}).get("unresolved", ()))


class S04Backend(MujocoBackend):
    towel = None

    def step(self):
        with self.shower.forces():
            super().step()
        if self.towel is not None:
            self.towel.step(self.dt)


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
    backend.shower = bind_shower(model, data)
    backend.towel = FlexTowel.bind(model, data)     # the cloth-task opening's flex towel (towel.py); None elsewhere
    if backend.towel is not None:
        # Preserve the hook's release timer across an interrupted episode.
        backend.scene_parts = {"flex_towel": backend.towel}
    backend.depth_threads = int(opt["depth_threads"])
    backend.scene_look = scene["look"]
    backend.light_time = opt["lighting_time"]
    backend.lamps_follow_look()                 # the rockers start on the side that lights each lamp as the look starts it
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
