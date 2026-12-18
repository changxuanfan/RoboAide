"""Registered scene openings and their live devices."""
import importlib
import math
import re
from copy import deepcopy

KEY = re.compile(r"([DX])(0[1-6])-(0[1-9]|[12][0-9]|30)")


def scene_for(key):
    match = KEY.fullmatch(key)
    if not match or (match[1] == "X" and int(match[3]) > 10):
        raise ValueError(f"unknown service {key!r}")
    return "home" if match[1] == "X" else "s" + match[2]


def resolve(scene, key):
    from .task import SCENES
    if scene_for(key) != scene:
        raise ValueError(f"{key} cannot be used in scene {scene}")
    origin = "s" + key[1:3]
    package = SCENES[origin].rsplit(".", 1)[0]
    return importlib.import_module(f"{package}.services.{key.lower().replace('-', '_')}")


def prepare(backend, init, realized):
    key = init["service"]
    mod = resolve(backend.scene_id, key)
    setup = dict(deepcopy(init.get("setup", {})), service=key, episode=int(realized.get("episode", 0)))
    if hasattr(mod, "prepare"):
        mod.prepare(backend, setup)
    if "settle_s" in setup:
        t = float(setup["settle_s"])
        if not math.isfinite(t) or t < 0:
            raise ValueError(f"invalid settle time for {key}")
    return setup


def warm_g1(backend):
    """The first hand read fixes the G1 finger calibration at the current pose."""
    robot = getattr(backend, "robot", None)
    if getattr(getattr(robot, "rob", None), "name", None) == "g1":
        read = getattr(robot, "_ee_world", None)
        if callable(read):
            read()


def begin(backend, init, setup):
    """Finish the settled opening before the first tool call."""
    key = init["service"]
    if setup.get("service") != key:
        raise ValueError("Opening does not match the registered service")
    if key in {"D01-20", "D01-30", "D03-16", "D03-19", "D03-23"}:
        warm_g1(backend)
    if key in {"D02-01", "X01-02", "X02-09", "X03-06"}:
        resolve(backend.scene_id, key).begin_capture(backend, setup)


def capture_tick(backend):
    """Refresh visible instruments immediately after their device updates."""
    update = getattr(backend, "capture_devices", None)
    if update is not None:
        update()
