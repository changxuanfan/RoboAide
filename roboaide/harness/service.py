"""Registered scene openings and their live devices."""
import importlib
import math
import re
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass

KEY = re.compile(r"([DX])(0[1-6])-(0[1-9]|[12][0-9]|30)")


@dataclass(frozen=True, slots=True)
class Opening:
    """Only actions that need code. The task YAML owns all initial settings."""

    prepare: Callable | None = None
    begin_capture: Callable | None = None
    calibrate_hand: bool = False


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
    openings = importlib.import_module(f"{package}.openings").OPENINGS
    try:
        return openings[key]
    except KeyError as exc:
        raise ValueError(f"unregistered opening {key!r}") from exc


def prepare(backend, init, realized):
    key = init["service"]
    opening = resolve(backend.scene_id, key)
    setup = dict(deepcopy(init.get("setup", {})), service=key, episode=int(realized.get("episode", 0)))
    if opening.prepare is not None:
        opening.prepare(backend, setup)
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
    opening = resolve(backend.scene_id, key)
    if opening.calibrate_hand:
        warm_g1(backend)
    if opening.begin_capture is not None:
        opening.begin_capture(backend, setup)


def capture_tick(backend):
    """Refresh visible instruments immediately after their device updates."""
    update = getattr(backend, "capture_devices", None)
    if update is not None:
        update()
