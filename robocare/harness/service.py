"""Registered scene openings and their live devices."""

import importlib
import math
from collections.abc import Callable
from copy import deepcopy
from dataclasses import dataclass
from functools import partial

from robocare.catalog import services

_SCENES = dict(services())


@dataclass(frozen=True, slots=True)
class Opening:
    """Only actions that need code. The task YAML owns all initial settings."""

    prepare: Callable | None = None
    begin_capture: Callable | None = None
    calibrate_hand: bool = False


@dataclass(frozen=True, slots=True)
class OpeningSpec:
    """Import paths relative to the room's openings package, or absolute for shared hooks."""

    prepare: str | None = None
    begin_capture: str | None = None
    calibrate_hand: bool = False
    args: tuple = ()

    def load(self, package):
        def hook(path):
            if path is None:
                return None
            module, name = path.rsplit(".", 1)
            fn = getattr(importlib.import_module(module, package), name, None)
            if not callable(fn):
                raise ValueError(f"Invalid opening hook {path!r} in {package}")
            return fn

        prepare = hook(self.prepare)
        if self.args:
            prepare = partial(prepare, *self.args)
        return Opening(prepare, hook(self.begin_capture), self.calibrate_hand)


def scene_for(key):
    try:
        return _SCENES[key]
    except KeyError as exc:
        raise ValueError(f"unknown service {key!r}") from exc


def resolve(scene, key):
    from .task import SCENES

    if scene_for(key) != scene:
        raise ValueError(f"{key} cannot be used in scene {scene}")
    package = SCENES[scene].rsplit(".", 1)[0]
    module = importlib.import_module(f"{package}.openings")
    try:
        spec = module.OPENINGS[key]
    except KeyError as exc:
        raise ValueError(f"unregistered opening {key!r}") from exc
    return spec if isinstance(spec, Opening) else spec.load(module.__name__)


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
