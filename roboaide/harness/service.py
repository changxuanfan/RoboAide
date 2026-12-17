"""Load a registered scene's private, deterministic service observer.

Only a reviewed design key can select a module. The setup is applied before
settling. Observers see the settled opening and then one completed physics tick
at a time. Force drivers and grading receipts never enter this package.
"""
import importlib
import math
import re
from copy import deepcopy

KEY = re.compile(r"([DX])(0[1-6])-(0[1-9]|[12][0-9]|30)")
PREFIX = "@service."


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
    mod = importlib.import_module(f"{package}.services.{key.lower().replace('-', '_')}")
    if not callable(getattr(mod, "begin", None)):
        raise ValueError(f"{key} has no service observer")
    return mod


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


def begin_capture(backend, init, setup):
    """Install the environment part of a settled request, never its scoring observer."""
    key = init["service"]
    if not getattr(backend, "capture_only", False) or setup.get("service") != key:
        raise ValueError("Expected a matching capture-only opening")
    module = resolve(backend.scene_id, key)
    start = getattr(module, "begin_capture", None)
    if key in {"D02-01", "X01-02", "X02-09", "X03-06"} and not callable(start):
        raise ValueError(f"Capture is missing the environment hook for {key}")
    backend.service = None
    if start is not None:
        start(backend, setup)


def capture_tick(backend):
    """After simulation and before scene-specific post-step hooks, update live outputs only."""
    update = getattr(backend, "capture_devices", None)
    if update is not None:
        update()


def begin(backend, init, setup):
    if getattr(backend, "capture_only", False):
        return begin_capture(backend, init, setup)
    key = init["service"]
    monitor = resolve(backend.scene_id, key).begin(backend, setup)
    monitor.sample(backend)
    if not {"complete", "unsafe"} <= monitor.readings.keys():
        raise ValueError(f"missing service readings for {key}")
    if not isinstance(monitor.state, dict) or not callable(getattr(monitor, "restore", None)):
        raise TypeError(f"service {key} needs checkpoint state and restore()")
    backend.service = monitor
    return monitor
