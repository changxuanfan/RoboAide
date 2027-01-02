"""Translate one public evaluation into the same options as the CLI."""

from . import config
from .timing import timeout_seconds

_FIELDS = {
    "model": {"provider", "name", "effort"},
    "machine": {"parallel", "threads", "gpu"},
    "render": {"realtime"},
    "recording": {"debug"},
}


def _check_keys(where, data, allowed):
    if not isinstance(data, dict):
        raise ValueError(f"{where} must be a mapping")
    extra = sorted(data.keys() - allowed)
    if extra:
        raise ValueError(f"Unknown {where} settings: {', '.join(extra)}")


def _text(key, value):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} requires a nonempty string")
    return value.strip()


def defaults(raw):
    _check_keys("evaluation", raw, set(_FIELDS) | {"tasks", "name", "timeout_s"})
    for section, allowed in _FIELDS.items():
        _check_keys(section, raw.get(section, {}), allowed)
    options = {}
    for key in ("tasks", "name"):
        if key in raw:
            options[key] = _text(key, raw[key])
    if "timeout_s" in raw:
        options["timeout"] = timeout_seconds(raw["timeout_s"])
    model = raw.get("model", {})
    if "provider" in model:
        if model["provider"] not in config.HARNESSES:
            raise ValueError(f"model.provider must be one of {config.HARNESSES}")
        options["provider"] = model["provider"]
    if "name" in model:
        options["model"] = _text("model.name", model["name"])
    if "effort" in model:
        value = model["effort"]
        if value is not None and not isinstance(value, str):
            raise ValueError("model.effort must be text or null")
        options["effort"] = (value or "").strip() or "auto"
    machine = raw.get("machine", {})
    for key, flag in (("parallel", "jobs"), ("threads", "threads")):
        if key in machine:
            n = machine[key]
            if n != "auto" and (type(n) is not int or n < 1):
                raise ValueError(f"machine.{key} must be auto or a positive integer")
            if key == "threads" and n != "auto":
                config.acceleration.pool_helpers(n)
            options[flag] = str(n)
    if "gpu" in machine:
        g = machine["gpu"]
        if g != "auto":
            cards = g if isinstance(g, list) else [g]
            if not cards or any(type(i) is not int or i < 0 for i in cards) or len(set(cards)) != len(cards):
                raise ValueError("machine.gpu requires auto or distinct nonnegative device indices")
            options["gpu"] = cards
    for group, key in (("render", "realtime"), ("recording", "debug")):
        if key in raw.get(group, {}):
            value = raw[group][key]
            if type(value) is not bool:
                raise ValueError(f"{group}.{key} must be true or false")
            options[key] = value
    return options
