"""Instrument surfaces specified in each asset's local body frame."""

import json
from copy import deepcopy
from pathlib import Path

# Some packs predate object-local portable definitions. An authored block
# replaces its entire fallback, even when deliberately empty.
_LEGACY = json.loads((Path(__file__).parent / "data" / "components.json").read_bytes())


def definition(asset):
    return asset.meta.get("portable", _LEGACY.get(asset.name, {}))


def _parts(name, parts):
    return [dict(deepcopy(p), body=f"{name}_{p['body']}") for p in parts]


def mounts(look, instances):
    for name, obj in instances.items():
        for key, parts in definition(obj).get("displays", {}).items():
            kind, suffix = key.split(":", 1)
            channel = f"{kind}:{name}{suffix}"
            displays = look.setdefault("object_displays", {})
            if channel in displays:
                raise ValueError(f"Duplicate display mount {channel}")
            displays[channel] = _parts(name, parts)


def display_targets(targets, asset, name, *, portable=False):
    data = definition(asset)
    for key in ("targets", "screens") if portable else ("screens",):
        for suffix, parts in data.get(key, {}).items():
            channel = f"{name}_{suffix}"
            if channel in targets:
                raise ValueError(f"Duplicate object display target {channel}")
            targets[channel] = _parts(name, parts)


def instruments(row):
    """Common names shared by original placements and newly instantiated appliances."""
    channels = {
        "FridgeFreezer": {"light": "interior_light", "display": "display"},
        "Dishwasher": {"led": "program_led"},
        "MicrowaveOven": {"lamp": "cavity_lamp", "display": "display"},
    }
    for role, suffix in channels.get(row["type"], {}).items():
        row["bind"].setdefault(role, f"{row['name']}_{suffix}")
