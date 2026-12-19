"""Instrument surfaces specified in each asset's local body frame."""
import json
from copy import deepcopy
from pathlib import Path

_DISPLAYS = json.loads((Path(__file__).parent / "data" / "displays.json").read_text(encoding="utf-8"))


def mounts(look, instances):
    for name, obj in instances.items():
        for key, parts in _DISPLAYS.get(obj.name, {}).items():
            kind, suffix = key.split(":", 1)
            channel = f"{kind}:{name}{suffix}"
            look.setdefault("object_displays", {})[channel] = [dict(deepcopy(p), body=f"{name}_{p['body']}") for p in parts]


_FACES = {
    "oven_builtin": ("display", "housing", "display", 256),
    "microwave_builtin": ("display", "housing", "display", 320),
    "fridge_freezer_integrated": ("display", "housing", "display_face", 420),
    "rice_bin_lever": ("counter", "body", "counter_digits", 224),
}


def display_targets(targets, asset, name):
    if asset in _FACES:
        channel, body, face, width = _FACES[asset]
        fg = [1., .5, .1, 1.] if asset in ("oven_builtin", "microwave_builtin") else [.78, .92, 1., 1.]
        targets[f"{name}_{channel}"] = [dict(body=f"{name}_{body}", object=face, flip_u=channel == "display",
                                              emit=1., text=dict(size=[width, 96], fg=fg, bg=[.01, .01, .01, 1.]))]


def instruments(row):
    """Common names shared by original placements and newly instantiated appliances."""
    channels = {"FridgeFreezer": {"light": "interior_light", "display": "display"},
                "Dishwasher": {"led": "program_led"},
                "MicrowaveOven": {"lamp": "cavity_lamp", "display": "display"}}
    for role, suffix in channels.get(row["type"], {}).items():
        row["bind"].setdefault(role, f'{row["name"]}_{suffix}')
