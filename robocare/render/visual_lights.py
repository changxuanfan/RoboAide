"""Convert edited room lights and body-local fixtures to Lumen packet bindings."""

import math

import numpy as np

from .lumen_scene import poses


def _transform(light):
    # The forward axis of a UE light is +X. Build a right-handed local
    # basis in simulation coordinates before applying the standard UE flip.
    forward = np.array(light.get("dir", [0, 0, -1]), float)
    position = np.array(light["pos"], float)
    if forward.shape != (3,) or position.shape != (3,) or not np.isfinite([position, forward]).all():
        raise ValueError(f"Invalid light vectors for {light['name']}")
    length = np.linalg.norm(forward)
    if not length:
        raise ValueError(f"Zero light direction for {light['name']}")
    forward /= length
    side = np.cross([0, 0, 1], forward)
    if np.linalg.norm(side) < 1e-8:
        side = np.cross(forward, [1, 0, 0]) * np.sign(forward[2])
    side /= np.linalg.norm(side)
    matrix = np.eye(4)
    matrix[:3, :3] = np.column_stack((forward, side, np.cross(forward, side)))
    matrix[:3, 3] = position
    return matrix


def _bind(recipe, light, parents, previous=None, *, fixture=False):
    table = recipe["bindings"]
    channels = table["channels"]
    key, kind = light["name"], light["type"]
    if kind not in {"AREA", "SPOT", "POINT", "SUN"}:
        raise ValueError(f"Unknown light type for {key}: {kind}")
    watts = float(light["power"])
    color = light.get("color", [1, 1, 1])
    size = light.get("size", 0.12)
    options = {}
    if isinstance(size, (list, tuple)):
        if len(size) != 2 or not math.isfinite(size[1]) or size[1] <= 0:
            raise ValueError(f"Invalid area dimensions for {key}")
        if kind == "AREA":
            options["height"] = size[1]
        size = size[0]
    if kind == "SPOT":
        cone, blend = light.get("spot", 70), light.get("blend", 0.4)
        if not (0 < cone < 180 and 0 <= blend <= 1):
            raise ValueError(f"Invalid cone or blend for {key}")
        options.update(spot=cone, blend=blend)
    if not math.isfinite(watts) or watts < 0 or not math.isfinite(size) or size <= 0:
        raise ValueError(f"Invalid power or size for {key}")
    if len(color) != 3 or any(not math.isfinite(x) or x < 0 for x in color):
        raise ValueError(f"Invalid color for {key}")
    matrix = _transform(light)
    if parent := light.get("parent"):
        if parent not in parents:
            raise ValueError(f"Light {key} is attached to missing body {parent}")
        table["light_parents"][key] = ["body", parents[parent], matrix.tolist()]
    else:
        table["light_parents"].pop(key, None)
    factor = light.get("on", 1)
    if not math.isfinite(factor) or factor < 0:
        raise ValueError(f"Invalid initial power factor for {key}")
    power = watts * factor
    if previous is not None:
        old, source = previous
        if source.get("on", 1) == factor:
            # Keep an initially switched-off bulb off even when its rating changes.
            power = watts * old[4] / source["power"] if source["power"] else power
    if kind != "SUN":
        bound = False
        for links in channels.values():
            for entry in links:
                if entry["kind"] == "light" and entry["ref"] == key:
                    entry["watts"] = watts
                    bound = True
        if not bound and previous is None:
            channel = light.get("channel", key)
            channels.setdefault(channel, []).append(dict(kind="light", ref=key, watts=watts))
    result = [key, kind, poses(matrix[None])[0].tolist(), color, 0 if fixture else power, size]
    if options:
        result.append(options)
    return result


def fixture(recipe, asset, row, metadata, info):
    from .object_visuals import object_lights

    lights = recipe["scene"]["lights"]
    channels = recipe["bindings"]["channels"]
    for light in object_lights(asset, metadata, info):
        if any(old[0] == light["name"] for old in lights):
            continue
        if any(link["kind"] == "light" for link in channels.get(light["channel"], ())):
            continue
        lights.append(_bind(recipe, light, {asset["body"]: row}, fixture=True))


def _lights(profile):
    lights = {}
    for light in profile["lights"]:
        if light.get("portal") and lights.get(light["name"]) == light:
            continue
        if light["name"] in lights:
            raise ValueError(f"Duplicate light name {light['name']}")
        lights[light["name"]] = light
    if sun := profile.get("sun"):
        if "sun" in lights or "strength" not in sun or "dir" not in sun:
            raise ValueError("Use one sun declaration with strength and dir")
        lights["sun"] = dict(sun, name="sun", type="SUN", pos=[0, 0, 0], power=sun["strength"])
    return lights


def update(recipe, original, request, parents):
    before, after = _lights(original), _lights(request)
    table = recipe["bindings"]
    current = {entry[0]: entry for entry in recipe["scene"]["lights"]}
    for key in before.keys() - after.keys():
        current.pop(key, None)
        table["light_parents"].pop(key, None)
        for channel, links in list(table["channels"].items()):
            links[:] = [e for e in links if e["kind"] != "light" or e["ref"] != key]
            if not links:
                del table["channels"][channel]
    for key, light in after.items():
        source = before.get(key)
        if source == light:
            if (parent := light.get("parent")) and key not in table["light_parents"]:
                if parent not in parents:
                    raise ValueError(f"Remove or retarget light {key} attached to missing body {parent}")
                table["light_parents"][key] = ["body", parents[parent], _transform(light).tolist()]
            continue
        if light.get("portal") or (source and source.get("portal")):
            raise ValueError(f"Sky portal {key} is fixed by the environment")
        if source:
            supported = {"type", "pos", "dir", "color", "power", "on", "parent", "size", "strength", "spot", "blend"}
            changed = {k for k in source.keys() | light.keys() if source.get(k) != light.get(k)}
            if changed - supported:
                raise ValueError(f"Unsupported fields for light {key}: {sorted(changed - supported)}")
        previous = (current[key], source) if source else None
        current[key] = _bind(recipe, light, parents, previous)
    recipe["scene"]["lights"] = list(current.values())
