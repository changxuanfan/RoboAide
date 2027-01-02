"""Names in a placement list, shared by task validation and model assembly."""

import re


def instance_name(row):
    if not isinstance(row, dict):
        raise ValueError("An object placement must be a mapping")
    asset = row.get("object")
    name = row.get("name", asset)
    if not all(isinstance(k, str) and re.fullmatch(r"[A-Za-z0-9_-]+", k) for k in (name, asset)):
        raise ValueError(f"Invalid object or instance name: {asset!r}, {name!r}")
    return name


def placement_names(scene, objects, prefixes=None):
    """Return movable instance names in the destination namespace, without loading any assets."""
    if objects is not None and not isinstance(objects, (list, tuple)):
        raise ValueError("Object placements must be a list")
    names, seen = [], set()
    for row in objects or ():
        name = instance_name(row)
        if prefixes is None:
            if row.get("room", scene) != scene:
                raise ValueError(f"Object belongs to another room: {row['room']!r}")
        else:
            room = row.get("room")
            if not isinstance(room, str) or room not in prefixes:
                raise ValueError(f"Choose a room in {tuple(prefixes)} for {name!r}, got {room!r}")
            name = prefixes[room] + name
        if name in seen:
            raise ValueError(f"Duplicate instance: {name}")
        seen.add(name)
        if not row.get("fixed"):
            names.append(name)
    return names
