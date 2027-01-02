"""Place published objects in any scene, before model compilation."""

import re
from copy import deepcopy

from robocare.layout.placements import instance_name
from robocare.layout.rows import RowScene
from robocare.physics.asset import Asset


def _names(text, kind):
    return set(re.findall(r"<" + kind + r'\b[^>]*?\bname="([^"]+)"', text))


def _mesh_delta(current, meshes):
    existing = _names(current, "mesh")
    return "".join(
        tag for tag, name in re.findall(r'(<mesh\b[^>]*?\bname="([^"]+)"[^>]*/>)', meshes) if name not in existing
    )


def place(scene, objects):
    """Attach a batch in local metres. Leave authored objects and their iteration order intact."""
    if not objects:
        return
    from .components import components
    from .surfaces import mounts

    xml = scene["scene"] if isinstance(scene.get("scene"), dict) else scene
    layout = RowScene()
    rows, frames, targets = [], {}, {}
    for spec in deepcopy(list(objects)):
        name = instance_name(spec)
        asset = spec["object"]
        if (
            name in layout.used
            or name in scene.get("used", {})
            or name in scene.get("info", {})
            or name in scene.get("reserved_instances", ())
        ):
            raise ValueError(f"Duplicate instance: {name}")
        obj = Asset(asset)
        if spec.get("fixed"):
            obj.free_roots = {
                r["bind"]["free_qpos"].removeprefix("{P}").removesuffix("_free")
                for r in obj.meta.get("bindings", ())
                if r["type"] == "ThreadedCap"
            }
        layout.add(dict(spec, object=obj, name=name, fixed=spec.get("fixed", False)))
        components(layout, spec, name, rows, frames, targets)
        if spec.get("bindings") or spec.get("frames"):
            from benchmark.common import templates

            extra, points = templates(spec, name)
            rows.extend(extra)
            frames.update(points)
    names = [row["name"] for row in rows]
    if len(names) != len(set(names)) or set(names).intersection(
        row["name"] for row in scene.get("placed", ([], {}))[0]
    ):
        raise ValueError("Duplicate device in object placements")
    occupied = _names(xml["world"], "body") & _names(layout.world, "body")
    if occupied:
        raise ValueError(f"Object body already present: {sorted(occupied)}")
    look = scene["look"]
    if targets.keys() & look.get("targets", {}).keys():
        raise ValueError("Duplicate object display target")
    xml["assets"] += _mesh_delta(xml["assets"], layout.mesh)
    for key in ("world", "contact", "equality", "actuator"):
        xml[key] = xml.get(key, "") + getattr(layout, key)
    look["assets"].extend(layout.looks)
    if targets:
        look.setdefault("targets", {}).update(targets)
    mounts(look, layout.used)
    scene.setdefault("used", {}).update(layout.used)
    scene.setdefault("info", {}).update(layout.info)
    stored, points = scene.setdefault("placed", ([], {}))
    stored.extend(rows)
    points.update(frames)
    scene.setdefault("instances", set()).update(layout.used)
    # Register exact body ownership. A prop may share a prefix with a resident
    # or another object and a single asset can have several detachable roots.
    bodies = scene.setdefault("instance_bodies", {})
    for name, asset in layout.used.items():
        bodies.update({f"{name}_{part}": name for part in asset.meta["bodies"]})


def bind(scene, original):
    """Add local ports after the room's own wiring. Never retain a second writer."""
    if "placed" not in scene:
        return original
    rows, frames, fields = original
    added, points = deepcopy(scene["placed"])
    if points.keys() & frames.keys():
        raise ValueError("Object frame conflicts with room wiring")
    # A portable lamp or curtain contributes to the local lighting field.
    zones = fields.get("light", {}).get("zones", ["room"])
    if "room" not in zones:
        for row in added:
            levels = row.get("params", {}).get("zones", {})
            if "room" in levels:
                levels[zones[0]] = levels.pop("room")
    return [*rows, *added], {**frames, **points}, fields


def group(objects, rooms):
    """HOME placements use the same local coordinates and an explicit room."""
    grouped = {}
    for obj in objects or ():
        room = obj.get("room")
        if room not in rooms:
            raise ValueError(f"Choose a room in {rooms} for {obj.get('object')!r}, got {room!r}")
        grouped.setdefault(room, []).append(obj)
    return grouped


def connect(module, model, data, scene, context):
    return bind(scene, module.bind(model, data, scene, context))
