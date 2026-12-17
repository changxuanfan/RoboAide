"""Mount TV output surfaces on the artist meshes. Only private render copies change."""

import json
import math
from pathlib import Path


def _surface(parent, name, spec):
    import bpy

    x, y, z = spec["center"]
    if "radius" in spec:
        r = spec["radius"]
        points = [(x, y + r * math.cos(i * math.tau / 24), z + r * math.sin(i * math.tau / 24))
                  for i in range(24)]
    else:
        w, h = spec["size"]
        points = [(x, y + i * w / 2, z + j * h / 2) for i, j in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
    mesh = bpy.data.meshes.new(name)
    mesh.from_pydata(points, [], [tuple(range(len(points)))])
    mesh.update()
    obj = bpy.data.objects.new(name, mesh)
    parent.users_collection[0].objects.link(obj)
    obj.parent = parent
    obj.visible_shadow = False
    mat = bpy.data.materials.new(name)
    mat.use_nodes = True
    bsdf = mat.node_tree.nodes.get("Principled BSDF")
    bsdf.inputs["Base Color"].default_value = (0.005, 0.008, 0.012, 1)
    mat["emit_max"] = 4.0
    mesh.materials.append(mat)
    return obj


def _bedroom(look, h_objs):
    """Register only loaded S01 picture plates, including prefixed apartment copies.

    The picture is a single +X-facing quad. The status stripe sits just in
    front of it. The standby lens is on the bottom bezel, whose front is
    3.65 mm ahead of the picture, 287 to 309 mm below the screen centre.
    """
    layout = Path(__file__).resolve().parents[2] / "benchmark" / "s01" / "data" / "gl_devices.json"
    if not layout.is_file():
        return
    specs = json.loads(layout.read_text())
    for i, asset in enumerate(look.get("assets", [])):
        body = asset["body"]
        if asset.get("object") != "tv_screen" or not body.endswith("tv_screen_screen"):
            continue
        picture = next((o for o in h_objs[i] if o.type == "MESH" and o.name.split(".")[0] == "picture"), None)
        if picture is None:
            continue
        prefix = body.removesuffix("tv_screen_screen")
        for key, props in (("text:tv_osd", dict(text=dict(size=(600, 100), fg=(1, 1, 1, 1),
                                                          bg=(0.02, 0.045, 0.08, 1), px=0.53),
                                                emit=1.5, hide_when_empty=True)),
                           ("emission:tv_led", dict(emit=4.0))):
            name = prefix + key.split(":")[1]
            targets = look.setdefault("targets", {})
            if name not in targets and specs.get(key):
                obj = _surface(picture.parent, "s01_" + name, specs[key][0])
                h_objs[i].append(obj)
                targets[name] = [dict(body=body, object=obj.name, **props)]


def _face(obj, y, width, bottom, height):
    # Viewed from +Y, text advances towards -X. Leave the source mesh untouched.
    mesh = obj.data.copy()
    obj.data = mesh
    mesh.clear_geometry()
    w = width / 2
    mesh.from_pydata([(w, y, bottom), (-w, y, bottom), (-w, y, bottom + height), (w, y, bottom + height)],
                     [], [(0, 1, 2, 3)])
    mesh.update()


def _lounge(look, h_objs):
    """Repair the single wall-mounted panel in a room or the apartment."""
    for i, asset in enumerate(look.get("assets", [])):
        if asset.get("object") != "tv_wall_55" or asset.get("part") != "tv" or not h_objs[i]:
            continue
        for obj in h_objs[i]:
            if obj.type != "MESH":
                continue
            mats = [slot.material for slot in obj.material_slots if slot.material]
            if any(mat.name.split(".")[0] == "tv_screen" for mat in mats):
                _face(obj, .0705, 1.220, .754, .696)
            elif any(mat.name.split(".")[0] == "tv_osd_mat" for mat in mats):
                _face(obj, .071, 1.150, .768, .071875)
        for group in look.get("targets", {}).values():
            for entry in group if isinstance(group, list) else [group]:
                if entry.get("body") != asset["body"]:
                    continue
                pattern = entry.get("object", "")
                if pattern == "screen":
                    entry.update(flip_u=True)
                elif pattern.startswith("tv_osd_text"):
                    entry.update(flip_u=True, hide_when_empty=True,
                                 text=dict(size=[1536, 96], px=.65, fg=[1., 1., 1., 1.], bg=[.015, .020, .030, 1.]))


def prepare_tv(look, h_objs):
    assets = {a.get("object") for a in look.get("assets", [])}
    if "tv_screen" in assets:
        _bedroom(look, h_objs)
    if "tv_wall_55" in assets:
        _lounge(look, h_objs)
