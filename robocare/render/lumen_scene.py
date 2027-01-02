"""Live Lumen transforms and device channels. Uses only the baked actor graph and simulation arrays."""

import hashlib
import json
import math
from collections import defaultdict, deque
from copy import deepcopy
from functools import lru_cache
from pathlib import Path

import numba
import numpy as np
from PIL import Image

from . import liquid_geometry, water_fx
from .resident_detail import kabsch

FLIP = np.array([1.0, -1.0, 1.0])


def poses(m):
    """Matrices to UE centimetres and Rotators. Handle vertical and mirrored actors."""
    a = m[:, :3, :3]
    scale = np.linalg.norm(a, axis=1)
    scale[np.linalg.det(a) < 0] *= -1
    r = a / np.where(scale[:, None, :], scale[:, None, :], 1.0) * FLIP * FLIP[:, None]
    h = np.hypot(r[:, 0, 0], r[:, 1, 0])
    pole = h < 1e-7
    pitch = np.arctan2(r[:, 2, 0], h)
    yaw = np.where(pole, np.arctan2(-r[:, 0, 1], r[:, 1, 1]), np.arctan2(r[:, 1, 0], r[:, 0, 0]))
    roll = np.where(pole, 0, np.arctan2(-r[:, 2, 1], r[:, 2, 2]))
    return np.column_stack((m[:, :3, 3] * FLIP * 100, np.degrees(np.column_stack((pitch, yaw, roll))), scale))


def adjustment(entry, v):
    result = np.eye(4)
    mode = entry["value"]
    if mode == "tank_depth":
        result[2, 2] = max(0.0001, (v - 0.024) / 0.23)
        result[2, 3] = 0.024 * (1 - result[2, 2])
    elif mode.startswith("scale_"):
        axis = "xyz".index(mode[-1])
        result[axis, axis] = max(v, 1e-4)
    elif mode.startswith("rot_"):
        axis = "xyz".index(mode[-1])
        i, j = (axis + 1) % 3, (axis + 2) % 3
        angle = -math.radians(v - entry["rest"]) * entry["sign"]
        result[i, i] = result[j, j] = math.cos(angle)
        result[i, j], result[j, i] = -math.sin(angle), math.sin(angle)
        pivot = np.array(entry["pivot"])
        result[:3, 3] = pivot - result[:3, :3] @ pivot
    return result


def _skin_uv(faces, uv, count):
    """Keep distinct texture corners at a seam while sharing the original smooth normals."""
    tex = np.zeros((count, 2))
    corners = faces.ravel()
    tex[corners] = uv
    seams = np.flatnonzero((tex[corners] != uv).any(axis=1))
    split = None
    if len(seams):
        # Share a duplicate across all triangles on the same UV island.
        _, first, inverse = np.unique(
            np.column_stack((corners[seams], uv[seams])), axis=0, return_index=True, return_inverse=True
        )
        indices = np.concatenate((np.arange(count), corners[seams[first]]))
        remapped = np.array(faces, dtype="<i4", copy=True)
        remapped.ravel()[seams] = count + inverse.ravel()
        tex = np.concatenate((tex, uv[seams[first]]))
        split = indices, remapped
    tex[:, 1] = 1 - tex[:, 1]
    return tex, split


@numba.njit(cache=True, boundscheck=True)
def _vertex_normals(xyz, triangles):
    """Accumulate area-weighted normals in face order, without expanded corner arrays."""
    normals = np.zeros_like(xyz)
    for i in range(len(triangles)):
        a, b, c = triangles[i]
        ux = xyz[b, 0] - xyz[a, 0]
        uy = xyz[b, 1] - xyz[a, 1]
        uz = xyz[b, 2] - xyz[a, 2]
        vx = xyz[c, 0] - xyz[a, 0]
        vy = xyz[c, 1] - xyz[a, 1]
        vz = xyz[c, 2] - xyz[a, 2]
        for v in (a, b, c):
            normals[v, 0] += uy * vz - uz * vy
            normals[v, 1] += uz * vx - ux * vz
            normals[v, 2] += ux * vy - uy * vx
    return normals


def mesh_data(vertices, tri, uv=None, split=None):
    tri = np.asarray(tri, dtype="<i4")
    xyz = np.asarray(vertices, dtype=float)
    normals = _vertex_normals(xyz, tri)
    lengths = np.sqrt(np.einsum("ij,ij->i", normals, normals))
    normals /= np.maximum(1e-15, lengths)[:, None]
    if split is not None:
        indices, tri = split
        xyz, normals = xyz.take(indices, axis=0), normals.take(indices, axis=0)
    if uv is None:
        uv = np.zeros((len(xyz), 2))
    return xyz * (FLIP * 100), normals * FLIP, uv, tri


# The toilet's visibility channels distinguish clear, yellow and murky water.
# Give each a separate translucent mesh so simultaneous liquids keep their own tint.
_TINTS = {
    "urine": ("YellowWater", [0.58, 0.38, 0.03, 0.31]),
    "wash_water": ("WashWater", [0.18, 0.14, 0.09, 0.44]),
    "oil": ("Oil", [0.52, 0.20, 0.025, 0.48]),
    "detergent": ("Detergent", [0.04, 0.28, 0.38, 0.52]),
}


class DoorViewer:
    """Recreate the two exposed lens faces outside the solid door and metal caps."""

    def __init__(self, base, row, fabric, glass):
        self.row = row
        self.last = None
        self.meshes = {}
        # The source model places the two metal caps at +4 and -59 mm.
        # The original 5 mm radius lenses sit underneath both opaque caps.
        # A 6 mm stand-off and 17 mm outer radius clear the simplified
        # metal in the imported mesh on both faces of the door.
        for name, source, section in (
            ("EntryRim", fabric, [(17, -11), (17, -1.2), (15.8, -0.25), (14, 0.15), (7, 0.15), (5.1, 0.15), (5, 0.05)]),
            ("EntryBacking", fabric, [(5.1, 0.06), (0, 0.06)]),
            ("EntryLens", glass, [(5, 0.16), (4, 0.47), (2, 0.65), (0, 0.72)]),
        ):
            base["instances"][name] = base["instances"].get(source, source)
            base["objects"][name] = None
            if source == glass:
                base["translucent"].append(name)
                base.setdefault("liquid_tints", {})[name] = [0.18, 0.38, 0.55, 0.38]
            pieces = []
            for side, cap in [(1, 0.010), (-1, -0.065)]:
                angles = np.arange(48) * (2 * np.pi / 48)
                circles = np.column_stack((np.cos(angles), np.zeros(48), np.sin(angles)))
                xyz = np.concatenate([circles * (r / 1000) + [0, cap + side * dy / 1000, 1.5] for r, dy in section])
                faces = []
                for j in range(len(section) - 1):
                    for k in range(48):
                        a, b = j * 48 + k, j * 48 + (k + 1) % 48
                        faces.append((a, a + 48, b))
                        if section[j + 1][0]:
                            faces.append((a + 48, b + 48, b))
                tri = np.asarray(faces, np.int32)
                pieces.append((xyz, tri if side > 0 else tri[:, ::-1]))
            self.meshes[name] = pieces

    def update(self, frame, changes):
        i = self.row
        pose = (frame["bhide"][i], frame["bpos"][i].tobytes(), frame["bmat"][i].tobytes())
        if pose == self.last:
            return
        self.last = pose
        rotation = frame["bmat"][i].reshape(3, 3)
        for name, pieces in self.meshes.items():
            changes[name] = (
                [] if pose[0] else [mesh_data(v @ rotation.T + frame["bpos"][i], faces.copy()) for v, faces in pieces]
            )


def _door_viewer(base, assets, table, folder):
    row = next(
        (
            i
            for i, a in enumerate(assets)
            if a.get("body") == "shell_front_door_leaf" and a.get("object") == "door_entry" and a.get("part") == "leaf"
        ),
        None,
    )
    if row is None or "Water" not in table["liquids"]:
        return None
    labels = json.loads((folder / "lumen-meta.json").read_bytes())["actors"]
    fabric = next((k for k, name in labels if name == "asset_towel_hung_blue_towel"), None)
    if fabric is not None:
        return DoorViewer(base, row, fabric, table["liquids"]["Water"])


def _garment(base, model, folder):
    """Use the live flex triangles for the fallen shirt, independent of the resident skins."""
    for i in range(getattr(model, "nflex", 0)):
        import mujoco

        if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, i) or "").rsplit("/", 1)[-1] != "wet_garment":
            continue
        if model.flex_dim[i] != 2:
            raise ValueError("Expected a triangular wet garment")
        labels = json.loads((folder / "lumen-meta.json").read_bytes())["actors"]
        # The standalone living room has no bathroom towel. Its folded
        # shirt also supplies a single fabric slot for the procedural mesh.
        # Prefer the original parent in HOME, regardless of actor order.
        fabric = {name: k for k, name in labels}
        source = fabric.get("asset_towel_hung_blue_towel") or fabric.get("asset_pouf_shirt_body")
        if source is None:
            raise ValueError("Wet garment requires a towel or folded shirt material in the Lumen pack")
        instances = base.setdefault("instances", {})
        actor = "WetGarment"
        instances[actor] = instances.get(source, source)
        base["objects"][actor] = None
        start, n = int(model.flex_vertadr[i]), int(model.flex_vertnum[i])
        offset, length = int(model.flex_elemdataadr[i]), 3 * int(model.flex_elemnum[i])
        tri = model.flex_elem[offset : offset + length].reshape(-1, 3).copy()
        if tri.min() < 0 or tri.max() >= n:
            raise ValueError("Invalid garment topology")
        # Front and back have opposite normals even when draped over a rail.
        return actor, slice(start, start + n), tri
    return None


def _context_grid(base, name, centre, half_size):
    """Spread the same luminous flux per square metre over each adjoining space."""
    from .presets import power_from_lumens

    x, y, z = centre
    dx, dy = half_size
    nx, ny = max(1, round(dx)), max(1, round(dy))
    power = power_from_lumens(4 * dx * dy * 320 / (nx * ny), 4000)
    for row in range(ny):
        for col in range(nx):
            px = x + dx * ((2 * col + 1) / nx - 1)
            py = y + dy * ((2 * row + 1) / ny - 1)
            position = [100 * px, -100 * py, 100 * (z - 0.05), -90.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            light = f"context/{name}/{row}_{col}"
            base["lights"].append([light, "AREA", position, list(_SPOT), power, 0.55])


def _context_lights(base, model):
    """Light empty rooms only by day. The closed ceilings block direct skylight."""
    if not any(row[1] == "SUN" and row[4] > 0 for row in base["lights"]):
        return
    import mujoco

    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "corridor_corridor") >= 0:
        # The bedroom's original corridor and bathroom ceilings are embedded meshes.
        _context_grid(base, "corridor", (0.5, 3.85, 2.6), (3.8, 0.95))
        _context_grid(base, "bathroom", (-3.75, 1.2, 2.4), (1.75, 1.5))
        return
    if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "s02_shell_floor") >= 0 and any(
        row[0] == "dining_pendant" for row in base["lights"]
    ):
        _kitchen_lights(base)
        return
    for i in range(model.ngeom):
        g = model.geom(i)
        if g.group[0] != 0 or not (
            g.name.startswith("shell_ctx_ceiling_") or g.name.startswith("shell_context_") and "_ceiling_" in g.name
        ):
            continue
        # Context slabs are axis-aligned and their parent frame is at the origin.
        x, y, z = g.pos
        dx, dy, dz = g.size
        _context_grid(base, g.name, (x, y, z - dz), (dx, dy))


def _kitchen_lights(base):
    """Daytime lighting for the empty living room adjoining a standalone kitchen."""
    from robocare import paths

    from .presets import power_from_lumens

    plan = json.loads((Path(paths.BENCHMARK) / "home/data/home.json").read_bytes())
    kitchen, living = (plan["rooms"][key] for key in ("s02", "s03"))
    ox, oy = kitchen["origin"]
    grid = json.loads((Path(paths.BENCHMARK) / "s03/data/layout.json").read_bytes())
    for fixture in grid["rows"]:
        name = fixture.get("light", "")
        if name.startswith("downlights_living_"):
            x, y, z = fixture["pos"]
            px, py = living["origin"]
            width, height = fixture["size"]
            position = [(px + x - ox) * 100, -(py + y - oy) * 100, z * 100, -90.0, 0.0, 0.0, 1.0, 1.0, 1.0]
            power = power_from_lumens(fixture["lm"], fixture["kelvin"])
            base["lights"].append(["context/" + name, "AREA", position, list(_SPOT), power, width, {"height": height}])


def _liquid_instances(base, liquids):
    if "Water" not in liquids:
        return
    for name, rgba in _TINTS.values():
        if name in liquids:
            continue
        actor = f"{liquids['Water']}_{name}"
        base.setdefault("instances", {})[actor] = liquids["Water"]
        base["objects"][actor] = None
        base.setdefault("translucent", []).append(actor)
        base.setdefault("liquid_tints", {})[actor] = rgba
        liquids[name] = actor


@lru_cache(maxsize=8)
def _jet_groups(faces, materials):
    """Reuse only the triangle indices. Flow, impact and time still move the vertices."""
    groups = [[], []]
    for face, mid in zip(faces, materials, strict=True):
        for j in range(1, len(face) - 1):
            groups[mid].append((face[0], face[j], face[j + 1]))
    result = []
    for group in groups:
        ids, indices = np.unique(np.asarray(group, dtype="<i4"), return_inverse=True)
        result.append((ids, indices.reshape(-1, 3).astype("<i4")))
    return tuple(result)


def fluid_layers(shapes, assets, profiles, targets):
    import trimesh

    layers = defaultdict(list)
    for s in shapes:
        kind = s["shape"]
        if kind == "body" and s.get("target") in targets:
            continue
        layer = "Tea" if s.get("kind") == "tea" else "Water"
        if tint := _TINTS.get(s.get("kind")):
            layer = tint[0]
        if kind == "jet":
            if s.get("pattern") != "churn" and (s["rate_lps"] <= 0 or s["top"][2] <= s["z"]):
                continue
            verts, faces, mats = water_fx.jet_geometry(s)
            topology = _jet_groups(tuple(map(tuple, faces)), tuple(mats))
            for name, (ids, triangles) in zip((layer, "Foam"), topology, strict=True):
                if ids.size:
                    # deform() offsets face indices in place for the combined mesh.
                    layers[name].append(mesh_data(verts[ids], triangles.copy()))
            continue
        if kind == "mist":
            vertices, triangles = water_fx.mist_geometry(s["center"], np.asarray(s["rotation"]), s["seconds"])
            layers["Steam"].append(mesh_data(vertices, triangles))
            continue
        if kind == "vapour":
            r = s["radius"]
            mesh = trimesh.creation.icosphere(subdivisions=2)
            mesh.vertices[:] *= [r, r, 1.5 * r]
            mesh.apply_translation(np.asarray(s["top"]) + [0, 0, 1.5 * r])
            layer = "Steam"
        else:
            axis = np.array([0.0, 0.0, 1.0])
            if kind == "body":
                center, axis, r, h = liquid_geometry.liquid_body(s, assets, profiles)
            elif kind == "patch" and "spans" in s:
                # Share one upload for every wet row of this component.
                if not s["spans"]:
                    continue
                x, end, y, z = np.asarray(s["spans"], float).T
                z = z + 0.001
                top = y + s["dx"]
                vertices = np.stack(
                    [np.stack([u, v, z], axis=1) for u, v in ((x, y), (end, y), (end, top), (x, top))], axis=1
                )
                faces = np.arange(len(x), dtype=np.int32)[:, None, None] * 4 + np.array(
                    [[0, 1, 2], [0, 2, 3]], dtype=np.int32
                )
                layers[layer].append(mesh_data(vertices.reshape(-1, 3), faces.reshape(-1, 3)))
                continue
            elif kind == "patch":
                center, r, h = np.asarray(s["center"]) + [0, 0, 0.0006], s["radius"], 0.0008
            else:
                h = max(0.001, s["top"][2] - s["z"])
                center, r = np.asarray(s["top"]) - [0, 0, h / 2], 0.004
            if r <= 0:
                continue
            mesh = trimesh.creation.cylinder(radius=r, height=h, sections=48)
            mesh.apply_transform(trimesh.geometry.align_vectors([0, 0, 1], axis))
            mesh.apply_translation(center)
        layers[layer].append(mesh_data(mesh.vertices, mesh.faces))
    return layers


def _separate_surfaces(channels, materials):
    """Separate actor-local display values while leaving imported mesh slots intact."""
    owners = defaultdict(set)
    for entries in channels.values():
        for entry in entries:
            if entry["kind"] in ("object", "material"):
                for name, *_ in entry.get("surfaces", ()):
                    if name in materials and entry.get("ref"):
                        owners[name].add(entry["ref"])
    keys = {}
    for name, actors in owners.items():
        if len(actors) > 1:
            for actor in sorted(actors):
                key = f"{actor}:{name}"
                keys.setdefault(actor, {})[name] = key
                materials[key] = deepcopy(materials[name])
    return keys


# Visual calibration belongs to the model, not a room or an instance name.
# Each entry gives a local anchor (when missing from older layouts), direct
# light gain and diffuser radiance. Never multiply indicators or the sun.
_FIXTURES = {
    "lamp_wall": ((0.33, 0.0, -0.08), 3.0, 3.5),
    "lamp_bedside": ((0.035, 0.0, 0.217), 46.0, 5.0),
    "lamp_floor": ((0.0, 0.0, 1.385), 5.0, 3.0),
    "desk_lamp": (None, 2.0, 3.0),
    "bed_head_light": (None, 48.0, 4.0),
    "floor_lamp": (None, 5.0, None),
    "floor_lamp_2": (None, 5.0, None),
    "lamp_table_2": (None, 6.0, 3.0),
    "sconce_opal_bronze": (None, 5.0, 4.0),
    "mirror_cabinet_round_af2": (None, 5.0, 4.0),
    "night_light": (None, 1.0, 2.5),
    "lamp_night": ((0.008, 0.0, -0.012), 1.0, 2.5),
    "night_light_moon": ((0.034, 0.0, 0.0), 1.0, 2.5),
}


def bind_movable_fixtures(table, look, scene=None, opening=None):
    """Resolve movable lamps once from their visual channel and body owners."""
    from .visual_lights import _transform

    assets = look.get("assets", ())
    rows = {
        asset["body"]: (i, asset["object"])
        for i, asset in enumerate(assets)
        if asset.get("object") in _FIXTURES and asset.get("body")
    }
    parents = table["light_parents"]
    lights = {light["name"]: light for light in look.get("lights", ())}
    channels = table.get("channels", {})
    # The portable wall sconce also occurs in old packs with only a matching
    # body stem. Prefer the explicit emitter links whenever present.
    actors = defaultdict(list)
    for actor, (kind, row, *_) in table.get("graph", {}).items():
        if kind == "body":
            actors[row].append(actor)
    owners = {}
    for entries in channels.values():
        sources = [e for e in entries if e["kind"] == "light" and e["ref"] in lights]
        for entry in entries:
            body = entry.get("body")
            if body not in rows or not entry.get("surfaces"):
                continue
            row, model = rows[body]
            if entry["kind"] == "material" and not entry.get("ref") and len(actors[row]) == 1:
                entry["ref"] = actors[row][0]
            anchor, gain, radiance = _FIXTURES[model]
            if radiance is not None:
                entry["diffuser"] = radiance
            for source in sources:
                name = source["ref"]
                if name in owners and owners[name] != body and anchor is not None:
                    raise ValueError(f"Light {name} has conflicting fixture anchors")
                owners[name] = body
                source["fixture_gain"] = gain

    # The original bulbs sit inside an opaque shade or housing. Place the
    # effective source at its aperture, still in the moving part's frame.
    for name, (kind, row, local) in parents.items():
        if kind != "body" or name not in owners:
            continue
        model = assets[row].get("object")
        pos = [axis[3] for axis in local[:3]]
        if model == "lamp_bedside" and np.allclose(pos, (0.005, 0, 0.27)):
            local[0][3], local[1][3], local[2][3] = _FIXTURES[model][0]
        if model == "bed_head_light" and np.allclose(pos, (0.012, 0, 0)):
            local[0][3], local[2][3] = 0.068, -0.034

    for body, (row, model) in rows.items():
        if model == "lamp_wall" and body.endswith("_arm"):
            owners.setdefault(body.removesuffix("_arm"), body)

    for name, body in owners.items():
        light = lights.get(name)
        row, model = rows[body]
        anchor = _FIXTURES[model][0]
        if not light or anchor is None or light.get("parent") or name in parents:
            continue
        placement = dict(light, pos=anchor)
        if model == "lamp_night":
            # Unparented room recipes express the plate normal in world axes.
            placement["dir"] = (1.0, 0.0, 0.0)
        local = _transform(placement)
        parents[name] = ["body", row, local.tolist()]

    # A legacy placement can add both a fixed design light and an unlinked
    # object-local duplicate. Remove only the unowned one on that same body.
    if scene is None:
        return
    # Six-field releases lack beam shape. Recover only missing dimensions
    # from the matching fixture, retaining its resolved pose and switch power.
    for row in scene["lights"]:
        source = lights.get(row[0])
        if len(row) != 6 or not source or source.get("type") != row[1]:
            continue
        size = source.get("size")
        if row[1] == "AREA" and isinstance(size, (list, tuple)) and len(size) == 2:
            row.append(dict(height=size[1]))
        elif row[1] == "SPOT" and "spot" in source:
            row.append(dict(spot=source["spot"], blend=source.get("blend", 0.4)))
    # The compiler creates an implicit same-name channel for every source.
    # It is only a real driver if an emitter, alias or opening uses it.
    active = {
        key.removeprefix("emission:")
        for state in (opening, table.get("initial"), table.get("defaults"))
        for key in state or ()
        if key.startswith("emission:")
    }
    active.update(e["ref"] for entries in channels.values() for e in entries if e["kind"] == "alias")
    driven = {
        e["ref"]
        for key, entries in channels.items()
        for e in entries
        if e["kind"] == "light" and (key in active or key != e["ref"] or len(entries) > 1)
    }
    for name, light in lights.items():
        body = light.get("parent")
        if name in driven or body not in rows or rows[body][1] != "lamp_bedside":
            continue
        if any(other in driven and owner == body for other, owner in owners.items()):
            scene["lights"] = [item for item in scene["lights"] if item[0] != name]
            parents.pop(name, None)


def _expose_downlights(assets, graph, channels):
    """Bring the separate 45 mm recessed lens below an uncut ceiling."""
    lenses = set()
    for entries in channels.values():
        for e in entries:
            actor = e.get("ref")
            if e["kind"] != "object" or actor not in graph or not e.get("surfaces"):
                continue
            kind, row, *_ = graph[actor]
            if (
                kind == "body"
                and 0 <= row < len(assets)
                and assets[row].get("object") == "downlight"
                and e.get("look_only")
            ):
                # Multiple ports can name the same part. Move it once and
                # preserve the switch and dimmer's original light output.
                lenses.add(actor)
                e.update(diffuser=48.0, unlit_gain=0.2)
    return lenses


# Diffuser luminance is a per-area value. A small downlight needs a brighter
# lens than an opal bowl delivering similar total light. RGB is scene-linear.
_MAIN = (1.0, 0.90, 0.78)
_SPOT = (1.0, 0.935, 0.87)
_WARM = (1.0, 0.72, 0.43)
_LAMP_PROFILE = {
    "ceiling_main": (_MAIN, 17.0),
    "bath_main": (_MAIN, 17.0),
    "dining_pendant": (_MAIN, 11.0),
    "pendant_main": (_MAIN, 14.0),
    "bed_wall_light": (_WARM, 5.0),
    "changing_sconce": (_WARM, 5.0),
    "bath_sconce_w": (_WARM, 5.0),
    "bath_sconce_e": (_WARM, 5.0),
    "floor_lamp": (_WARM, 3.0),
    "side_lamp_shade": (_WARM, 3.0),
    "desk_lamp": (_WARM, 4.0),
    "lamp_bedside": (_WARM, 5.0),
    "lamp_bedside_bulb": (_WARM, 5.0),
    "bed_head_light": (_WARM, 4.0),
}
_STANDARD_WHITES = ((1.0, 1.0, 1.0), (1.0, 0.72, 0.4), (1.0, 0.63, 0.25), (1.0, 0.9, 0.75), (1.0, 0.82, 0.62))


def _fixture_profile(name):
    local = name.rsplit("/", 1)[-1]
    if local.startswith(("downlight_", "downlights_living_", "bath_dl_", "foyer_downlight_")) or local in (
        "ceiling_armchair",
        "ceiling_bed",
        "ceiling_entry",
        "ceiling_entry2",
        "ceiling_e",
        "ceiling_w",
        "balcony_ceiling",
    ):
        return _SPOT, 42.0
    return _LAMP_PROFILE.get(local)


def _standard_white(rgb):
    return any(np.allclose(rgb, value, rtol=0, atol=1e-5) for value in _STANDARD_WHITES)


def _balance_fixtures(lights, channels):
    """Use the same white point for the source and its own untextured lens."""
    profiles = {}
    tinted = {e["ref"] for entries in channels.values() for e in entries if e["kind"] == "light" and e.get("tint")}
    for row in lights:
        profile = _fixture_profile(row[0])
        if profile and row[0] not in tinted and row[1] != "SUN" and _standard_white(row[3]):
            row[3] = list(profile[0])
            profiles[row[0]] = profile
    lenses = set()
    for entries in channels.values():
        sources = {e["ref"] for e in entries if e["kind"] == "light"}
        if len(sources) != 1:
            continue
        profile = profiles.get(sources.pop())
        if profile is None:
            continue
        color, radiance = profile
        for entry in entries:
            if entry["kind"] not in ("object", "material") or not entry.get("surfaces"):
                continue
            if entry.get("color") and not _standard_white(entry["color"]):
                continue
            if any(mask for _, _, _, mask, _ in entry["surfaces"]):
                continue
            entry.update(color=color, diffuser=radiance)
            if radiance >= 11.0 and entry.get("ref"):
                lenses.update((entry["ref"], surface[0]) for surface in entry["surfaces"])
    return lenses


class Scene:
    def __init__(self, folder, spec, model, opening, *, balance=True):
        self.folder = folder
        self.base = json.loads((folder / "lumen.json").read_bytes())
        self.table = json.loads((folder / "bindings.json").read_bytes())
        # Published layouts can predate articulated light bindings. Apply
        # fixture offsets before the first frame for both live and replay.
        bind_movable_fixtures(self.table, spec["look"], self.base, opening)
        # Only the authored opening has already been baked. A newly placed
        # object may start lit or filled without a corresponding baked value.
        self.opening = deepcopy(self.table.get("initial", opening))
        self.assets = spec["look"]["assets"]
        self.profiles = liquid_geometry.profiles(self.assets)
        self.targets = self.table["channels"]
        # Existing native bundles use the original static, near-white hood
        # diffuser. Drive its base and radiance even at the baked opening.
        for port, entries in self.targets.items():
            if port.rsplit("/", 1)[-1].split(":")[-1] == "aquarium_light":
                for entry in entries:
                    if entry.get("surfaces"):
                        entry["diffuser"] = 6.0
                        entry["unlit_gain"] = 0.10
        nozzles = {
            a["body"]
            for a in self.assets
            if a.get("object") == "cool_mist_humidifier" and a.get("part") == "nozzle_body"
        }
        self.mist_ports = (
            [
                ("visible:" + name, entry["h"])
                for name, entries in self.targets.items()
                if name.endswith("_mist")
                for entry in entries
                if entry.get("body") in nozzles and "h" in entry
            ]
            if "Steam" in self.table["liquids"]
            else []
        )
        self.surface_keys = _separate_surfaces(self.targets, self.base["materials"])
        if self.surface_keys:
            self.base["surface_keys"] = self.surface_keys
        self.model = model
        self.skin_spec = spec["skins"]
        self.uv = {}
        self.triangles = {}
        for i in self.table["skins"].values():
            faces = self.faces(i)
            skin = spec["look"].get("skins", {}).get(self.skin_spec[i]["name"])
            if skin:
                uv = np.load(skin["uv"]).reshape(-1, 2)
                if skin.get("cornea"):
                    # The lower-right UV island is a fully transparent shell
                    # around the iris. The streamed eye material is opaque.
                    shell = (uv[:, 0] > 0.86) & (uv[:, 1] < 0.14)
                    keep = ~shell.reshape(-1, 3).all(axis=1)
                    faces, uv = faces[keep], uv.reshape(-1, 3, 2)[keep].reshape(-1, 2)
                self.uv[i] = _skin_uv(faces, uv, model.skin_vertnum[i])
            self.triangles[i] = faces
        with np.load(folder / "heads.npz") as arrays:
            self.head = dict(arrays)
        graph = self.table["graph"]
        self.names = list(graph)
        self.ids = {key: i for i, key in enumerate(self.names)}
        # These rigid parts share the rest coordinates and transform of
        # their head skin. Only the skin needs a per-frame vertex upload.
        self.attachments = defaultdict(list)
        if self.head:
            actors = json.loads((folder / "lumen-meta.json").read_bytes())["actors"]
            heads = {self.skin_spec[i]["name"]: i for i in self.table["skins"].values() if f"{i}_ai" in self.head}
            for key, name in actors:
                head, _, part = name.rpartition("_")
                if (
                    head in heads
                    and part in ("lens", "hair")
                    and key not in graph
                    and self.base["objects"].get(key) is not None
                ):
                    self.attachments[heads[head]].append(key)
        self.local = np.array([g[2] for g in graph.values()], float)
        for actor in _expose_downlights(self.assets, graph, self.targets):
            self.local[self.ids[actor], 2, 3] -= 0.047
        if balance:
            lenses = _balance_fixtures(self.base["lights"], self.targets)
            self.base["opal_lenses"] = sorted({self.surface_keys.get(actor, {}).get(mat, mat) for actor, mat in lenses})
        # A scale channel specifies the absolute local scale. Empty containers
        # can be baked with a tiny nonzero scale. Keep only the axis direction.
        for entries in self.targets.values():
            for e in entries:
                if str(e.get("value")).startswith("scale_") and e.get("ref") in self.ids:
                    axis = "xyz".index(e["value"][-1])
                    column = self.local[self.ids[e["ref"]], :3, axis]
                    length = np.linalg.norm(column)
                    if not length:
                        raise ValueError(f"Missing scale direction for {e['ref']}")
                    column /= length
        self.rows = np.array([g[1] for g in graph.values()], int)
        self.body = np.array([g[0] == "body" for g in graph.values()], bool)
        self.hidden = np.array([g[4] for g in graph.values()], bool)
        self.select = [(i, *g[3]) for i, g in enumerate(graph.values()) if g[3]]
        self.prev = None
        self.previous_skin = {}
        _context_lights(self.base, model)
        _liquid_instances(self.base, self.table["liquids"])
        self.garment = _garment(self.base, model, folder)
        self.viewer = _door_viewer(self.base, self.assets, self.table, folder)
        self.old_shapes = None
        self.files = set()
        self.previous_pictures = deque(maxlen=3)
        self.picture_cache = {}
        self.pose_delta = {}

    def faces(self, i):
        m = self.model
        first = m.skin_faceadr[i]
        return m.skin_face[first : first + m.skin_facenum[i]].reshape(-1, 3)

    def picture(self, kind, value, e, directory):
        from .gl_devices import _text

        key = (kind, value, json.dumps(e.get("text")), directory, json.dumps(e.get("images")))
        if key in self.picture_cache:
            return self.picture_cache[key]
        if kind == "text":
            info = e.get("text") or {}

            def color(name, default):
                return tuple(round(255 * min(1.0, max(0.0, x)) ** (1 / 2.2)) for x in info.get(name, default)[:3])

            w, h = info.get("size", (256, 96))
            image = Image.fromarray(
                _text(
                    str(value),
                    max(64, round(160 * w / h)),
                    color("fg", (0.05, 0.07, 0.05)),
                    color("bg", (0.62, 0.68, 0.60)),
                )
            )
            if "window" in info:
                # Place replacement text in the same UV rectangle as the
                # original display. Leave the rest of the atlas unreferenced.
                left, top, right, bottom = info["window"]
                width = min(1024, round(image.width / (right - left)))
                height = min(1024, round(image.height / (bottom - top)))
                x, y = round(left * width), round(top * height)
                size = max(1, round(right * width) - x), max(1, round(bottom * height) - y)
                atlas = Image.new("RGB", (width, height), image.getpixel((0, 0)))
                atlas.paste(image.resize(size, Image.Resampling.LANCZOS), (x, y))
                image = atlas
        elif value in ("off", None, ""):
            image = Image.new("RGB", (4, 4))
        else:
            src = (e.get("images") or {}).get(value) or self.table["images"].get(value) or value
            if value.startswith("intercom:") and not Path(src).is_file():
                from .device_screens import intercom_status_images

                src = intercom_status_images().get(value, src)
            path = Path(src)
            if not path.is_file():
                path = next(
                    (
                        Path(d) / f"{value}.{ext}"
                        for d in [directory, *self.table["image_dirs"]]
                        if d
                        for ext in ("png", "jpg")
                        if (Path(d) / f"{value}.{ext}").is_file()
                    ),
                    None,
                )
            if path is None:
                raise ValueError(f"Missing Lumen display asset {value!r}")
            with Image.open(path) as source:
                image = source.convert("RGB")
            image.thumbnail((1024, 1024))
        # Equal pixel streams at different aspect ratios must not alias.
        digest = hashlib.sha256(f"{image.mode}:{image.width}x{image.height}:".encode())
        digest.update(image.tobytes())
        token = digest.hexdigest()
        path = self.folder / (token + ".png")
        if not path.exists():
            image.save(path)
            self.files.add(token)
        self.picture_cache[key] = token
        return token

    def channels(self, state, lights, materials, local, hidden, hide_body):
        if defaults := getattr(self, "table", {}).get("defaults"):
            state = {**defaults, **state}
        for key, v in state.items():
            kind, _, name = key.partition(":")
            if kind in ("liquid", "eyes", "temperature"):
                continue
            entries = self.targets.get(name, ())
            for _ in range(4):
                if not entries or entries[0]["kind"] != "alias":
                    break
                entries = self.targets.get(entries[0]["ref"], ())
            if not entries or entries[0]["kind"] == "alias":
                raise ValueError(f"Unbound Lumen display channel {key!r}")
            baked = kind == "emission" and v == self.opening.get(key)
            for e in entries:
                typ = e["kind"]
                ref = e.get("ref")
                index = self.ids.get(ref)
                if typ == "light":
                    if baked and "fixture_gain" not in e:
                        continue
                    if ref in lights:
                        if kind == "emission":
                            level = v[0] if isinstance(v, list) else v
                            lights[ref][4] = e["watts"] * e.get("gain", 1) * e.get("fixture_gain", 1) * level
                            if isinstance(v, list) and e.get("tint"):
                                lights[ref][3] = v[1:4]
                        elif kind == "visible" and not v:
                            lights[ref][4] = 0
                    continue
                if kind == "visible" or kind == "text" and e.get("hide_when_empty"):
                    if typ == "holder":
                        hide_body[ref] |= not v
                    elif index is not None:
                        hidden[index] |= not v
                if kind == "value" and index is not None and e.get("value") not in ("color", "input", "emission"):
                    local[index] = local[index] @ adjustment(e, float(v))
                    if e.get("value") == "tank_depth":
                        hidden[index] |= v <= 0.024
                    elif str(e.get("value")).startswith("scale_"):
                        hidden[index] |= v <= 0
                private = getattr(self, "surface_keys", {}).get(ref, {})
                for mat, rgb, strength, mask, directory in e.get("surfaces", ()):
                    if mat not in materials:
                        continue
                    m = materials[private.get(mat, mat)]
                    if kind in ("image", "text"):
                        m[2] = self.picture(kind, v, e, directory)
                        m[0] = [1.0, 1.0, 1.0]
                        if kind == "image" and v in ("off", None, ""):
                            m[1] = [0.0, 0.0, 0.0]
                        elif kind == "image" and self.opening.get(key) in ("off", None, ""):
                            m[1] = np.clip(np.asarray(rgb) * strength, 0, 1).tolist()
                    elif kind == "value" and e.get("value") == "color":
                        colors = np.array(e.get("colors") or [[0, 1, 1, 1], [1, 0.3, 0.15, 0.05]])
                        m[0] = [float(np.interp(v, colors[:, 0], c)) for c in colors.T[1:4]]
                    elif kind == "emission" or kind == "value" and (typ == "material" or e.get("value") == "emission"):
                        energy, tint = (v[0], v[1:4]) if isinstance(v, list) else (v, rgb)
                        color = np.array(e.get("color") or tint)
                        if kind == "emission" and "diffuser" in e and not mask and not m[2]:
                            # Drive the lens even when returning to a baked opening.
                            # Leave printed textures and masked emissive art intact.
                            m[0] = (np.asarray(m[0]) * e.get("unlit_gain", 0.65)).tolist()
                            m[1] = (color * energy * e["diffuser"]).tolist()
                        elif kind == "emission" and not mask and strength > 1 and not m[2]:
                            # Bright untextured lenses need a darker unlit
                            # diffuser. Clip power before tinting to retain hue.
                            m[0] = (np.array(m[0]) * 0.2).tolist()
                            m[1] = (color * np.clip(energy * strength, 0, 8)).tolist()
                        elif not baked or mat in private:
                            # A shared slot can only bake one opening value. Resolve
                            # each lamp's own state even on the first observation.
                            m[1] = (np.clip(color * energy * strength, 0, 1) * (120 if mask else 1)).tolist()

    def deform(self, frame, state, objects):
        shapes = state.get("liquid:shapes") or []
        changes = {}
        if getattr(self, "viewer", None):
            self.viewer.update(frame, changes)
        if getattr(self, "garment", None):
            actor, vertices, triangles = self.garment
            points = frame["flex"][vertices]
            changes[actor] = [mesh_data(points, triangles.copy()), mesh_data(points, triangles[:, ::-1].copy())]
        if self.old_shapes != shapes:
            groups = fluid_layers(shapes, self.assets, self.profiles, self.targets)
            for name, key in self.table["liquids"].items():
                changes[key] = groups[name]
            self.old_shapes = shapes
        m = self.model
        for key, i in self.table["skins"].items():
            start = m.skin_vertadr[i]
            vertices = frame["skin"].reshape(-1, 3)[start : start + m.skin_vertnum[i]]
            head = f"{i}_ai" in self.head
            eyes = state.get("eyes:" + self.skin_spec[i]["name"], state.get("eyes:", 0)) if head else 0
            previous = self.previous_skin.get(key)
            if previous is not None and previous[0] == eyes and np.array_equal(previous[1], vertices):
                continue
            self.previous_skin[key] = eyes, vertices.copy()
            if head:
                ai, ar, ei, ed, bi, bd = (self.head[f"{i}_{k}"] for k in ("ai", "ar", "ei", "ed", "bi", "bd"))
                rot, shift = kabsch(ar, vertices[ai].astype(float))
                vertices = vertices.copy()
                vertices[ei] += ed @ rot.T
                if eyes:
                    vertices[bi] += float(eyes) * bd @ rot.T
                if parts := self.attachments.get(i):
                    world = np.eye(4)
                    world[:3, :3] = rot
                    world[:3, 3] = shift
                    objects.update(dict.fromkeys(parts, poses(world[None])[0].tolist()))
            changes[key] = [mesh_data(vertices, self.triangles[i], *self.uv.get(i, ()))]
        manifest = {}
        if changes:
            with (self.folder / "deform.bin").open("wb") as file:
                for key, pieces in changes.items():
                    count = size = 0
                    for xyz, normal, tex, faces in pieces:
                        faces += count
                        count += len(xyz)
                        size += faces.size
                    for parts in zip(*pieces):
                        for part in parts:
                            file.write(np.ascontiguousarray(part).data)
                    manifest[key] = [count, size]
        return manifest

    def _appearance(self, state, body_mask):
        # Temperature, liquid and eyelid animation are consumed by deform(),
        # independently from switches, lights and screen textures.
        active = {
            key: value for key, value in state.items() if not key.startswith(("eyes:", "temperature:", "liquid:"))
        }
        if getattr(self, "_channel_state", None) == active:
            return self._channel_values
        lights = {item[0]: item for item in deepcopy(self.base["lights"])}
        # The two RGB vectors are mutable. Texture keys are strings or None.
        materials = {
            name: [rgb.copy(), glow.copy(), picture] for name, (rgb, glow, picture) in self.base["materials"].items()
        }
        local = self.local.copy()
        hidden = self.hidden.copy()
        hide_body = np.zeros_like(body_mask)
        self.channels(active, lights, materials, local, hidden, hide_body)
        self._channel_state = deepcopy(active)
        self._channel_values = lights, materials, local, hidden, hide_body
        return self._channel_values

    def packet(self, frame, state):
        first = self.prev is None
        packet = self.base.copy() if first else {}
        lights, materials, local, hidden, disabled = self._appearance(state, frame["bhide"])
        # Body transforms change even when the light settings do not.
        lights = {key: row.copy() for key, row in lights.items()}
        hidden = hidden.copy()
        hide_body = frame["bhide"] | disabled
        if self.select:
            picks = [
                int(np.argmin(np.abs(np.asarray(values) - q)))
                for values, q in zip(self.table["slots"], frame["sq"], strict=True)
            ]
            for i, k, j in self.select:
                hidden[i] |= picks[k] != j
        world = np.empty_like(local)
        for is_body, kind in ((False, "geom"), (True, "body")):
            mask = self.body == is_body
            rows = self.rows[mask]
            pos, mat, hide = (
                (frame["bpos"], frame["bmat"], hide_body) if is_body else (frame["pos"], frame["mat"], ~frame["vis"])
            )
            hidden[mask] |= hide[rows]
            world[mask, :3, :3] = mat[rows].reshape(-1, 3, 3)
            world[mask, :3, 3] = pos[rows]
            for name, (parent, k, offset) in self.table["light_parents"].items():
                if parent == kind and name in lights:
                    matrix = np.eye(4)
                    matrix[:3, :3] = mat[k].reshape(3, 3)
                    matrix[:3, 3] = pos[k]
                    lights[name][2] = poses((matrix @ offset)[None])[0].tolist()
        world[:, 3, :] = [0, 0, 0, 1]
        world = world @ local
        if first:
            update = np.arange(len(world))
        else:
            old, mask = self.prev
            update = np.flatnonzero((hidden != mask) | (~hidden & np.any(world != old, axis=(1, 2))))
        self.prev = world, hidden
        objects = self.base["objects"].copy() if first else {}
        for i, p in zip(update, poses(world[update]).tolist()):
            objects[self.names[i]] = None if hidden[i] else p
        packet.update(
            objects=objects,
            materials=materials,
            lights=list(lights.values()),
            layers=self.deform(frame, state, objects),
        )
        # Each worker applies packets in order. Do not serialize unchanged
        # display textures, material parameters or light transforms.
        for name in ("materials", "lights"):
            if self.pose_delta.get(name) == packet[name]:
                packet.pop(name)
            else:
                self.pose_delta[name] = packet[name]
        pictures = {row[2] for row in materials.values()}
        if len(self.picture_cache) > 64:
            # Up to three earlier packets may still be in the editor socket.
            active = pictures.union(*self.previous_pictures)
            for token in self.files - active:
                (self.folder / (token + ".png")).unlink(missing_ok=True)
            self.files.intersection_update(active)
            self.picture_cache.clear()
        self.previous_pictures.append(pictures)
        return packet
