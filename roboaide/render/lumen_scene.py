"""Live Lumen transforms and device channels. Uses only the baked actor graph and simulation arrays."""

import hashlib
import json
import math
from collections import defaultdict, deque
from copy import deepcopy
from pathlib import Path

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


def mesh_data(vertices, tri, uv=None):
    tri = np.asarray(tri, dtype="<i4")
    xyz = np.asarray(vertices, dtype=float)
    a, b, c = xyz[tri].transpose(1, 0, 2)
    face = np.cross(b - a, c - a)
    normals = np.column_stack([np.bincount(tri.ravel(), np.repeat(x, 3), minlength=len(xyz)) for x in face.T])
    normals /= np.maximum(1e-15, np.linalg.norm(normals, axis=1, keepdims=True))
    if uv is None:
        uv = np.zeros((len(xyz), 2))
    return xyz * FLIP * 100, normals * FLIP, uv, tri


def fluid_layers(shapes, assets, profiles, targets):
    import trimesh

    layers = defaultdict(list)
    for s in shapes:
        kind = s["shape"]
        if kind == "body" and s.get("target") in targets:
            continue
        layer = "Tea" if s.get("kind") == "tea" else "Water"
        if kind == "jet":
            if s.get("pattern") != "churn" and (s["rate_lps"] <= 0 or s["top"][2] <= s["z"]):
                continue
            verts, faces, mats = water_fx.jet_geometry(s)
            groups = [[], []]
            for face, mid in zip(faces, mats, strict=True):
                for j in range(1, len(face) - 1):
                    groups[mid].append([face[0], face[j], face[j + 1]])
            for name, group in zip(("Water", "Foam"), groups):
                if group:
                    ids, idx = np.unique(group, return_inverse=True)
                    layers[name].append(mesh_data(verts[ids], idx.reshape(-1, 3)))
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


class Scene:
    def __init__(self, folder, spec, model, opening):
        self.folder = folder
        self.base = json.loads((folder / "lumen.json").read_bytes())
        if spec["look"].get("env_view"):
            self.base["sky_only"] = True
        self.table = json.loads((folder / "bindings.json").read_bytes())
        self.opening = json.loads(json.dumps(opening))
        self.assets = spec["look"]["assets"]
        self.profiles = liquid_geometry.profiles(self.assets)
        self.targets = self.table["channels"]
        self.model = model
        self.skin_spec = spec["skins"]
        self.uv = {}
        for i in self.table["skins"].values():
            skin = spec["look"].get("skins", {}).get(self.skin_spec[i]["name"])
            if skin:
                uv = np.load(skin["uv"]).reshape(-1, 2)
                tex = np.zeros((int(model.skin_vertnum[i]), 2))
                vi = self.faces(i).ravel()
                tex[vi] = uv
                tex[:, 1] = 1 - tex[:, 1]
                self.uv[i] = tex
        with np.load(folder / "heads.npz") as arrays:
            self.head = dict(arrays)
        graph = self.table["graph"]
        self.names = list(graph)
        self.ids = {key: i for i, key in enumerate(self.names)}
        self.local = np.array([g[2] for g in graph.values()])
        # A scale channel is already applied to the baked matrix_basis.
        # Undo it once so a half-full reservoir stays half full on replay.
        for name, entries in self.targets.items():
            value = self.opening.get("value:" + name)
            if value is None:
                continue
            for e in entries:
                if str(e.get("value")).startswith("scale_") and e.get("ref") in self.ids:
                    axis = "xyz".index(e["value"][-1])
                    self.local[self.ids[e["ref"]], :, axis] /= max(float(value), 1e-4)
        self.rows = np.array([g[1] for g in graph.values()], int)
        self.body = np.array([g[0] == "body" for g in graph.values()], bool)
        self.hidden = np.array([g[4] for g in graph.values()], bool)
        self.select = [(i, *g[3]) for i, g in enumerate(graph.values()) if g[3]]
        self.prev = None
        self.previous_skin = {}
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
        token = hashlib.sha256(image.tobytes()).hexdigest()
        path = self.folder / (token + ".png")
        if not path.exists():
            image.save(path)
            self.files.add(token)
        self.picture_cache[key] = token
        return token

    def channels(self, state, lights, materials, local, hidden, hide_body):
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
            if kind == "emission" and v == self.opening.get(key):
                continue
            for e in entries:
                typ = e["kind"]
                ref = e.get("ref")
                index = self.ids.get(ref)
                if typ == "light":
                    if ref in lights:
                        if kind == "emission":
                            lights[ref][4] = e["watts"] * e.get("gain", 1) * (v[0] if isinstance(v, list) else v)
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
                for mat, rgb, strength, mask, directory in e.get("surfaces", ()):
                    if mat not in materials:
                        continue
                    m = materials[mat]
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
                        m[1] = (
                            np.clip(np.array(e.get("color") or tint) * energy * strength, 0, 1) * (120 if mask else 1)
                        ).tolist()

    def deform(self, frame, state):
        shapes = state.get("liquid:shapes") or []
        changes = {}
        if self.old_shapes != shapes:
            groups = fluid_layers(shapes, self.assets, self.profiles, self.targets)
            for name, key in self.table["liquids"].items():
                changes[key] = groups[name]
            self.old_shapes = shapes
        m = self.model
        for key, i in self.table["skins"].items():
            start = m.skin_vertadr[i]
            vertices = frame["skin"].reshape(-1, 3)[start : start + m.skin_vertnum[i]]
            if f"{i}_ai" in self.head:
                ai, ar, ei, ed, bi, bd = (self.head[f"{i}_{k}"] for k in ("ai", "ar", "ei", "ed", "bi", "bd"))
                rot, _ = kabsch(ar, vertices[ai].astype(float))
                vertices = vertices.copy()
                vertices[ei] += ed @ rot.T
                eyes = state.get("eyes:" + self.skin_spec[i]["name"], state.get("eyes:", 0))
                if eyes:
                    vertices[bi] += float(eyes) * bd @ rot.T
            if np.array_equal(self.previous_skin.get(key), vertices):
                continue
            self.previous_skin[key] = vertices.copy()
            changes[key] = [mesh_data(vertices, self.faces(i), self.uv.get(i))]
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

    def packet(self, frame, state):
        first = self.prev is None
        packet = self.base.copy() if first else {}
        lights = {item[0]: item for item in deepcopy(self.base["lights"])}
        materials = deepcopy(self.base["materials"])
        local = self.local.copy()
        hidden = self.hidden.copy()
        hide_body = frame["bhide"].copy()
        self.channels(state, lights, materials, local, hidden, hide_body)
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
            objects=objects, materials=materials, lights=list(lights.values()), layers=self.deform(frame, state)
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
