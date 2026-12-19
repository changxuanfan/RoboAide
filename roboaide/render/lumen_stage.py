"""Export the current Blender look as a glTF stage. Runs inside the existing asset worker."""

import hashlib
import io
import json
import math
import struct
from collections import defaultdict
from pathlib import Path

import bpy
import numpy as np
from mathutils import Matrix
from PIL import Image

# glTF Y up and UE X forward, in centimetres.
GL = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], "f")
UE = np.diag([1.0, -1.0, 1.0])


def pose(matrix):
    p, q, s = matrix.decompose()
    r = UE @ np.asarray(q.to_matrix()) @ UE
    return [
        100 * p.x,
        -100 * p.y,
        100 * p.z,
        math.degrees(math.asin(np.clip(r[2, 0], -1, 1))),
        math.degrees(math.atan2(r[1, 0], r[0, 0])),
        math.degrees(math.atan2(-r[2, 1], r[2, 2])),
        *s,
    ]


def pixels(im, limit=1024):
    file = Path(bpy.path.abspath(im.filepath, library=im.library)) if im.filepath else None
    if file and file.is_file() and file.suffix.lower() in (".png", ".jpg", ".jpeg"):
        with Image.open(file) as raw:
            raw.thumbnail((limit, limit))
            return raw.convert("RGB")
    w, h = im.size
    if not w or not h:
        return None
    a = np.empty(w * h * im.channels, dtype="f")
    im.pixels.foreach_get(a)
    rgb = a.reshape(h, w, -1)[::-1, :, :3]
    srgb = np.where(rgb <= 0.0031308, rgb * 12.92, 1.055 * np.maximum(0, rgb) ** (1 / 2.4) - 0.055)
    image = Image.fromarray((srgb.clip(0, 1) * 255).astype("u1"))
    image.thumbnail((limit, limit))
    return image


def sampler(mat):
    if not mat or not mat.node_tree:
        return None
    nodes = mat.node_tree.nodes
    for n in nodes:
        if n.type == "TEX_ENVIRONMENT" or (n.type == "TEX_IMAGE" and n.name.startswith("vt_image")):
            return n
    bs = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
    if not bs:
        return None
    stack = [bs.inputs[k] for k in ("Emission Color", "Base Color")]
    seen = set()
    while stack:
        socket = stack.pop()
        if socket in seen or not socket.is_linked:
            continue
        seen.add(socket)
        node = socket.links[0].from_node
        if node.type == "TEX_IMAGE" and node.image:
            return node
        stack.extend(x for x in node.inputs if x.type == "RGBA")
    return None


def coordinates(obj, texture, xyz, normals, uv):
    if not texture:
        return uv
    if texture.type == "TEX_ENVIRONMENT":
        a = np.arctan2(xyz[:, 1], xyz[:, 0])
        b = np.arctan2(xyz[:, 2], np.linalg.norm(xyz[:, :2], axis=1))
        mapping = texture.inputs[0].links[0].from_node
        angle = mapping.inputs["Rotation"].default_value[2] if mapping.type == "MAPPING" else 0
        return np.column_stack(((0.5 - (a + angle) / (2 * np.pi)) % 1, 0.5 - b / np.pi))
    # Appliance LCDs use generated coordinates in Blender, even when the
    # underlying mesh has a different UV map. Follow the two generated axes,
    # including flip_u / flip_v and swap_uv, before converting to glTF.
    if texture.name.startswith("vt_image") and texture.inputs[0].is_linked:
        source = texture.inputs[0].links[0].from_node
        if source.type == "COMBXYZ":
            axes = []
            for socket in list(source.inputs)[:2]:
                if not socket.is_linked:
                    return uv
                edge = socket.links[0]
                reverse = edge.from_node.type == "MATH" and edge.from_node.operation == "SUBTRACT"
                if reverse:
                    node = edge.from_node
                    if not node.inputs[1].is_linked or node.inputs[0].default_value != 1.0:
                        return uv
                    edge = node.inputs[1].links[0]
                sep = edge.from_node
                if (
                    sep.type != "SEPXYZ"
                    or not sep.inputs[0].is_linked
                    or sep.inputs[0].links[0].from_socket.name != "Generated"
                ):
                    return uv
                axis = "XYZ".index(edge.from_socket.name)
                component = xyz[:, axis]
                scaled = (component - component.min()) / max(float(np.ptp(component)), 1e-9)
                axes.append(1 - scaled if reverse else scaled)
            return np.column_stack((axes[0], 1 - axes[1]))
    if texture.projection != "BOX":
        return uv
    coords = xyz
    if texture.inputs[0].is_linked:
        mapping = texture.inputs[0].links[0].from_node
        if mapping.type == "MAPPING":
            if mapping.inputs[0].is_linked and mapping.inputs[0].links[0].from_node.type == "NEW_GEOMETRY":
                m = np.asarray(obj.matrix_world)
                coords = coords @ m[:3, :3].T + m[:3, 3]
            rot = np.asarray(mapping.inputs["Rotation"].default_value.to_matrix())
            coords = (coords * np.asarray(mapping.inputs["Scale"].default_value)) @ rot.T + np.asarray(
                mapping.inputs["Location"].default_value
            )
    axis = np.argmax(abs(normals), axis=1)
    return np.column_stack(
        (np.where(axis == 0, coords[:, 1], coords[:, 0]), 1 - np.where(axis == 2, coords[:, 1], coords[:, 2]))
    )


def surface(mat):
    color = list(mat.diffuse_color[:3]) if mat else [0.55] * 3
    alpha, rough, metal, image, glow = 1.0, 0.55, 0.0, None, [0.0] * 3
    if mat and mat.node_tree:
        nodes = mat.node_tree.nodes
        bs = next((n for n in nodes if n.type == "BSDF_PRINCIPLED"), None)
        if bs:

            def val(k):
                return bs.inputs[k].default_value

            color = list(val("Base Color")[:3])
            rough, metal = val("Roughness"), val("Metallic")
            alpha = min(val("Alpha"), 1.0 - 0.82 * val("Transmission Weight"))
            control = nodes.get("emit_value")
            strength = control.outputs[0].default_value if control else val("Emission Strength")
            glow = [min(1.0, v * strength) for v in val("Emission Color")[:3]]
            for key in ("Base Color", "Emission Color"):
                socket = bs.inputs[key]
                if socket.is_linked:
                    src = socket.links[0].from_node
                    if src.type == "TEX_IMAGE" and src.image:
                        image = src.image
                        color = [1.0] * 3
                        break
                    if src.type == "RGB":
                        color = list(src.outputs[0].default_value[:3])
        elif any(n.type == "BSDF_GLASS" for n in nodes):
            alpha = 0.15
        elif any(n.type == "BSDF_TRANSPARENT" for n in nodes):
            alpha, rough = 0.07, 0.08
            color = [0.81, 0.9, 0.96]
        tex = sampler(mat)
        if tex and tex.image:
            image = tex.image
            color = [1.0] * 3
            if tex.type == "TEX_ENVIRONMENT":
                glow = [1.0] * 3
        elif bs and bs.inputs["Base Color"].is_linked:
            src = bs.inputs["Base Color"].links[0].from_node
            if src.type in ("MIX", "MIX_RGB", "GROUP"):
                rgba = [x for x in src.inputs if x.type == "RGBA" and not x.is_linked]
                if rgba:
                    color = list(rgba[0].default_value[:3])
    return [max(0.0, min(1.0, c)) for c in color], alpha, rough, metal, image, glow


def split_indicator(xyz, positions, normals, uv, faces, mask):
    """Cut the emissive region in object space, keeping the original texture UVs.

    glTF has no Blender object-space Map Range node. Use a sharp boundary at
    the midpoint of each ramp. A narrow switch stripe may cross both edges
    of a face without containing any of its vertices.
    """
    axis = "xyz".index(mask.get("axis", "z").lower())
    points = np.column_stack((positions, normals, uv, xyz[:, axis]))[faces]
    outside = []
    for key, direction in (("min", 1), ("max", -1)):
        if mask.get(key) is None or not len(points):
            continue
        distances = direction * (points[:, :, -1] - mask[key])
        inside = distances >= 0
        counts = inside.sum(axis=1)
        outside.append(points[counts == 0])
        pieces = [points[counts == 3]]
        for number in (1, 2):
            rows = np.flatnonzero(counts == number)
            if not len(rows):
                continue
            # Rotate without changing winding so A is the single vertex
            # on one side and BC is the edge entirely on the other side.
            index = (inside[rows] == (number == 1)).argmax(axis=1)
            cols = (index[:, None] + np.arange(3)) % 3
            a, b, c = points[rows[:, None], cols].transpose(1, 0, 2)
            da, db, dc = distances[rows[:, None], cols].T
            ab = a + (da / (da - db))[:, None] * (b - a)
            ac = a + (da / (da - dc))[:, None] * (c - a)
            triangle, quad = (pieces, outside) if number == 1 else (outside, pieces)
            triangle.append(np.stack([a, ab, ac], axis=1))
            quad.extend([np.stack([ab, b, c], axis=1), np.stack([ab, c, ac], axis=1)])
        points = np.concatenate(pieces)

    for lit, tris in ((True, points), (False, np.concatenate(outside) if outside else [])):
        if not len(tris):
            continue
        a, b, c = tris[:, :, :3].transpose(1, 0, 2)
        valid = np.linalg.norm(np.cross(b - a, c - a), axis=1) > 1e-14
        if valid.any():
            data, indices = np.unique(tris[valid].reshape(-1, 9)[:, :8], axis=0, return_inverse=True)
            normal = data[:, 3:6]
            normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-9)
            yield lit, (data[:, :3], normal, data[:, 6:8], indices.reshape(-1, 3))


def compact_materials(materials, ids, dynamic):
    """Reuse identical static glTF definitions within one import only."""
    kept, remap, shared = [], {}, {}
    for mid in ids:
        mat = materials[mid]
        if mid not in dynamic and mat["name"].startswith("Surface"):
            key = json.dumps({k: v for k, v in mat.items() if k != "name"}, sort_keys=True)
            if key in shared:
                remap[mid] = shared[key]
                continue
            shared[key] = len(kept)
        remap[mid] = len(kept)
        kept.append(mid)
    return kept, remap


class SharedMeshes:
    """Find static meshes across files without retaining a second set of vertices."""

    def __init__(self):
        self.by_shape = defaultdict(list)
        self.files = []

    def _view(self, data, item):
        chunk, offset, count = item
        if chunk == len(self.files):
            return np.frombuffer(data, dtype="<f4", count=count, offset=offset)
        path, start = self.files[chunk]
        return np.memmap(path, mode="r", dtype="<f4", shape=(count,), offset=start + offset)

    def match(self, label, parts, g, data):
        # The material key includes texture IDs. Compare UVs and indices
        # verbatim. Only positions and normals can have small differences
        # from undoing world transforms in Blender's float32 matrices.
        signature = hashlib.blake2b(digest_size=32)
        vectors = []
        for part in parts:
            material = g["materials"][part["material"]]
            signature.update(json.dumps({k: v for k, v in material.items() if k != "name"}, sort_keys=True).encode())
            for field, idx in [*part["attributes"].items(), ("indices", part["indices"])]:
                view = g["bufferViews"][g["accessors"][idx]["bufferView"]]
                offset, n = view["byteOffset"], view["byteLength"]
                signature.update(struct.pack("<Q", n))
                if field in ("POSITION", "NORMAL"):
                    vectors.append((len(self.files), offset, n // 4))
                else:
                    signature.update(memoryview(data)[offset : offset + n])
        candidates = self.by_shape[signature.digest()]
        for other, refs in candidates:
            if all(
                np.max(np.abs(self._view(data, a) - self._view(data, b))) <= 1e-5
                for a, b in zip(vectors, refs, strict=True)
            ):
                return other
        candidates.append((label, vectors))
        return None


class Stage:
    def __init__(self, path, targets):
        self.path = path
        self.data = bytearray()
        self.image_bytes = []
        self.shared = SharedMeshes()
        self.instances = {}
        self.unique = set()
        self.g = {k: [] for k in ("nodes", "meshes", "materials", "bufferViews", "accessors", "textures", "images")}
        self.g.update(asset=dict(version="2.0"), scenes=[dict(nodes=[])], scene=0)
        self.materials, self.textures, self.tracks = {}, {}, []
        self.chunks = []
        self.layers = {}
        self.skin_objects = {}
        self.previous_skin = {}
        self.parents = {}
        self.liquid_meshes = {}
        self.pose_cache = {}
        self.sent_poses = {}
        self.track_mats = {}
        self.masks, self.unlit = {}, {}
        self.pictures = {}
        self.objects = set()
        self.translucent = set()
        self.lights = []
        for entries in targets.values():
            for e in entries:
                obj = e["ref"]
                if e["kind"] == "object":
                    self.objects.add(obj)
                    if obj.type == "MESH":
                        for slot in obj.material_slots:
                            if slot.material:
                                self.track_mats[slot.material] = None
                                if e.get("mask"):
                                    self.masks[slot.material] = e["mask"]
                if e["kind"] == "material":
                    self.track_mats[obj] = None
                    if e.get("mask"):
                        self.masks[obj] = e["mask"]

    def add(self, k, v):
        self.g[k].append(v)
        return len(self.g[k]) - 1

    def buffer(self, data):
        i = self.add("bufferViews", dict(buffer=0, byteOffset=len(self.data), byteLength=len(data)))
        self.data.extend(data)
        self.data.extend(b"\0" * (-len(data) % 4))
        return i

    def array(self, a, point=False):
        scalar = a.ndim == 1
        slot = dict(
            componentType=5125 if scalar else 5126,
            count=len(a),
            type="SCALAR" if scalar else "VEC" + str(a.shape[1]),
            bufferView=self.buffer(a.astype("<u4" if scalar else "<f4", copy=False).tobytes()),
        )
        if point:
            slot.update(min=a.min(0).tolist(), max=a.max(0).tolist())
        return self.add("accessors", slot)

    def material(self, mat):
        if mat in self.materials:
            return self.materials[mat]
        rgb, alpha, rough, metal, im, glow = surface(mat)
        p = dict(baseColorFactor=[*rgb, alpha], metallicFactor=metal, roughnessFactor=max(0.06, rough))
        if im:
            key = (
                str(Path(bpy.path.abspath(im.filepath, library=im.library)).resolve())
                if im.filepath and not im.packed_file
                else im
            )
            if key not in self.textures:
                image = pixels(im, 2048 if mat.name == "backdrop" else 1024)
                if image:
                    buf = io.BytesIO()
                    image.save(buf, "JPEG", quality=95, subsampling=0)
                    source = self.add(
                        "images",
                        dict(
                            name=f"Pic{len(self.textures):05}",
                            bufferView=len(self.image_bytes),
                            mimeType="image/jpeg",
                        ),
                    )
                    self.image_bytes.append(buf.getvalue())
                    self.textures[key] = self.add("textures", dict(source=source))
            if key in self.textures:
                p["baseColorTexture"] = dict(index=self.textures[key])
        name = f"Surface{len(self.g['materials']):05}"
        item = dict(name=name, pbrMetallicRoughness=p, doubleSided=True, emissiveFactor=glow)
        if alpha < 0.995:
            item.update(alphaMode="BLEND")
            self.translucent.add(len(self.g["materials"]))
        if (
            im
            and "baseColorTexture" in p
            and mat not in self.masks
            and (mat in self.track_mats or mat.name == "backdrop")
        ):
            item["emissiveTexture"] = dict(p["baseColorTexture"])
        self.materials[mat] = self.add("materials", item)
        if mat in self.track_mats or (mat and mat.name == "backdrop"):
            self.unique.add(self.materials[mat])
        return self.materials[mat]

    def collect(self, geoms, holders, skins):
        skin = {ob for ob, _ in skins}
        roots = set(geoms + holders) | skin
        dg = bpy.context.evaluated_depsgraph_get()
        dg.update()
        # Keep only references and transforms until each actor is written.
        # The evaluated mesh is valid until the next dependency graph update.
        groups = defaultdict(list)
        for inst in dg.object_instances:
            ob = inst.object
            orig = ob.original
            if ob.type == "LIGHT" and not inst.is_instance and not ob.hide_render:
                self.lights.append(orig)
            if ob.name.startswith(("liquid_", "water_fx_", "Condensation_")):
                continue
            if ob.type != "MESH" or not ob.visible_camera or not len(ob.data.polygons):
                continue
            root = (inst.parent if inst.is_instance else ob).original
            if not inst.is_instance and (orig in self.objects or orig.hide_render or orig.get("state_slot")):
                root = orig
            else:
                while root.parent and root not in roots:
                    root = root.parent
            if not root or (inst.is_instance and ob.hide_render):
                continue
            if root.parent and root not in self.parents:
                lineage = []
                node = root
                while node.parent and node not in roots:
                    lineage.append(node)
                    node = node.parent
                if lineage:
                    self.parents[root] = node, lineage[::-1]
            rel = root.matrix_world.inverted_safe() @ inst.matrix_world
            groups[root].append((orig, rel))
        self.static_meshes = {orig.data for refs in groups.values() for orig, _ in refs if orig.data.library}
        for root, refs in groups.items():
            parts = defaultdict(list)
            for original, rel in refs:
                self.geometry(original.evaluated_get(dg), rel, parts)
            self.emit(root, parts, skin)
        groups.clear()
        # The invisible source meshes supply independently shaded procedural surfaces.
        for name, rgba, rough in [
            ("Water", (0.43, 0.64, 0.72, 0.14), 0.13),
            ("Foam", (0.92, 0.95, 0.97, 0.31), 0.4),
            ("Steam", (0.92, 0.94, 0.96, 0.1), 0.6),
            ("Tea", (0.34, 0.12, 0.03, 0.59), 0.15),
        ]:
            mid = self.add(
                "materials",
                dict(
                    name=name,
                    alphaMode="BLEND",
                    doubleSided=True,
                    pbrMetallicRoughness=dict(baseColorFactor=rgba, roughnessFactor=rough, metallicFactor=0.0),
                ),
            )
            self.translucent.add(mid)
            source = (
                np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]),
                np.array([[0.0, 0.0, 1.0]] * 3),
                np.array([[0, 0], [1, 0], [0, 1]]),
                np.array([[0, 1, 2]]),
            )
            self.emit(name, {mid: [source]}, skin)
        self.write_chunk()
        self.data.clear()
        self.g.clear()
        self.shared = None
        self.image_bytes.clear()
        self.textures.clear()
        (self.path / "lumen-meta.json").write_text(
            json.dumps(
                dict(
                    actors=[(k, ob if isinstance(ob, str) else ob.name) for ob, ids, k in self.tracks],
                    materials={f"Surface{j:05}": m.name for m, j in self.materials.items() if m},
                )
            )
        )

    def emit(self, root, parts, skin):
        # Bounded per-file import work for UE. Never split a single actor.
        if self.g["nodes"] and (len(self.data) >= 96 * 1024**2 or len(self.g["nodes"]) >= 384):
            self.write_chunk()
        start = len(self.data)
        first = len(self.g["accessors"])
        primitives = []
        for mid, chunks in parts.items():
            offset = 0
            indices = []
            for v, n, uv, f in chunks:
                indices.append(f.ravel() + offset)
                offset += len(v)
            xyz, norms, uvs = [np.concatenate([chunk[i] for chunk in chunks]) for i in range(3)]
            att = dict(POSITION=self.array(xyz, True), NORMAL=self.array(norms), TEXCOORD_0=self.array(uvs))
            primitives.append(dict(attributes=att, indices=self.array(np.concatenate(indices)), material=mid, mode=4))
        if primitives:
            label = f"Part{len(self.tracks):05}"
            self.tracks.append((root, list(parts), label))
            if root in skin and len(parts) == 1:
                self.skin_objects[label] = root
            elif isinstance(root, str):
                self.liquid_meshes[root] = label
            elif root not in skin and self.unique.isdisjoint(parts):
                original = self.shared.match(label, primitives, self.g, self.data)
                if original is not None:
                    self.instances[label] = original
                    del self.data[start:]
                    del self.g["accessors"][first:]
                    del self.g["bufferViews"][first:]
                    return
            mesh = self.add("meshes", dict(name=label, primitives=primitives))
            self.g["scenes"][0]["nodes"].append(self.add("nodes", dict(name=label, mesh=mesh)))

    def write_chunk(self):
        # Keep each imported GLB well below the editor's signed 32-bit buffer limit.
        g = self.g
        material_ids = sorted({part["material"] for mesh in g["meshes"] for part in mesh["primitives"]})
        # An LCD may initially look like a second LCD or an unlit panel.
        # Keep a unique parameter target for each of them.
        material_ids, remap = compact_materials(g["materials"], material_ids, self.unique)
        for mesh in g["meshes"]:
            for part in mesh["primitives"]:
                part["material"] = remap[part["material"]]
        from copy import deepcopy

        # Masked lights can share a nested PBR dictionary with the housing.
        # Copy independently so the chunk-local texture index is remapped once.
        materials = [deepcopy(g["materials"][k]) for k in material_ids]
        images, tex, views, textures = [], [], [], {}
        blob = bytearray()
        for mat in materials:
            for slot in (mat.get("emissiveTexture"), mat["pbrMetallicRoughness"].get("baseColorTexture")):
                if slot is None:
                    continue
                index = slot["index"]
                if index not in textures:
                    image = g["images"][g["textures"][index]["source"]]
                    raw = self.image_bytes[image["bufferView"]]
                    views.append(dict(buffer=0, byteOffset=len(blob), byteLength=len(raw)))
                    blob.extend(raw)
                    blob.extend(b"\0" * (-len(blob) % 4))
                    textures[index] = len(tex)
                    tex.append(dict(source=len(images)))
                    images.append(dict(image, bufferView=len(views) - 1))
                slot["index"] = textures[index]
        for a in g["accessors"]:
            a["bufferView"] += len(views)
        views.extend(dict(v, byteOffset=v["byteOffset"] + len(blob)) for v in g["bufferViews"])
        total = len(blob) + len(self.data)
        chunk = dict(
            g, materials=materials, images=images, textures=tex, bufferViews=views, buffers=[dict(byteLength=total)]
        )
        head = json.dumps({k: v for k, v in chunk.items() if v}, separators=(",", ":")).encode()
        head += b" " * (-len(head) % 4)
        name = f"lumen{len(self.chunks):03}.glb"
        with (self.path / name).open("wb") as f:
            f.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + total, len(head), b"JSON"))
            f.write(head)
            f.write(struct.pack("<I4s", total, b"BIN\0"))
            f.write(blob)
            f.write(self.data)
        self.shared.files.append((self.path / name, 28 + len(head) + len(blob)))
        self.chunks.append(name)
        self.data.clear()
        g["bufferViews"].clear()
        g["scenes"][0]["nodes"].clear()
        for name in ("nodes", "meshes", "accessors"):
            g[name].clear()

    def geometry(self, obj, rel, parts):
        mesh = obj.data

        def read(rows, attr, n=1, dtype="f"):
            x = np.empty((len(rows), n), dtype)
            rows.foreach_get(attr, x.ravel())
            return x

        v = read(mesh.vertices, "co", 3)
        n = read(mesh.vertices, "normal", 3)
        triangles = mesh.loop_triangles
        f = read(triangles, "vertices", 3, "i")
        ids = read(triangles, "material_index", 1, "i").ravel()
        if not len(f):
            return
        xyz, normals = v, n
        m = GL @ np.asarray(rel, dtype="f")[:3]
        v = v @ m[:, :3].T + m[:, 3]
        n = n @ (GL @ np.asarray(rel.to_3x3().inverted_safe(), dtype="f").T).T
        n /= np.maximum(1e-9, np.linalg.norm(n, axis=1, keepdims=True))
        if rel.is_negative:
            f = f[:, ::-1]
        uv = np.zeros((len(v), 2), "f")
        if mesh.uv_layers.active:
            loop = read(mesh.loops, "vertex_index", 1, "i").ravel()
            uv[loop] = read(mesh.uv_layers.active.data, "uv", 2)
            uv[:, 1] = 1 - uv[:, 1]
        for i in np.unique(ids):
            mat = obj.material_slots[i].material if i < len(obj.material_slots) else None
            if mat:
                mat = mat.original
            coords = coordinates(obj, sampler(mat), xyz, normals, uv)
            face = f[ids == i]
            if mat in self.masks:
                mid = self.material(mat)
                for lit, chunk in split_indicator(xyz, v, n, coords, face, self.masks[mat]):
                    if not lit and mid not in self.unlit:
                        base = dict(self.g["materials"][mid], name=f"Unlit{mid:05}", emissiveFactor=[0.0] * 3)
                        base.pop("emissiveTexture", None)
                        self.unlit[mid] = self.add("materials", base)
                        if mid in self.translucent:
                            self.translucent.add(self.unlit[mid])
                    parts[mid if lit else self.unlit[mid]].append(chunk)
            elif len(face) != len(f):
                sub, index = np.unique(face, return_inverse=True)
                parts[self.material(mat)].append((v[sub], n[sub], coords[sub], index.reshape(-1, 3)))
            else:
                parts[self.material(mat)].append((v, n, coords, f))

    def release_static(self, skins, supports):
        # Never touch the source files. This worker will only use UE after
        # publishing its stage. Keep transforms, materials and dynamic meshes.
        keep = {ob.data for ob, _ in skins}
        keep.update(mesh for _, panels in supports for mesh, _, _ in panels)
        keep.update(ob.data for ob in self.objects if ob.type == "MESH")
        for obj in bpy.data.objects:
            if obj.type != "MESH" or obj.data in keep:
                continue
            if any(slot.material in self.track_mats for slot in obj.material_slots):
                keep.add(obj.data)
        for mesh in self.static_meshes:
            if mesh not in keep and not mesh.shape_keys and len(mesh.vertices):
                mesh.clear_geometry()
        self.static_meshes.clear()
        bpy.context.view_layer.update()
        # Cycles never runs in this worker. Return freed export allocations
        # before the separate editor starts its import.
        import ctypes
        import gc

        gc.collect()
        trim = getattr(ctypes.CDLL(None), "malloc_trim", None)
        if trim is not None:
            trim(0)

    def deform(self, liquids):
        import vapour
        import water_fx

        layers = defaultdict(list)
        for obj in liquids:
            if not obj.hide_render:
                kind = "Tea" if "tea" in obj.data.materials[0].name.lower() else "Water"
                layers[self.liquid_meshes[kind]].append((obj, None))
        for obj in water_fx._objs.values():
            if not obj.hide_render:
                for i, name in enumerate(("Water", "Foam")):
                    layers[self.liquid_meshes[name]].append((obj, i))
        for obj in vapour._ACTIVE.values():
            if not obj.hide_render:
                layers[self.liquid_meshes["Steam"]].append((obj, None))
        for label, ob in self.skin_objects.items():
            if not ob.hide_render:
                layers[label].append((ob, None))
        manifest = {}
        with (self.path / "deform.bin").open("wb") as stream:
            for label in [*self.liquid_meshes.values(), *self.skin_objects]:
                pieces = []
                start = 0
                for ob, index in layers[label]:
                    mesh = ob.data
                    count = len(mesh.vertices)
                    if count == 0:
                        continue
                    v, n = np.empty((2, count, 3), "f")
                    mesh.vertices.foreach_get("co", v.ravel())
                    if label in self.skin_objects:
                        # Resident vertices are world-space. Repeated rigid frames
                        # need neither triangulation nor another UE upload.
                        old = self.previous_skin.get(label)
                        if old is not None and old[0] == ob.matrix_world and np.array_equal(old[1], v):
                            start = -1
                            break
                        self.previous_skin[label] = (ob.matrix_world.copy(), v.copy())
                    mesh.vertices.foreach_get("normal", n.ravel())
                    mat = np.asarray(ob.matrix_world)
                    m = UE @ mat[:3, :3]
                    xyz = (v @ m.T + UE @ mat[:3, 3]) * 100.0
                    normal = n @ np.linalg.pinv(m)
                    normal /= np.maximum(1e-9, np.linalg.norm(normal, axis=1, keepdims=True))
                    tri = np.empty((len(mesh.loop_triangles), 3), "i")
                    mesh.loop_triangles.foreach_get("vertices", tri.ravel())
                    if index is not None:
                        ids = np.empty(len(tri), "i")
                        mesh.loop_triangles.foreach_get("material_index", ids)
                        tri = tri[ids == index]
                    if not len(tri):
                        continue
                    tex = np.zeros((count, 2), "d")
                    if mesh.uv_layers.active:
                        vi = np.empty(len(mesh.loops), "i")
                        mesh.loops.foreach_get("vertex_index", vi)
                        uv = np.empty((len(vi), 2), "f")
                        mesh.uv_layers.active.data.foreach_get("uv", uv.ravel())
                        tex[vi] = uv
                        tex[:, 1] = 1 - tex[:, 1]
                    pieces.append((xyz, normal, tex, tri + start))
                    start += count
                if start == -1:
                    continue
                if not start:
                    self.previous_skin.pop(label, None)
                data = b"".join(np.ascontiguousarray(np.concatenate(parts)).tobytes() for parts in zip(*pieces))
                signature = hashlib.blake2s(data, digest_size=12).digest()
                if signature != self.layers.get(label):
                    self.layers[label] = signature
                    manifest[label] = [start, sum(len(x[3]) * 3 for x in pieces)]
                    stream.write(data)
        return manifest

    def update(self, liquids):
        result = dict(chunks=self.chunks, objects={}, lights=[], translucent=[], materials={})
        if not self.sent_poses:
            result["instances"] = self.instances
        for ob, ids, label in self.tracks:
            if isinstance(ob, str):
                if label not in self.sent_poses:
                    result["objects"][label] = None
                    result["translucent"].append(label)
                continue
            matrix = ob.matrix_world
            if ob in self.parents:
                anchor, children = self.parents[ob]
                matrix = anchor.matrix_world
                for child in children:
                    matrix = matrix @ child.matrix_parent_inverse @ child.matrix_basis
            old = self.pose_cache.get(label)
            if old is None or old[0] != matrix:
                old = matrix.copy(), pose(matrix)
                self.pose_cache[label] = old
            current = None if ob.hide_render else old[1]
            if label not in self.sent_poses or self.sent_poses[label] != current:
                result["objects"][label] = current
                if self.translucent.intersection(ids):
                    result["translucent"].append(label)
        # This process sees only captures the single consumer actually selected.
        # Dropping a pending snapshot upstream can never discard a transform delta.
        self.sent_poses.update(result["objects"])
        for ob in self.lights:
            light = ob.data
            if ob.name.startswith("sky_portal"):
                continue
            loc = ob.matrix_world @ Matrix.Rotation(math.pi / 2, 4, "Y")
            result["lights"].append(
                [
                    ob.name,
                    light.type,
                    pose(loc),
                    list(light.color),
                    light.energy if not ob.hide_render else 0.0,
                    getattr(light, "size", 0.12),
                ]
            )
        for mat in self.track_mats:
            if mat in self.materials:
                rgb, alpha, rough, metal, im, glow = surface(mat)
                name = f"Surface{self.materials[mat]:05}"
                image_id = None
                if mat in self.masks:
                    # A pilot emits independently of the dark plastic albedo.
                    # Scale the Blender mask for the locked indoor exposure.
                    glow = [value * 120.0 for value in glow]
                elif im:
                    token = (im.name, im.as_pointer())
                    if token not in self.pictures:
                        pic = pixels(im)
                        if pic:
                            image_id = hashlib.sha256(pic.tobytes()).hexdigest()
                            pic.save(self.path / (image_id + ".png"))
                            self.pictures[token] = image_id
                    image_id = self.pictures.get(token)
                result["materials"][name] = [rgb, glow, image_id]
        if not hasattr(self, "outdoor"):
            self.outdoor = next(
                (f"Surface{idx:05}" for mat, idx in self.materials.items() if mat and mat.name == "backdrop"), None
            )
        if self.outdoor:
            # The projected sky texture stands in for the distant environment.
            # Its display-referred JPEG cannot retain the intensity of the EXR.
            result["materials"][self.outdoor] = [[1.0, 1.0, 1.0], [18.0, 18.0, 18.0], None]
        result["layers"] = self.deform(liquids)
        (self.path / "lumen.json").write_text(json.dumps(result))


stage = None


def publish(path, geoms, holders, skins, targets, liquids, supports, *metadata):
    global stage
    if stage is None:
        stage = Stage(path, targets)
        stage.collect(geoms, holders, skins)
        stage.release_static(skins, supports)
    stage.update(liquids)
    bindings(stage, geoms, holders, skins, targets, *metadata)


def bindings(stage, geoms, holders, skins, targets, local, lights, slots, hidden, heads, look):
    """Bake Blender's parent graph into one rigid offset per visual actor."""
    anchors = {o: ("geom", i, Matrix.Identity(4)) for i, o in enumerate(geoms)}
    anchors.update({o: ("body", i, local[i]) for i, o in enumerate(holders)})
    labels = {o: key for o, _, key in stage.tracks}
    joints = {(i, k): j for j, (i, k, _) in enumerate(slots)}
    graph, channels = {}, {}
    for obj, _, key in stage.tracks:
        if isinstance(obj, str) or key in stage.skin_objects:
            continue
        root = obj
        offset = Matrix.Identity(4)
        while root.parent and root not in anchors:
            basis = Matrix([list(v) for v in root["rest_basis"]]) if "rest_basis" in root else root.matrix_basis
            offset = root.matrix_parent_inverse @ basis @ offset
            root = root.parent
        if root not in anchors:
            continue
        kind, i, pre = anchors[root]
        slot = obj.get("state_slot")
        select = None
        if slot is not None:
            k, j = map(int, slot.split(":"))
            select = [joints[i, k], j]
        graph[key] = [kind, i, np.asarray(pre @ offset).tolist(), select, bool(hidden.get(obj, False))]
    for name, entries in targets.items():
        links = []
        for entry in entries:
            e = dict(entry)
            obj = e.pop("ref")
            kind = e["kind"]
            if kind in ("holder", "alias"):
                e["ref"] = obj
            elif kind == "light":
                if obj not in lights:
                    continue
                lamp, power = lights[obj]
                e.update(ref=lamp.name, watts=power)
            elif kind in ("object", "material"):
                mats = [obj] if kind == "material" else [s.material for s in obj.material_slots if s.material]
                if kind == "object":
                    e["ref"] = labels.get(obj)
                    if obj.type == "LIGHT":
                        e.update(kind="light", ref=obj.name, watts=obj.get("energy_rest", obj.data.energy))
                    else:
                        e.setdefault("value", obj.get("value_mode") or "rot_y")
                        e.setdefault("rest", obj.get("rest_deg", 0.0))
                        e.setdefault("sign", obj.get("sign", 1.0))
                        pivot = e.get("pivot", obj.get("pivot"))
                        if isinstance(pivot, str):
                            import fnmatch

                            from mathutils import Vector

                            hub = next(
                                (
                                    o
                                    for o in bpy.data.objects
                                    if o.parent == obj.parent and fnmatch.fnmatch(o.name, pivot + "*")
                                ),
                                None,
                            )
                            pivot = None
                            if hub:
                                pivot = sum((Vector(c) for c in hub.bound_box), Vector()) / 8.0
                                if e.get("pivot_world"):
                                    pivot = obj.matrix_world.inverted() @ (hub.matrix_world @ pivot)
                        e["pivot"] = list(pivot) if pivot is not None else [0, 0, 0]
                e["surfaces"] = []
                for mat in mats:
                    if mat not in stage.materials:
                        continue
                    bs = (
                        next((n for n in mat.node_tree.nodes if n.type == "BSDF_PRINCIPLED"), None)
                        if mat.node_tree
                        else None
                    )
                    rgb = list(bs.inputs["Emission Color"].default_value[:3]) if bs else [1, 1, 1]
                    rest = mat.get("emit_rest", 0)
                    strength = e.get("emit") or mat.get("emit_max") or (rest if rest > 0 else 5)
                    e["surfaces"].append(
                        [
                            f"Surface{stage.materials[mat]:05}",
                            rgb,
                            strength,
                            mat in stage.masks,
                            mat.get("image_folder"),
                        ]
                    )
            links.append(e)
        if links:
            channels[name] = links
    skinmap = {key: int(ob["skin_index"]) for key, ob in stage.skin_objects.items() if not ob.hide_render}
    arrays = {}
    for i, head in heads.items():
        for k in ("ai", "ar", "ei", "ed", "bi", "bd"):
            arrays[f"{i}_{k}"] = getattr(head, k)
    np.savez(stage.path / "heads.npz", **arrays)
    light_parents = {}
    for ob in stage.lights:
        if ob.parent in anchors:
            kind, i, pre = anchors[ob.parent]
            rel = pre @ ob.matrix_parent_inverse @ ob.matrix_basis @ Matrix.Rotation(math.pi / 2, 4, "Y")
            light_parents[ob.name] = [kind, i, np.asarray(rel).tolist()]
    table = dict(
        graph=graph,
        channels=channels,
        slots=[v.tolist() for _, _, v in slots],
        skins=skinmap,
        liquids=stage.liquid_meshes,
        images=look.get("images", {}),
        image_dirs=look.get("image_dirs", []),
        light_parents=light_parents,
    )
    (stage.path / "bindings.json").write_text(
        json.dumps(table, allow_nan=False, default=lambda a: np.asarray(a).tolist())
    )
