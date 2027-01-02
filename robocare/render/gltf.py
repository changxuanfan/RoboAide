"""Self-contained GLB 2.0 parts. Geometry uses metres, local to a physics body."""

import copy
import hashlib
import io
import json
import mmap
import struct
from collections import defaultdict

import numpy as np


def _slots(material):
    """Keep colour, linear masks and tangent normals in distinct UE import classes."""
    pbr = material["pbrMetallicRoughness"]
    for role, fields, key in (
        ("color", pbr, "baseColorTexture"),
        ("color", material, "emissiveTexture"),
        ("normal", material, "normalTexture"),
        ("mask", pbr, "metallicRoughnessTexture"),
        ("mask", material, "occlusionTexture"),
    ):
        if key in fields:
            yield role, fields[key]


def write_glb(stream, doc, data):
    """Write the two GLB 2.0 chunks, padding each to four bytes."""
    head = json.dumps(doc, separators=(",", ":"), allow_nan=False).encode()
    head += b" " * (-len(head) % 4)
    tail = b"\0" * (-len(data) % 4)
    size = len(data) + len(tail)
    stream.write(struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + size, len(head), b"JSON"))
    stream.write(head)
    stream.write(struct.pack("<I4s", size, b"BIN\0"))
    stream.write(data)
    stream.write(tail)


_IDENTITY = {
    "matrix": [1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1],
    "translation": [0, 0, 0],
    "rotation": [0, 0, 0, 1],
    "scale": [1, 1, 1],
}


def _check_local(doc):
    """Reject features that would silently change appearance when extracting named meshes."""
    if doc["asset"]["version"] != "2.0" or any(
        doc.get(key) for key in ("animations", "skins", "extensionsUsed", "extensionsRequired")
    ):
        raise ValueError("Expected static glTF 2.0 without extensions")
    meshes = doc["meshes"]
    if "nodes" in doc or "scenes" in doc:
        nodes = doc["nodes"]
        if (
            doc.get("scene", 0) != 0
            or len(nodes) != len(meshes)
            or sorted(n["mesh"] for n in nodes) != list(range(len(meshes)))
            or len(doc["scenes"]) != 1
            or sorted(doc["scenes"][0]["nodes"]) != list(range(len(nodes)))
        ):
            raise ValueError("Expected one flat scene with one node per body-local mesh")
        for node in nodes:
            if (
                node.get("children")
                or "skin" in node
                or "weights" in node
                or any(node.get(k, v) != v for k, v in _IDENTITY.items())
                or ("matrix" in node and ("scale" in node or "translation" in node or "rotation" in node))
            ):
                raise ValueError("Bake node transforms into body-local vertices and normals before export")
    names = {mesh["name"] for mesh in meshes}
    if not meshes or not all(names) or len(names) != len(meshes):
        raise ValueError("Expected unique non-empty mesh names")
    for mesh in meshes:
        for p in mesh["primitives"]:
            if (
                not 0 <= p["material"] < len(doc["materials"])
                or p["indices"] < 0
                or any(i < 0 for i in p["attributes"].values())
            ):
                raise ValueError(f"Invalid references in mesh {mesh['name']}")
            if p.get("mode", 4) != 4 or "targets" in p or p["attributes"].keys() - {"POSITION", "NORMAL", "TEXCOORD_0"}:
                raise ValueError("Expected static indexed triangles with body-local positions, normals and UVs")
    for image in doc.get("images", ()):
        if image["bufferView"] < 0 or "uri" in image or image["mimeType"] not in ("image/png", "image/jpeg"):
            raise ValueError("Embed PNG or JPEG textures in the GLB")
    for texture in doc.get("textures", ()):
        if (
            type(texture["source"]) is not int
            or not 0 <= texture["source"] < len(doc.get("images", ()))
            or "sampler" in texture
        ):
            raise ValueError("Use default texture sampling")
    for mat in doc["materials"]:
        for _, slot in _slots(mat):
            if (
                not isinstance(slot, dict)
                or slot.get("texCoord", 0) != 0
                or type(slot.get("index")) is not int
                or not 0 <= slot["index"] < len(doc.get("textures", ()))
                or slot.get("extensions")
            ):
                raise ValueError("Expected an embedded texture on TEXCOORD_0 without transforms")
        strength = mat.get("occlusionTexture", {}).get("strength", 1)
        scale = mat.get("normalTexture", {}).get("scale", 1)
        if type(strength) not in (int, float) or not 0 <= strength <= 1:
            raise ValueError("Invalid occlusion strength")
        if type(scale) not in (int, float) or not np.isfinite(scale):
            raise ValueError("Invalid normal scale")


def _references(doc, size):
    """Identical tightly packed accessors must reuse a single index in derived GLBs."""
    if "buffers" in doc:
        buffers = doc["buffers"]
        if len(buffers) != 1 or "uri" in buffers[0] or not 0 <= size - buffers[0]["byteLength"] <= 3:
            raise ValueError("Expected one embedded GLB buffer")
        size = buffers[0]["byteLength"]
    views = doc["bufferViews"]
    for view in views:
        start = view.get("byteOffset", 0)
        if view["buffer"] != 0 or start < 0 or not 0 < view["byteLength"] <= size - start:
            raise ValueError("Invalid GLB bufferView bounds")
    first = {}
    refs = []
    for i, row in enumerate(doc["accessors"]):
        idx = row["bufferView"]
        view = views[idx]
        width = {"SCALAR": 4, "VEC2": 8, "VEC3": 12}.get(row["type"])
        if (
            idx < 0
            or "sparse" in row
            or row.get("byteOffset", 0)
            or row.get("normalized")
            or width is None
            or row["componentType"] != (5125 if width == 4 else 5126)
            or view.get("byteStride", width) != width
            or view.get("byteOffset", 0) % 4
            or row["count"] * width != view["byteLength"]
        ):
            raise ValueError(f"Expected a tightly packed float32 vector or uint32 index accessor {i}")
        ref = first.setdefault(idx, i)
        if row != doc["accessors"][ref]:
            raise ValueError(f"Conflicting accessor descriptors on bufferView {idx}")
        refs.append(ref)
    return refs


class Chunk:
    """Indexed triangles with embedded PBR textures. All views are tightly packed."""

    def __init__(self, path):
        with path.open("rb") as stream:
            # A full home can map more sources than the process file limit.
            # No resize or fstat is needed after mapping a read-only GLB.
            self.data = mmap.mmap(stream.fileno(), 0, access=mmap.ACCESS_READ, trackfd=False)
        if len(self.data) < 28:
            raise ValueError(f"Truncated GLB header in {path}")
        magic, version, size, n, kind = struct.unpack_from("<4sIII4s", self.data)
        if magic != b"glTF" or version != 2 or size != len(self.data) or kind != b"JSON":
            raise ValueError("Invalid Lumen GLB")
        self.start = n + 28
        if (
            n % 4
            or size % 4
            or self.start >= size
            or struct.unpack_from("<I4s", self.data, 20 + n) != (size - self.start, b"BIN\0")
        ):
            raise ValueError(f"Invalid GLB chunks in {path}")
        self.doc = json.loads(self.data[20 : 20 + n])
        try:
            _check_local(self.doc)
            self.refs = _references(self.doc, size - self.start)
        except (KeyError, IndexError, TypeError, ValueError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
        self.image_digests = [
            hashlib.sha256(self.view(im["bufferView"])).hexdigest() for im in self.doc.get("images", [])
        ]
        self.materials = []
        for source in self.doc["materials"]:
            mat = copy.deepcopy(source)
            mat.pop("name")
            for _, slot in _slots(mat):
                slot["index"] = self.image_digests[self.doc["textures"][slot["index"]]["source"]]
            self.materials.append(json.dumps(mat, sort_keys=True).encode())

    def view(self, index):
        row = self.doc["bufferViews"][index]
        start = self.start + row.get("byteOffset", 0)
        return memoryview(self.data)[start : start + row["byteLength"]]

    def signature(self, mesh):
        # Match topology, UVs, PBR values and actual texture bytes before
        # allowing the exporter's float32 transform roundoff on local vectors.
        key = hashlib.sha256()
        vectors, names = [], []
        for part in mesh["primitives"]:
            mid = part["material"]
            names.append(self.doc["materials"][mid]["name"])
            key.update(self.materials[mid])
            if not names[-1].startswith("Surface"):
                key.update(names[-1].encode())
            for field, index in [("indices", part["indices"]), *sorted(part["attributes"].items())]:
                a = self.doc["accessors"][index]
                v = a["bufferView"]
                key.update(json.dumps([field, a["componentType"], a["type"], a["count"]]).encode())
                if field in ("POSITION", "NORMAL"):
                    vectors.append(v)
                else:
                    key.update(self.view(v))
        # A single UE material slot may never drive two independent channels.
        key.update(str([names.index(n) for n in names]).encode())
        return key.hexdigest(), vectors, names

    def matches(self, vectors, other, refs):
        for a, b in zip(vectors, refs, strict=True):
            x = np.frombuffer(self.view(a), "<f4")
            y = np.frombuffer(other.view(b), "<f4")
            if x.shape != y.shape or not np.max(np.abs(x - y), initial=0) <= 1e-5:
                return False
        return True

    def subset(self, meshes):
        """Copy only views reachable from new mesh parts. Preserve slot names."""
        g = self.doc
        out = dict(
            asset=g["asset"],
            scenes=[dict(nodes=list(range(len(meshes))))],
            nodes=[dict(name=m["name"], mesh=i) for i, m in enumerate(meshes)],
            meshes=copy.deepcopy(meshes),
        )
        indices = defaultdict(dict)
        data = bytearray()

        def take(table, i):
            if table == "accessors":
                i = self.refs[i]
            if i in indices[table]:
                return indices[table][i]
            row = copy.deepcopy(g[table][i])
            target = out.setdefault(table, [])
            indices[table][i] = index = len(target)
            target.append(row)
            if table == "bufferViews":
                row["byteOffset"] = len(data)
                data.extend(self.view(i))
                data.extend(b"\0" * (-len(data) % 4))
            elif table in ("accessors", "images"):
                row["bufferView"] = take("bufferViews", row["bufferView"])
            elif table == "textures":
                row["source"] = take("images", row["source"])
            elif table == "materials":
                for _, slot in _slots(row):
                    slot["index"] = take("textures", slot["index"])
            return index

        for mesh in out["meshes"]:
            for p in mesh["primitives"]:
                p["material"] = take("materials", p["material"])
                p["indices"] = take("accessors", p["indices"])
                p["attributes"] = {k: take("accessors", i) for k, i in p["attributes"].items()}
        out["buffers"] = [dict(byteLength=len(data))]
        buf = io.BytesIO()
        write_glb(buf, out, data)
        return buf.getvalue()


class Assembly:
    """Join named meshes into one import unit. Keep material names local to each binding."""

    def __init__(self):
        self.doc = dict(asset={"version": "2.0"}, scenes=[{"nodes": []}], nodes=[], meshes=[])
        self.data = bytearray()
        self.images = {}
        self.materials = {}
        self.accessors = {}

    def add(self, table, value):
        rows = self.doc.setdefault(table, [])
        rows.append(value)
        return len(rows) - 1

    def view(self, data):
        i = self.add("bufferViews", dict(buffer=0, byteOffset=len(self.data), byteLength=len(data)))
        self.data.extend(data)
        self.data.extend(b"\0" * (-len(self.data) % 4))
        return i

    def texture(self, role, image, view):
        # A normal map and a colour image need different UE texture settings,
        # even if the source encoded both using exactly the same bytes.
        digest = role, hashlib.sha256(view).digest()
        if digest not in self.images:
            idx = self.add("images", dict(image, name=f"Pic{len(self.images):05}", bufferView=self.view(view)))
            self.images[digest] = self.add("textures", dict(source=idx))
        return self.images[digest]

    def material(self, source, mid, name):
        key = name, source.materials[mid]
        if key not in self.materials:
            mat = copy.deepcopy(source.doc["materials"][mid])
            mat["name"] = name
            for role, slot in _slots(mat):
                texture = source.doc["textures"][slot["index"]]
                image = source.doc["images"][texture["source"]]
                view = source.view(image["bufferView"])
                slot["index"] = self.texture(role, image, view)
            self.materials[key] = self.add("materials", mat)
        return self.materials[key]

    def mesh(self, source, mesh, label, slots):
        def accessor(i):
            key = source, source.refs[i]
            if key not in self.accessors:
                a = source.doc["accessors"][i]
                v = self.view(source.view(a["bufferView"]))
                self.accessors[key] = self.add("accessors", dict(a, bufferView=v))
            return self.accessors[key]

        parts = []
        for p, name in zip(mesh["primitives"], slots, strict=True):
            attrs = {k: accessor(i) for k, i in p["attributes"].items()}
            parts.append(
                dict(
                    attributes=attrs,
                    indices=accessor(p["indices"]),
                    material=self.material(source, p["material"], name),
                    mode=4,
                )
            )
        mid = self.add("meshes", dict(name=label, primitives=parts))
        self.doc["scenes"][0]["nodes"].append(self.add("nodes", dict(name=label, mesh=mid)))

    def write(self, path):
        self.doc["buffers"] = [dict(byteLength=len(self.data))]
        tmp = path.with_suffix(".part")
        with tmp.open("wb") as f:
            write_glb(f, self.doc, self.data)
        tmp.replace(path)
