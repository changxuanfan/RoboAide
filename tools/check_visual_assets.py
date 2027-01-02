"""Validate body-local GLB geometry and opening bindings without an editor."""

import argparse
import hashlib
import io
import json
import sys
from pathlib import Path

import numpy as np
import zstandard
from PIL import Image

if __name__ == "__main__":
    _root = Path(__file__).resolve().parents[1]
    sys.path[:0] = [str(_root / "src"), str(_root)]

from robocare import paths
from robocare.render import rigs
from robocare.render.gltf import Chunk
from tools.object_visuals import check_bindings


def arrays(source, primitive):
    """Return validated, read-only views. Accessor packing is checked by Chunk."""
    doc = source.doc
    arrays = []
    for key, width in (("POSITION", 3), ("NORMAL", 3), ("TEXCOORD_0", 2)):
        a = doc["accessors"][primitive["attributes"][key]]
        if a["type"] != f"VEC{width}":
            raise ValueError(f"Invalid {key} dimensions")
        arr = np.frombuffer(source.view(a["bufferView"]), "<f4").reshape(-1, width)
        if not np.isfinite(arr).all() or (arrays and len(arr) != len(arrays[0])):
            raise ValueError(f"Invalid {key} values or count")
        if key == "POSITION" and (
            not np.array_equal(arr.min(axis=0), np.asarray(a["min"], "<f4"))
            or not np.array_equal(arr.max(axis=0), np.asarray(a["max"], "<f4"))
        ):
            raise ValueError("Stale POSITION bounds")
        arrays.append(arr)
    a = doc["accessors"][primitive["indices"]]
    index = np.frombuffer(source.view(a["bufferView"]), "<u4")
    if a["type"] != "SCALAR" or index.size % 3 or index.max() >= len(arrays[0]):
        raise ValueError("Invalid triangle indices")
    return *arrays, index.reshape(-1, 3)


def invalid_normals(normals):
    return np.abs(np.linalg.norm(normals.astype(np.float64), axis=1) - 1) > 1e-5


def check_material(material):
    """Check glTF factors before UE can silently clamp or discard them."""
    pbr = material["pbrMetallicRoughness"]
    for fields, key, width in (
        (pbr, "baseColorFactor", 4),
        (pbr, "metallicFactor", 1),
        (pbr, "roughnessFactor", 1),
        (material, "emissiveFactor", 3),
    ):
        if key not in fields:
            continue
        values = [fields[key]] if width == 1 else fields[key]
        if (
            not isinstance(values, list)
            or len(values) != width
            or not all(type(v) in (int, float) and 0 <= v <= 1 for v in values)
        ):
            raise ValueError(f"Invalid {key} in {material['name']}")
    if material.get("alphaMode", "OPAQUE") not in ("OPAQUE", "MASK", "BLEND"):
        raise ValueError(f"Invalid alphaMode in {material['name']}")


def validate(source, images, *, repair=False):
    doc = source.doc
    if not doc.get("buffers") or not doc.get("nodes"):
        raise ValueError("A published GLB must include an embedded buffer and a flat scene")
    ranges = sorted((v.get("byteOffset", 0), v["byteLength"]) for v in doc["bufferViews"])
    if any(a + n > b for (a, n), (b, _) in zip(ranges, ranges[1:])):
        raise ValueError("Overlapping bufferViews are unsupported")
    if any(not mat.get("name") for mat in doc["materials"]):
        raise ValueError("Expected named materials")
    for material in doc["materials"]:
        check_material(material)
    views = {}
    duplicate = False
    bad = []
    for number, mesh in enumerate(doc["meshes"]):
        if not mesh["primitives"]:
            raise ValueError(f"Empty mesh {mesh['name']!r}")
        for slot, p in enumerate(mesh["primitives"]):
            for field, i in p["attributes"].items():
                v = doc["accessors"][i]["bufferView"]
                previous, ref = views.setdefault(v, (field, i))
                if previous != field:
                    raise ValueError("Shared view across different attributes")
                if ref != i and "byteStride" not in doc["bufferViews"][v]:
                    duplicate = True
            _, normals, _, _ = arrays(source, p)
            if invalid_normals(normals).any():
                bad.append((number, slot))
    if not repair and (duplicate or bad):
        raise ValueError("Duplicate attribute accessors or non-unit normals")
    for im in doc.get("images", []):
        if im["bufferView"] in views:
            raise ValueError("Image data overlaps vertex data")
        view = source.view(im["bufferView"])
        key = hashlib.sha256(view).digest(), im["mimeType"]
        if key not in images:
            with Image.open(io.BytesIO(view)) as pic:
                if pic.get_format_mimetype() != im["mimeType"]:
                    raise ValueError("Incorrect embedded image MIME type")
                pic.verify()
            images.add(key)
    return duplicate, bad


def check_meshes(path, images):
    source = Chunk(path)
    validate(source, images)
    return {m["name"]: len(m["primitives"]) for m in source.doc["meshes"]}


def check_object(folder, meshes):
    desc = json.loads((folder / "object.json").read_bytes())
    path = folder / "visual.json"
    parts = json.loads(path.read_bytes()) if path.exists() else {}
    for part, row in desc["bodies"].items():
        if row["visual"] and part not in parts and part not in meshes:
            raise ValueError(f"Missing visible body {part}")
    check_bindings(desc, meshes, parts)


def _check_rigs(root, keys, owners, release):
    index = rigs.index(root)
    if index is None:
        if release:
            raise ValueError("Missing visual/rigs.json.zst")
        return
    if index["layouts"].keys() != keys or index["sidecars"].keys() != owners:
        raise ValueError("Rig index differs from installed layouts or object owners")
    if release:
        # A development edit intentionally invalidates its published binding.
        # Only a release requires the recorded sidecar hashes to match.
        for name in sorted(owners):
            path = root / "objects" / name / "visual.json"
            digest = hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
            if index["sidecars"][name] != digest:
                raise ValueError(f"Stale rig index for {name}/visual.json")


def check(root, *, release=False):
    if root.is_file():
        if release:
            raise ValueError("Release checks require a complete pack directory")
        print(f"{len(check_meshes(root, set()))} meshes verified in {root}")
        return
    images, meshes = set(), {}
    for path in sorted(root.rglob("*.glb")):
        try:
            meshes[path.relative_to(root).as_posix()] = check_meshes(path, images)
        except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            raise ValueError(f"{path}: {exc}") from exc
    objects = list((root / "objects").iterdir())
    for folder in objects:
        try:
            check_object(folder, meshes[f"objects/{folder.name}/mesh.glb"])
        except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
            raise ValueError(f"{folder}: {exc}") from exc
    visual = root / "visual"
    index = json.loads((visual / "index.json").read_bytes())
    keys = {key for layouts in index.values() for key in layouts}
    if not keys or {p.name for p in (visual / "layouts").iterdir()} != {k + ".json.zst" for k in keys}:
        raise ValueError("Layout index differs from installed files")
    variants = visual / "variants.json"
    if variants.is_file():
        for key, choices in json.loads(variants.read_bytes()).items():
            if not choices or not any(key in row and set(choices.values()) <= set(row) for row in index.values()):
                raise ValueError(f"{key}: unknown or incompatible layout variant")
    owners = set()
    for key in sorted(keys):
        data = (visual / "layouts" / (key + ".json.zst")).read_bytes()
        recipe = json.loads(zstandard.ZstdDecompressor().decompress(data, max_output_size=64 << 20))
        scene = recipe["scene"]
        if release:
            lights = set()
            for light in scene["lights"]:
                if len(light) < 6:
                    raise ValueError(f"{key}: incomplete light")
                name, kind, pose, rgb, power, size, *_ = light
                if name in lights or kind not in {"SUN", "POINT", "AREA", "SPOT"}:
                    raise ValueError(f"{key}: duplicate or unknown light {name}")
                if (
                    len(rgb) != 3
                    or not np.isfinite([*pose, *rgb, power, size]).all()
                    or min(rgb) < 0
                    or power < 0
                    or size <= 0
                ):
                    raise ValueError(f"{key}: invalid light parameters for {name}")
                lights.add(name)
            channels = recipe["bindings"]["channels"]
            for name, links in channels.items():
                for link in links:
                    kind, ref = link.get("kind"), link.get("ref")
                    if (kind == "light" and ref not in lights) or (kind == "alias" and ref not in channels):
                        raise ValueError(f"{key}: {name} refers to missing {kind} target {ref!r}")
        owners.update(row[1] for row in recipe["bodies"])
        chunks = scene["chunks"]
        if (
            len(chunks) != len(recipe["groups"])
            or len(set(chunks)) != len(chunks)
            or any(Path(leaf).name != leaf or not leaf.endswith(".glb") for leaf in chunks)
        ):
            raise ValueError(f"{key}: invalid GLB chunks")
        names = set()
        for group in recipe["groups"]:
            if not group:
                raise ValueError(f"{key}: empty GLB group")
            for owner, mesh, actor, slots in group:
                if actor in names or meshes[owner].get(mesh) != len(slots):
                    raise ValueError(f"{key}: incompatible binding for {owner}/{mesh}")
                names.add(actor)
        instances = scene["instances"]
        if (
            names & instances.keys()
            or names | instances.keys() != scene["objects"].keys()
            or not set(instances.values()) <= names
        ):
            raise ValueError(f"{key}: missing or duplicate mesh or instance")
        for actor, (owner, label, slots) in recipe.get("copies", {}).items():
            if actor not in instances or meshes[owner].get(label) != len(slots):
                raise ValueError(f"{key}: missing copy {owner}/{label}")
        for leaf in recipe["aux"].values():
            if Path(leaf).name != leaf or not (visual / "shared" / leaf).is_file():
                raise ValueError(f"{key}: missing shared file {leaf}")
    if not owners <= {folder.name for folder in objects}:
        raise ValueError("Visual layout refers to an unknown object owner")
    _check_rigs(root, keys, owners, release)
    print(f"{len(objects)} objects, {len(meshes)} GLBs, {len(images)} embedded images, {len(keys)} layouts verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", default=Path(paths.ASSETS))
    parser.add_argument(
        "--release", action="store_true", help="Require a complete rig index with matching visual.json hashes"
    )
    args = parser.parse_args()
    check(args.root, release=args.release)
