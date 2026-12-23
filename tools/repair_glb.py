"""Repair duplicate attribute accessors and non-unit normals into a new GLB or new directory."""

import argparse
import copy
import sys
import tempfile
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from roboaide.render.gltf import Chunk, write_glb
from tools.check_visual_assets import arrays, check_meshes, invalid_normals, validate


def repaired_normals(vertices, normals, triangles):
    """Preserve authored normals, including sharp edges and seams, wherever possible."""
    bad = invalid_normals(normals)
    values = normals[bad].astype(np.float64)
    zero = ~values.any(axis=1)
    if zero.any():
        # Work only on incident faces. Use the winding and area of each face,
        # never another primitive sharing the original buffer.
        missing = np.flatnonzero(bad)[zero]
        mask = np.zeros(len(normals), dtype=bool)
        mask[missing] = True
        faces = triangles[mask[triangles].any(axis=1)]
        a, b, c = vertices[faces.T].astype(np.float64)
        cross = np.cross(b - a, c - a)
        sums = np.zeros((len(missing), 3))
        for ids in faces.T:
            take = mask[ids]
            np.add.at(sums, np.searchsorted(missing, ids[take]), cross[take])
        # If opposite faces cancel exactly, choose the first valid incident
        # face. Isolated or completely degenerate vertices have no surface.
        empty = ~sums.any(axis=1)
        if empty.any():
            first = np.full(len(normals), len(faces))
            valid = np.flatnonzero(cross.any(axis=1))
            for ids in faces.T:
                np.minimum.at(first, ids[valid], valid)
            sums[empty] = np.vstack((cross, (0, 1, 0)))[first[missing[empty]]]
        values[zero] = sums
    fixed = normals.copy()
    fixed[bad] = values / np.linalg.norm(values, axis=1, keepdims=True)
    return fixed


def _compact(doc):
    # Chunk checks that accessors sharing a view have identical descriptors.
    unique, remap = {}, []
    accessors = []
    for row in doc["accessors"]:
        view = row["bufferView"]
        if view not in unique:
            unique[view] = len(accessors)
            accessors.append(row)
        remap.append(unique[view])
    doc["accessors"] = accessors
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            p["attributes"] = {k: remap[i] for k, i in p["attributes"].items()}
            p["indices"] = remap[p["indices"]]


def _restore_dome(position, normal, uv):
    """Undo a floor projection that only looks right from the capture point."""
    y = position[:, 1]
    floor = y < 0
    radius = y.max()
    if radius <= 0 or not floor.any() or not np.allclose(y[floor], y.min()):
        return
    # Require a spherical upper half and a horizontal floor whose original
    # latitude is recoverable from the UVs. Leave independent geometry alone.
    rays = position.astype(np.float64)
    lengths = np.linalg.norm(rays, axis=1)
    if (lengths == 0).any() or not np.allclose(lengths[~floor], radius):
        return
    rays /= lengths[:, None]
    if not np.allclose(rays[:, 1], np.cos(np.pi * uv[:, 1]), atol=1e-5):
        return
    position[floor] = radius * rays[floor]
    normal[y <= 0] = rays[y <= 0]


def unwrap_panorama(position, normal, uv, faces):
    """Split the U seam and fan poles on an equirectangular sphere with repeat sampling."""
    u, v = uv[faces].transpose(2, 0, 1)
    u = u.copy()
    pole = (v < 1e-6) | (v > 1 - 1e-6)
    if (pole.sum(axis=1) > 1).any():
        raise ValueError("A panorama triangle must have at most one pole")
    # At the seam 0.99 -> 1.01 samples the short arc instead of crossing
    # the entire texture. Pole longitude is local to each incident triangle.
    low = np.where(pole, np.inf, u).min(axis=1)
    high = np.where(pole, -np.inf, u).max(axis=1)
    u[((high - low) > 0.5)[:, None] & (u < 0.5)] += 1
    midpoint = np.where(pole, 0, u).sum(axis=1) / 2
    u[pole] = np.broadcast_to(midpoint[:, None], u.shape)[pole]
    if np.ptp(u, axis=1).max() > 0.5:
        raise ValueError("Panorama mapping still crosses the wrap seam")
    # Reuse corners that agree on both the original vertex and longitude.
    pairs, indices = np.unique(np.column_stack((faces.ravel(), u.ravel())), axis=0, return_inverse=True)
    old = pairs[:, 0].astype(np.intp)
    mapping = uv[old]
    mapping[:, 0] = pairs[:, 1]
    vertices, normals = position[old], normal[old]
    _restore_dome(vertices, normals, mapping)
    return vertices, normals, mapping, indices.astype("<u4").reshape(faces.shape)


def repack(source, dest, transform, *, compact=False):
    """Repack edited geometry while sharing buffers until two primitives require different data."""
    doc = copy.deepcopy(source.doc)
    replacements = {}
    changed = compact
    for mesh in doc["meshes"]:
        for p in mesh["primitives"]:
            original = arrays(source, p)
            fixed = transform(mesh["name"], p, *original)
            changed |= any(x is not y for x, y in zip(original, fixed, strict=True))
            for field, arr in zip(("POSITION", "NORMAL", "TEXCOORD_0", "indices"), fixed, strict=True):
                link = p if field == "indices" else p["attributes"]
                idx = link[field]
                row = doc["accessors"][idx]
                data = arr.tobytes()
                view = row["bufferView"]
                if replacements.setdefault(view, data) != data:
                    new = len(doc["bufferViews"])
                    doc["bufferViews"].append(dict(doc["bufferViews"][view]))
                    row = dict(source.doc["accessors"][idx], bufferView=new)
                    link[field] = len(doc["accessors"])
                    doc["accessors"].append(row)
                    replacements[new] = data
                row["count"] = arr.size if row["type"] == "SCALAR" else len(arr)
                if ("min" in row or "max" in row) and (not compact or field == "NORMAL"):
                    values = arr.reshape(row["count"], -1)
                    row.update(min=values.min(axis=0).tolist(), max=values.max(axis=0).tolist())
    if not changed:
        return False
    if compact:
        _compact(doc)
    data = bytearray()
    for i, view in enumerate(doc["bufferViews"]):
        value = replacements[i] if i in replacements else source.view(i)
        view.update(byteOffset=len(data), byteLength=len(value))
        data.extend(value)
        data.extend(b"\0" * (-len(data) % 4))
    doc["buffers"][0]["byteLength"] = len(data)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with dest.open("xb") as stream:
        write_glb(stream, doc, data)
    return True


def repair(src, dest, images, *, panorama=False):
    """Keep valid ordinary inputs byte-identical. Return file and normal counts."""
    source = Chunk(src)
    duplicate, bad = validate(source, images, repair=not panorama)
    count = 0

    def transform(name, p, vertices, normals, uv, faces):
        nonlocal count
        if panorama:
            return unwrap_panorama(vertices, normals, uv, faces)
        if bad and (n := int(invalid_normals(normals).sum())):
            count += n
            normals = repaired_normals(vertices, normals, faces)
        return vertices, normals, uv, faces

    if (panorama or duplicate or bad) and repack(source, dest, transform, compact=not panorama):
        check_meshes(dest, images)
        return True, count
    with dest.open("xb") as stream:
        stream.write(source.data)
    return False, 0


def run(source, output, *, panorama=False):
    src = source.resolve(strict=True)
    if panorama and not src.is_file():
        raise ValueError("Choose a single equirectangular panorama GLB")
    dest = output.absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(src):
        raise ValueError("Use a new destination outside the source tree")
    files = sorted(src.rglob("*.glb")) if src.is_dir() else [src]
    if not files:
        raise ValueError(f"No GLBs found in {src}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        stage = Path(work) / "repaired"
        images = set()
        changed = normals = 0
        for path in files:
            target = stage / path.relative_to(src) if src.is_dir() else stage
            target.parent.mkdir(parents=True, exist_ok=True)
            try:
                edited, count = repair(path, target, images, panorama=panorama)
            except (ValueError, KeyError, IndexError, TypeError, OSError) as exc:
                raise ValueError(f"{path}: {exc}") from exc
            changed += edited
            normals += count
        stage.rename(dest)
    if panorama:
        print(f"Verified unwrapped panorama {dest}")
    else:
        noun = "GLB" if len(files) == 1 else "GLBs"
        print(f"{len(files)} {noun}, {changed} repaired, {normals} normals corrected")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument(
        "--panorama",
        action="store_true",
        help="Unwrap a repeating panorama GLB and restore sphere geometry on projected domes",
    )
    args = parser.parse_args()
    run(args.source, args.output, panorama=args.panorama)
