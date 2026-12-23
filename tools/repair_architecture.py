"""Recover hard edges and texture projection in legacy building GLBs.

Write a separate tree containing only changed files. Use the result as an
overlay on the validated import, after visual comparison.
"""

import argparse
import hashlib
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmark.s01.decor import MURAL, PAINTING
from roboaide.render.gltf import Chunk
from tools.check_visual_assets import arrays, check_meshes, validate
from tools.repair_glb import repack


def architectural_normals(xyz, normals, uv, faces):
    """Keep bevels smooth and split shared corners on broad orthogonal surfaces."""
    a, b, c = xyz[faces.T].astype(np.float64)
    cross = np.cross(b - a, c - a)
    size = np.linalg.norm(cross, axis=1)
    axis = np.abs(cross).argmax(axis=1)
    component = cross[np.arange(len(faces)), axis]
    aligned = np.abs(component) > (1 - 1e-8) * size
    direction = cross / np.where(size > 0, size, 1)[:, None]
    cosine = (normals[faces] * direction[:, None, :]).sum(2)
    # Only treat a primitive with a broad (over 50 cm²) planar triangle
    # whose normals visibly deviate. Never flatten its non-axial triangles.
    if not (aligned & (size > 0.01) & (cosine.min(1) < 0.99)).any():
        return xyz, normals, uv, faces
    # Three bits tag smooth corners (0) or one of six signed axes (1..6).
    # Keep original vertex IDs distinct so UV islands do not merge.
    code = np.where(aligned, 1 + 2 * axis + (component < 0), 0)
    unique, inverse = np.unique(faces.astype(np.int64) * 8 + code[:, None], return_inverse=True)
    old, group = divmod(unique, 8)
    fixed = normals[old]
    hard = group != 0
    fixed[hard] = 0
    fixed[hard, (group[hard] - 1) // 2] = np.where(group[hard] % 2, 1, -1)
    return xyz[old], fixed, uv[old], inverse.astype("<u4").reshape(faces.shape)


def _building_part(folder, name):
    if folder.startswith("door_"):
        return name.startswith(("leaf", "fixed_leaf", "frame"))
    if folder == "architecture":
        return not any(token in name for token in ("shrub", "hedge", "ground", "mulch", "lawn", "tree", "grass"))
    return folder.startswith("room_shell")


def scale_from_edges(xyz, uv, f):
    """Return repeats per metre only for a strict majority of reliable edges."""
    # Ignore noise from very short spans, diagonal edges and texture seams.
    edges = np.roll(f, 1, axis=1)
    delta = np.abs(xyz[f] - xyz[edges])
    change = np.abs(uv[f] - uv[edges])
    lengths = delta.max(axis=2)
    spans = change.max(axis=2)
    keep = (
        (delta.sum(axis=2) < lengths + 1e-6) & (lengths > 0.02) & (spans > 0.005) & (change.sum(axis=2) < spans + 1e-6)
    )
    ratios = spans[keep] / lengths[keep]
    if not len(ratios):
        return None
    values, counts = np.unique(ratios.round(4), return_counts=True)
    i = counts.argmax()
    if counts[i] < 4 or 2 * counts[i] <= len(ratios) or not 0.1 < values[i] < 8:
        return None
    return np.median(ratios[ratios.round(4) == values[i]])


def _texture_id(c, p):
    slot = c.doc["materials"][p["material"]]["pbrMetallicRoughness"].get("baseColorTexture")
    if not slot:
        return None
    im = c.doc["textures"][slot["index"]]["source"]
    return hashlib.sha256(c.view(c.doc["images"][im]["bufferView"])).digest()


def _shared_scales(paths):
    """Use other parts sharing a texture only when at least three agree."""
    result = defaultdict(list)
    for path in paths:
        c = Chunk(path)
        for m in c.doc["meshes"]:
            for p in m["primitives"]:
                k = _texture_id(c, p)
                if not k:
                    continue
                v, n, t, f = arrays(c, p)
                scale = scale_from_edges(v, t, f)
                if scale is not None:
                    result[k].append(scale)
    return {k: np.median(values) for k, values in result.items() if len(values) >= 3 and np.ptp(values) < 1e-4}


def _panel_uv(name, xyz, n, uv):
    """Recover the two original S01 artwork crops from their tile definitions."""
    # In glTF, local +Y is up and local -Z points along the mural.
    fixed = uv.copy()
    if name == "s01_decor_mural":
        broad = np.abs(n[:, 0]) > 0.99
        tile = MURAL["tile"]
        fixed[broad, 0] = 0.5 + ((sum(MURAL["y"]) - sum(MURAL["tile_y"])) / 2 - xyz[broad, 2]) / tile
        fixed[broad, 1] = 1 - ((sum(MURAL["z"]) / 2 - MURAL["z0"]) + xyz[broad, 1]) / tile
    elif name == "s01_decor_painting":
        broad = np.abs(n[:, 2]) > 0.99
        tile = PAINTING["z"][1] - PAINTING["z"][0]
        fixed[broad, 0] = 0.5 + xyz[broad, 0] / tile
        fixed[broad, 1] = 0.5 - xyz[broad, 1] / tile
    return uv if np.array_equal(uv, fixed) else fixed


def _distorted(xyz, uv, f):
    a, b, c = xyz[f.T].astype(float)
    area = np.linalg.norm(np.cross(b - a, c - a), axis=1) * 0.5
    u, v, w = uv[f.T]
    lhs, rhs = v - u, w - u
    mapped = np.abs(lhs[:, 0] * rhs[:, 1] - lhs[:, 1] * rhs[:, 0]) * 0.5
    bad = (mapped < 1e-9) & (area > 0.001)
    # Detect extreme stretching on large surfaces even if the UV triangle
    # has nonzero area. Both singular values agree for a uniform planar map.
    broad = area > 0.025
    if broad.any():
        edges = np.stack((b - a, c - a), axis=1)[broad]
        tex = np.stack((lhs, rhs), axis=1)[broad]
        scales = np.linalg.svd(np.linalg.pinv(edges) @ tex, compute_uv=False)
        bad[broad] |= scales[:, 0] > 5 * scales[:, 1]
    return area, bad


def project(name, xyz, n, uv, f, backup):
    if name in ("s01_decor_mural", "s01_decor_painting"):
        return _panel_uv(name, xyz, n, uv)
    area, bad = _distorted(xyz, uv, f)
    if area[bad].sum() <= 0.005:
        return uv
    scale = scale_from_edges(xyz, uv, f)
    if scale is None:
        scale = backup
    if scale is None:
        return uv
    result = uv.copy()
    # Match the tile's vertical grain on walls. All corners of coplanar
    # triangles use the same mapping, including their common diagonal.
    for axis, (x, y) in enumerate(((2, 1), (0, 2), (0, 1))):
        for sign in (1, -1):
            mask = n[:, axis] == sign
            on_plane = mask[f].all(axis=1)
            if not (on_plane & bad).any():
                continue
            vertices = np.unique(f[on_plane])
            coords = xyz[vertices][:, [x, y]] * scale
            if axis == 0:
                coords[:, 0] *= -1
            if axis != 1:
                coords[:, 1] *= -1
            # Retain any original texture offset supported by multiple corners.
            for k in (0, 1):
                offsets = uv[vertices, k] - coords[:, k]
                keys, counts = np.unique(offsets.round(4), return_counts=True)
                if counts.max() > 1:
                    coords[:, k] += np.median(offsets[offsets.round(4) == keys[counts.argmax()]])
            result[vertices] = coords
    return uv if np.array_equal(uv, result) else result


def _fix(src, dest, lookup, images):
    source = Chunk(src)
    validate(source, images)

    def transform(name, p, xyz, n, uv, f):
        if not _building_part(src.parent.name, name):
            return xyz, n, uv, f
        v, normal, t, faces = architectural_normals(xyz, n, uv, f)
        key = _texture_id(source, p)
        if key is not None:
            t = project(name, v, normal, t, faces, lookup.get(key))
        return v, normal, t, faces

    if not repack(source, dest, transform):
        return False
    check_meshes(dest, images)
    return True


def run(source, output):
    src = source.resolve(strict=True)
    dest = output.absolute()
    if dest.exists() or dest.is_symlink() or dest.resolve().is_relative_to(src):
        raise ValueError("Use a new destination outside the source tree")
    files = sorted(
        path
        for pattern in ("objects/room_shell*/mesh.glb", "objects/door_*/mesh.glb", "visual/architecture/*.glb")
        for path in src.glob(pattern)
    )
    if not files:
        raise ValueError(f"No building GLBs found in {src}")
    lookup = _shared_scales(files)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as work:
        stage = Path(work) / "overlay"
        images = set()
        changed = 0
        stage.mkdir()
        for path in files:
            target = stage / path.relative_to(src)
            changed += _fix(path, target, lookup, images)
        stage.rename(dest)
    print(f"Verified {changed} building GLBs in {dest}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    run(args.source, args.output)
