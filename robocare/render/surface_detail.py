"""Restore paired maps for known downsampled diffuse images during GLB assembly."""

import functools
import hashlib
import io
import json
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image

from .gltf import Assembly

# Exact encoded diffuse bytes, never object names or a colour similarity search.
# The same surface can move between buildings or be shared by many objects.
_PAIRS = json.loads(Path(__file__).with_name("detail_maps.json").read_bytes())


def _png(image):
    data = io.BytesIO()
    image.save(data, "PNG", compress_level=2)
    return data.getvalue()


@functools.lru_cache(maxsize=64)
def _maps(folder):
    """Convert the kit's linear maps once per build worker, outside the camera loop."""
    meta = json.loads((folder / "material.json").read_bytes())
    if meta["normal_convention"] != "OpenGL":
        raise ValueError(f"Expected a glTF tangent normal in {folder.name}")
    strength = meta["look_textures"]["normal"]
    with Image.open(folder / "rough.jpg") as source:
        rough = source.convert("L").resize((512, 512), Image.Resampling.LANCZOS)
    # glTF uses G for roughness, B for metallic. Preserve the authored metal factor.
    white = Image.new("L", rough.size, 255)
    masks = _png(Image.merge("RGB", (white, rough, white)))
    normal = None
    if strength:
        with Image.open(folder / "nor.jpg") as source:
            normal = _png(source.convert("RGB").resize(rough.size, Image.Resampling.LANCZOS))
    return masks, normal, strength


# Exact identities of the earlier previews. Custom art takes precedence.
_PANORAMAS = {
    "1dd7301d0471ac2e8ddbe7e8e0d8ab3393a8f9818f57cf639490bcc5f894d1c5",
    "73e717e947a75b87cf0c3fe39f3c16ae0cedc31f15b1af5150d22280b451d734",
}
_SKIN = "65a6bd4171e03181bd1d14be4b9dd03b9e0701d4772787f2dc6b9ce097baaf07"
_CLOTH = {
    "eaecbe6191e319e1752ca16a27c37b0502f95c11724acdd1baa0e17431404508": "knit",
    "c73d7d1dae2355844d927e8adaeedb9c1db2be4e5317381bd5e5e51e4bae274d": "rib",
    "1598deea733e04ab5ed84d5341c81c6325a55d2197e6d8312300cdb3a4aa1a4a": "wool",
}


@functools.lru_cache(maxsize=1)
def _panorama(path):
    """Preserve the dome UVs. Transfer linear EXR to display RGB once during import."""
    from imageio_ffmpeg import get_ffmpeg_exe

    curve = "gammaval(0.454545)"
    return subprocess.run(
        [
            get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-threads",
            "3",
            "-i",
            str(path),
            "-filter_threads",
            "3",
            "-vf",
            f"format=gbrp16le,lutrgb=r={curve}:g={curve}:b={curve}",
            "-frames:v",
            "1",
            "-threads",
            "1",
            "-pix_fmt",
            "yuvj420p",
            "-q:v",
            "3",
            "-c:v",
            "mjpeg",
            "-f",
            "image2pipe",
            "-",
        ],
        stdout=subprocess.PIPE,
        check=True,
    ).stdout


def _lift_wrap(source, primitive):
    """Give a printed cylindrical sleeve clearance without expanding the container."""
    mat = source.doc["materials"][primitive["material"]]
    if "baseColorTexture" not in mat.get("pbrMetallicRoughness", {}) or mat.get("alphaMode", "OPAQUE") != "OPAQUE":
        return None
    attrs = primitive["attributes"]
    pos = source.doc["accessors"][attrs["POSITION"]]
    if "min" not in pos or "max" not in pos or "NORMAL" not in attrs or not 12 <= pos["count"] <= 1024:
        return None
    x, y, z = (b - a for a, b in zip(pos["min"], pos["max"]))
    if y < 0.012 or min(x, z) < 0.002:
        return None

    def array(key):
        row = source.doc["accessors"][attrs[key]]
        return np.frombuffer(source.view(row["bufferView"]), "<f4").reshape(-1, 3)

    normal = array("NORMAL")
    if np.abs(normal[:, 1]).max() > 0.001 or np.ptp(normal, axis=0).max() < 0.4:
        return None
    # Only two open rings with outward, radial normals. Exclude closed
    # meshes, planar graphics, caps and surfaces away from the local axis.
    xyz = array("POSITION")
    radius = np.linalg.norm(xyz[:, [0, 2]], axis=1)
    if (
        radius.min() < 0.01
        or np.ptp(radius) > 1e-5
        or np.unique(xyz[:, 1]).size != 2
        or (xyz * normal).sum(axis=1).min() < 0.99 * radius.max()
    ):
        return None
    return xyz + np.float32(0.00045) * normal


class DetailAssembly(Assembly):
    """Resolve full-size colour sources before the shared GLB stores a preview."""

    def __init__(self, root):
        super().__init__()
        self.root = root
        self.panoramas = set()

    def mesh(self, source, mesh, label, slots):
        super().mesh(source, mesh, label, slots)
        if len(mesh["primitives"]) > 1:
            for src, dst in zip(mesh["primitives"], self.doc["meshes"][-1]["primitives"], strict=True):
                lifted = _lift_wrap(source, src)
                if lifted is not None:
                    # Other primitives may reference the same input accessor.
                    attrs = dst["attributes"]
                    original = self.doc["accessors"][attrs["POSITION"]]
                    attrs["POSITION"] = self.add(
                        "accessors",
                        dict(
                            original,
                            bufferView=self.view(lifted.tobytes()),
                            min=lifted.min(0).tolist(),
                            max=lifted.max(0).tolist(),
                        ),
                    )
        # This haircut alone has a known sequence of four-pair guides.
        # A replacement GLB, even with the same name, keeps its own hairstyle.
        if len(source.data) == 961620 and hashlib.sha256(source.data).hexdigest() == (
            "87fb443c9208810031ef341f94d10637ebbca6c5cffae572199cd026f79b3a6e"
        ):
            _hair_detail(self, self.doc["meshes"][-1]["primitives"][0])

    def texture(self, role, image, view):
        if role == "color":
            digest = hashlib.sha256(view).hexdigest()
            if digest in _PANORAMAS:
                path = self.root / "library/polyhaven/hdris/residential_garden_8k.exr"
                if path.is_file():
                    index = super().texture(role, dict(image, mimeType="image/jpeg"), _panorama(path))
                    self.panoramas.add(index)
                    return index
            elif digest == _SKIN:
                path = self.root / "resident/skin.png"
                if path.is_file():
                    image, view = dict(image, mimeType="image/png"), path.read_bytes()
        return super().texture(role, image, view)


def _order_domes(batch):
    """Canonicalize only the known opaque domes so native imports can share them.

    The exporter shuffled the triangles of otherwise identical skies. Rotate
    each triple cyclically (never reverse winding), then order complete faces.
    Position, UV, normal and material matching still apply during native reuse.
    """
    if not getattr(batch, "panoramas", None):
        return
    for mesh in batch.doc["meshes"]:
        for part in mesh["primitives"]:
            mat = batch.doc["materials"][part["material"]]
            texture = mat["pbrMetallicRoughness"].get("baseColorTexture", {}).get("index")
            if texture not in batch.panoramas or mat.get("alphaMode", "OPAQUE") != "OPAQUE":
                continue
            row = batch.doc["accessors"][part["indices"]]
            view = batch.doc["bufferViews"][row["bufferView"]]
            faces = np.frombuffer(batch.data, "<u4", count=row["count"], offset=view["byteOffset"]).reshape(-1, 3)
            order = (faces.argmin(axis=1)[:, None] + np.arange(3)) % 3
            rotated = np.take_along_axis(faces, order, axis=1)
            faces[:] = rotated[np.lexsort(rotated.T[::-1])]


def _fill_guides(vertices, normals, uv, faces):
    """Add narrow strands between nearby guides, keeping the original silhouette."""
    from scipy.spatial import cKDTree

    # Four pairs of vertices per guide. The remaining vertices include brows.
    guides = vertices[:21600].reshape(2700, 4, 2, 3)
    mid = guides.mean(axis=2)
    normal = normals[:21600:2].reshape(2700, 4, 3)
    rng = np.random.default_rng(1234)
    distance, neighbors = cKDTree(mid[:, 0]).query(mid[:, 0], k=8)
    i = np.repeat(np.arange(len(guides)), 4)
    ranks = rng.integers(1, 8, len(i))
    j = neighbors[i, ranks]
    # Do not bridge a parting or interpolate between diverging tips.
    close = (distance[i, ranks] < 0.010) & (np.linalg.norm(mid[i, -1] - mid[j, -1], axis=1) < 0.022)
    i, j = i[close], j[close]
    a = rng.uniform(0.14, 0.86, (len(i), 1, 1))
    centre = mid[i] * (1 - a) + mid[j] * a
    direction = normal[i] * (1 - a) + normal[j] * a
    direction /= np.maximum(1e-7, np.linalg.norm(direction, axis=2, keepdims=True))
    tangent = guides[i, :, 1] - guides[i, :, 0]
    centre += direction * rng.uniform(-0.00012, 0.0008, (len(i), 1, 1))
    centre += tangent * rng.uniform(-1.5, 1.5, (len(i), 1, 1)) * np.array([0.1, 0.5, 0.9, 1])[None, :, None]
    edge = tangent * rng.uniform(0.8, 1.2, (len(i), 1, 1))
    points = np.stack([centre - edge * 0.5, centre + edge * 0.5], axis=2)
    coords = uv[:21600].reshape(2700, 8, 2)[i]
    triangles = np.arange(len(i))[:, None, None] * 8 + len(vertices) + faces[:6]
    extra = (points, np.repeat(direction, 2, axis=1), coords, triangles)
    return tuple(
        np.concatenate((old, new.reshape(-1, old.shape[1]).astype(old.dtype)))
        for old, new in zip((vertices, normals, uv, faces), extra, strict=True)
    )


def _hair_detail(batch, part):
    attrs = part["attributes"]
    indices = [attrs["POSITION"], attrs["NORMAL"], attrs["TEXCOORD_0"], part["indices"]]
    rows = [batch.doc["accessors"][i] for i in indices]
    views = [batch.doc["bufferViews"][row["bufferView"]] for row in rows]
    arrays = [
        np.frombuffer(batch.data, dtype, count=view["byteLength"] // 4, offset=view["byteOffset"])
        .reshape(-1, width)
        .copy()
        for view, (dtype, width) in zip(views, [("<f4", 3), ("<f4", 3), ("<f4", 2), ("<u4", 3)], strict=True)
    ]
    for row, view, values in zip(rows, views, _fill_guides(*arrays), strict=True):
        view.update(byteOffset=len(batch.data), byteLength=values.nbytes)
        batch.data.extend(values.tobytes())
        row["count"] = values.size if row["type"] == "SCALAR" else len(values)
        if "min" in row:
            row.update(min=values.min(0).tolist(), max=values.max(0).tolist())


def _default_finish(mat):
    pbr = mat["pbrMetallicRoughness"]
    return (
        pbr.get("roughnessFactor") == 0.5
        and mat.get("alphaMode", "OPAQUE") == "OPAQUE"
        and "metallicRoughnessTexture" not in pbr
        and "normalTexture" not in mat
        and "occlusionTexture" not in mat
        and "emissiveTexture" not in mat
        and not any(mat.get("emissiveFactor", ()))
    )


def diffuse_finish(source, index):
    """Identify unmodified diffuse kit textures before the import adds detail maps."""
    mat = source.doc["materials"][index]
    pbr = mat["pbrMetallicRoughness"]
    if (
        "baseColorTexture" not in pbr
        or not _default_finish(mat)
        or pbr.get("metallicFactor", 1) != 0
        or pbr.get("baseColorFactor", [1] * 4) != [1] * 4
    ):
        return None
    texture = source.doc["textures"][pbr["baseColorTexture"]["index"]]
    return _PAIRS.get(source.image_digests[texture["source"]])


def add_detail(batch, root):
    """Explicitly authored PBR slots and non-default finishes always win."""
    _order_domes(batch)
    paired = {
        index: _PAIRS[digest.hex()]
        for (role, digest), index in batch.images.items()
        if role == "color" and digest.hex() in _PAIRS
    }
    cloth = {
        index: _CLOTH[digest.hex()]
        for (role, digest), index in batch.images.items()
        if role == "color" and digest.hex() in _CLOTH
    }
    if not paired and not cloth:
        return
    textures = {}

    def slot(role, name, data):
        key = role, name
        if key not in textures:
            textures[key] = batch.texture(role, {"mimeType": "image/png"}, data)
        return {"index": textures[key]}

    for mat in batch.doc["materials"]:
        pbr = mat["pbrMetallicRoughness"]
        index = pbr.get("baseColorTexture", {}).get("index")
        if index in cloth and "metallicRoughnessTexture" not in pbr:
            # The procedural mesh has smooth normals but no tangent frame.
            # Use the weave's roughness without applying a misaligned normal.
            texture = root / "resident/clothes" / (cloth[index] + "_rough.png")
            if texture.is_file():
                with Image.open(texture) as im:
                    white = Image.new("L", im.size, 255)
                    masks = _png(Image.merge("RGB", (white, im.convert("L"), white)))
                pbr["metallicRoughnessTexture"] = slot("mask", cloth[index], masks)
                pbr["roughnessFactor"] = 1.0
        name = paired.get(index)
        if not name or not _default_finish(mat):
            continue
        folder = root / "library" / "materials" / name
        if not folder.is_dir():
            continue
        masks, normal, strength = _maps(folder)
        pbr["metallicRoughnessTexture"] = slot("mask", name, masks)
        pbr["roughnessFactor"] = 1.0
        if normal:
            mat["normalTexture"] = dict(slot("normal", name, normal), scale=strength)
