"""Round trips for portable body meshes, independent of the asset pack and Unreal."""

import copy
import io
import json

import numpy as np
import pytest
import zstandard
from PIL import Image

from robocare.render.gltf import Assembly, Chunk
from tools.check_visual_assets import arrays, check, check_meshes


def _part(path, *, duplicate=False, zeros=False, edit=None):
    part = Assembly()

    def accessor(values, kind, **options):
        array = np.asarray(values, "<u4" if kind == "SCALAR" else "<f4")
        return part.add(
            "accessors",
            dict(
                bufferView=part.view(array.tobytes()),
                type=kind,
                count=len(array),
                componentType=5125 if kind == "SCALAR" else 5126,
                **options,
            ),
        )

    pixels = io.BytesIO()
    Image.new("RGB", (1, 1), (25, 90, 191)).save(pixels, "PNG")
    part.add("images", dict(bufferView=part.view(pixels.getvalue()), mimeType="image/png"))
    part.add("textures", dict(source=0))
    for name in ("face", "back"):
        part.add("materials", dict(name=name, pbrMetallicRoughness=dict(baseColorTexture=dict(index=0))))
    xyz = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    n = [0, 0, 0 if zeros else 1]
    attrs = dict(
        POSITION=accessor(xyz, "VEC3", min=[0, 0, 0], max=[1, 1, 0]),
        NORMAL=accessor([n] * 3, "VEC3", min=n, max=n),
        TEXCOORD_0=accessor([[0.99, 0.5], [0.01, 0.5], [0.75, 0]], "VEC2"),
    )
    back = attrs.copy()
    if duplicate:
        back["POSITION"] = part.add("accessors", copy.deepcopy(part.doc["accessors"][attrs["POSITION"]]))
    primitive = dict(attributes=attrs, material=0, indices=accessor([0, 1, 2], "SCALAR"))
    other = dict(attributes=back, material=1, indices=accessor([0, 2, 1], "SCALAR"))
    part.add("meshes", dict(name="base", primitives=[primitive, other]))
    part.add("nodes", dict(name="base", mesh=0))
    part.doc["scenes"][0]["nodes"] = [0]
    if edit:
        edit(part.doc)
    part.write(path)
    return path


def test_import_and_subset_reuse_accessors(tmp_path):
    source = Chunk(_part(tmp_path / "source.glb", duplicate=True))
    mesh = source.doc["meshes"][0]
    subset = tmp_path / "subset.glb"
    subset.write_bytes(source.subset([mesh]))
    assert check_meshes(subset, set()) == {"base": 2}
    scene = Assembly()
    for label in ("one", "two"):
        scene.mesh(source, mesh, label, ["face", "back"])
    scene.write(tmp_path / "scene.glb")
    assert check_meshes(tmp_path / "scene.glb", set()) == {"one": 2, "two": 2}
    export = Chunk(tmp_path / "scene.glb")
    assert len(export.doc["accessors"]) == 5
    assert len(export.doc["images"]) == 1
    key, vectors, names = source.signature(mesh)
    for result in export.doc["meshes"]:
        digest, refs, slots = export.signature(result)
        assert (digest, slots) == (key, names)
        assert source.matches(vectors, export, refs)


@pytest.mark.parametrize(
    "edit",
    [
        lambda d: d["nodes"][0].update(translation=[0, 0.1, 0]),
        lambda d: d["nodes"][0].update(scale=[1, -1, 1]),
        lambda d: d["nodes"][0].update(rotation=[1, 0, 0, 0]),
        lambda d: d["nodes"][0].update(matrix=[1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 1, 0, 0, 1]),
        lambda d: d["nodes"][0].update(children=[0]),
        lambda d: d["accessors"][0].update(byteOffset=4),
        lambda d: d["bufferViews"][1].update(byteStride=16),
        lambda d: d["images"][0].update(uri="elsewhere.png"),
        lambda d: d["materials"][0].update(normalTexture=dict(index=0, texCoord=1)),
        lambda d: d["materials"][0].update(normalTexture=dict(index=0, scale="bad")),
        lambda d: d["materials"][0].update(occlusionTexture=dict(index=0, strength=1.5)),
        lambda d: d["materials"][0]["pbrMetallicRoughness"].update(metallicRoughnessTexture=dict(index=-1)),
        lambda d: d["materials"][0].update(normalTexture=dict(index=1)),
        lambda d: d["meshes"][0]["primitives"][0].update(mode=5),
    ],
)
def test_reject_lossy_imports(tmp_path, edit):
    path = _part(tmp_path / "bad.glb", edit=edit)
    with pytest.raises(ValueError, match="bad.glb"):
        Chunk(path)


def test_release_checks_layout_owners_and_sidecar_revision(tmp_path):
    folder = tmp_path / "objects" / "test"
    folder.mkdir(parents=True)
    _part(folder / "mesh.glb")
    (folder / "object.json").write_text('{"bodies":{"base":{"visual":true}}}')
    visual = tmp_path / "visual"
    (visual / "layouts").mkdir(parents=True)
    key = "a" * 64
    (visual / "index.json").write_text(json.dumps({"room": [key]}))
    bulb = ["bulb", "POINT", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [1.0, 1.0, 1.0], 3.0, 0.1]
    layout = dict(
        bodies=[["test_base", "test", "base", ""]],
        scene=dict(chunks=["lumen000.glb"], instances={"B": "A"}, objects={"A": None, "B": None}, lights=[bulb]),
        bindings=dict(channels=dict(power=[dict(kind="light", ref="bulb")], switch=[dict(kind="alias", ref="power")])),
        groups=[[["objects/test/mesh.glb", "base", "A", ["face", "back"]]]],
        copies={"B": ["objects/test/mesh.glb", "base", ["face", "back"]]},
        aux={},
    )

    def packed(doc):
        return zstandard.ZstdCompressor().compress(json.dumps(doc).encode())

    path = visual / "layouts" / (key + ".json.zst")
    path.write_bytes(packed(layout))
    check(tmp_path)
    variants = visual / "variants.json"
    variants.write_text(json.dumps({key: {"seat": "another-room"}}))
    with pytest.raises(ValueError, match="variant"):
        check(tmp_path)
    variants.write_text(json.dumps({key: {"seat": key}}))
    for invalid in ([bulb, bulb], [bulb[:-1]], [bulb[:-2] + [-1.0, 0.1]]):
        path.write_bytes(packed(dict(layout, scene=dict(layout["scene"], lights=invalid))))
        with pytest.raises(ValueError, match="light"):
            check(tmp_path, release=True)
    path.write_bytes(packed(layout))
    with pytest.raises(ValueError, match="Missing visual/rigs"):
        check(tmp_path, release=True)
    index = dict(version=1, layouts={key: {}}, sidecars={"test": None})
    (visual / "rigs.json.zst").write_bytes(packed(index))
    check(tmp_path, release=True)
    for links in layout["bindings"]["channels"].values():
        link = links[0]
        original = link["ref"]
        link["ref"] = "missing"
        path.write_bytes(packed(layout))
        with pytest.raises(ValueError, match="target"):
            check(tmp_path, release=True)
        link["ref"] = original
    path.write_bytes(packed(layout))
    (folder / "visual.json").write_text("{}")
    check(tmp_path)
    with pytest.raises(ValueError, match="Stale rig"):
        check(tmp_path, release=True)
    layout["copies"]["B"][-1].pop()
    path.write_bytes(packed(layout))
    with pytest.raises(ValueError, match="copy"):
        check(tmp_path)


def test_pbr_subset_and_material_identity(tmp_path):
    def author(doc):
        mat = doc["materials"][0]
        mat.update(normalTexture=dict(index=0, scale=0.4), occlusionTexture=dict(index=0, strength=0.6))
        mat["pbrMetallicRoughness"]["metallicRoughnessTexture"] = {"index": 0}

    source = Chunk(_part(tmp_path / "source.glb", edit=author))
    mesh = source.doc["meshes"][0]
    batch = Assembly()
    batch.mesh(source, mesh, "lamp", ["face", "back"])
    batch.mesh(source, mesh, "lamp2", ["face", "back"])
    batch.write(tmp_path / "batch.glb")
    combined = Chunk(tmp_path / "batch.glb")
    assert len(combined.doc["images"]) == 3
    path = tmp_path / "subset.glb"
    path.write_bytes(combined.subset(combined.doc["meshes"][1:]))
    result = Chunk(path)
    mat = result.doc["materials"][0]
    masks = mat["pbrMetallicRoughness"]["metallicRoughnessTexture"]
    assert masks["index"] == mat["occlusionTexture"]["index"]
    assert mat["occlusionTexture"]["strength"] == 0.6
    assert mat["normalTexture"]["scale"] == 0.4
    assert result.signature(result.doc["meshes"][0])[0] == source.signature(mesh)[0]
    plain = Chunk(_part(tmp_path / "plain.glb"))
    assert plain.signature(plain.doc["meshes"][0])[0] != source.signature(mesh)[0]


def test_kit_maps_are_local_and_do_not_override_authored_materials(tmp_path, monkeypatch):
    import hashlib

    from robocare.render import surface_detail

    src = Chunk(_part(tmp_path / "source.glb"))
    batch = Assembly()
    batch.mesh(src, src.doc["meshes"][0], "sample", ["wood", "display"])
    wood, screen = batch.doc["materials"]
    for mat in (wood, screen):
        mat["pbrMetallicRoughness"].update(roughnessFactor=0.5, metallicFactor=0.2)
    screen["emissiveTexture"] = dict(index=0)
    original = copy.deepcopy(screen)
    digest = hashlib.sha256(src.view(src.doc["images"][0]["bufferView"])).hexdigest()
    monkeypatch.setattr(surface_detail, "_PAIRS", {digest: "oak"})
    directory = tmp_path / "library/materials/oak"
    directory.mkdir(parents=True)
    (directory / "material.json").write_text(
        json.dumps(dict(normal_convention="OpenGL", look_textures=dict(normal=0.4)))
    )
    Image.new("RGB", (8, 8), (127, 127, 255)).save(directory / "nor.jpg")
    Image.new("L", (8, 8), 73).save(directory / "rough.jpg")
    surface_detail.add_detail(batch, tmp_path)
    surface_detail.add_detail(batch, tmp_path)
    assert len(batch.doc["images"]) == 3
    assert screen == original
    assert wood["normalTexture"]["scale"] == 0.4
    batch.write(tmp_path / "detailed.glb")
    result = Chunk(tmp_path / "detailed.glb")
    pbr = result.doc["materials"][0]["pbrMetallicRoughness"]
    assert pbr["roughnessFactor"] == 1 and pbr["metallicFactor"] == 0.2
    tex = result.doc["textures"][pbr["metallicRoughnessTexture"]["index"]]
    data = result.view(result.doc["images"][tex["source"]]["bufferView"])
    with Image.open(io.BytesIO(data)) as im:
        assert im.getpixel((0, 0)) == (255, 73, 255)


def test_full_resolution_sources_only_replace_known_colour_previews(tmp_path, monkeypatch):
    import hashlib

    from robocare.render import surface_detail as detail

    batch = detail.DetailAssembly(tmp_path)
    im = {"mimeType": "image/jpeg"}
    source = b"preview"
    monkeypatch.setattr(detail, "_SKIN", hashlib.sha256(source).hexdigest())
    (tmp_path / "resident").mkdir()
    (tmp_path / "resident/skin.png").write_bytes(b"skin")
    for role, data in (("color", source), ("normal", source), ("color", b"new")):
        batch.texture(role, im, data)
    images = batch.doc["images"]
    assert [i["mimeType"] for i in images] == ["image/png", "image/jpeg", "image/jpeg"]
    assert [
        bytes(batch.data[v["byteOffset"] : v["byteOffset"] + v["byteLength"]]) for v in batch.doc["bufferViews"]
    ] == [b"skin", source, b"new"]


@pytest.mark.parametrize("transparent", [False, True])
def test_dome_face_order_preserves_orientation_and_blended_order(tmp_path, transparent):
    from robocare.render import surface_detail as detail

    batch = detail.DetailAssembly(tmp_path)
    original = np.array([[2, 4, 1], [1, 0, 3], [1, 3, 0]], "<u4")
    view = batch.view(original.tobytes())
    batch.add("accessors", dict(type="SCALAR", bufferView=view, count=original.size))
    batch.panoramas.add(4)
    batch.add(
        "materials",
        dict(alphaMode="BLEND" if transparent else "OPAQUE", pbrMetallicRoughness=dict(baseColorTexture=dict(index=4))),
    )
    batch.add("meshes", dict(primitives=[dict(indices=0, material=0)]))
    detail._order_domes(batch)
    actual = np.frombuffer(batch.data, "<u4").reshape(-1, 3)
    np.testing.assert_array_equal(actual, original if transparent else [[0, 1, 3], [0, 3, 1], [1, 2, 4]])
    prior = actual.copy()
    detail._order_domes(batch)
    np.testing.assert_array_equal(actual, prior)


def test_resident_hair_interpolation_keeps_guide_geometry(tmp_path):
    from pathlib import Path

    from robocare.render.surface_detail import DetailAssembly, add_detail

    root = Path(__file__).resolve().parents[2] / "assets"
    path = root / "visual/resident/hair-7d65f30b3afa5045.glb"
    if not path.exists():
        pytest.skip("requires the earlier resident pack")
    source = Chunk(path)
    original = source.doc["meshes"][0]
    ref = arrays(source, original["primitives"][0])
    batch = DetailAssembly(root)
    batch.mesh(source, original, "person", ["Hair"])
    add_detail(batch, root)
    path = tmp_path / "hair.glb"
    batch.write(path)
    check_meshes(path, set())
    built = Chunk(path)
    result = arrays(built, built.doc["meshes"][0]["primitives"][0])
    for old, new in zip(ref, result, strict=True):
        np.testing.assert_array_equal(old, new[: len(old)])
    assert len(result[0]) > len(ref[0])
    assert np.all(result[3][len(ref[3]) :] >= len(ref[0]))


def test_label_clearance_only_moves_radial_wrap():
    from types import SimpleNamespace

    from robocare.render.surface_detail import _lift_wrap

    phi = np.repeat(np.linspace(-1, 1, 8, dtype="<f4"), 2)
    normal = np.stack([np.cos(phi), np.zeros_like(phi), np.sin(phi)], axis=1)
    xyz = 0.034 * normal
    xyz[::2, 1] = 0.08
    views = [xyz.tobytes(), normal.tobytes()]
    mat = {"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}
    attrs = dict(POSITION=0, NORMAL=1)
    source = SimpleNamespace(
        doc=dict(
            materials=[mat],
            accessors=[dict(bufferView=0, count=len(xyz), min=xyz.min(0), max=xyz.max(0)), dict(bufferView=1)],
        ),
        view=views.__getitem__,
    )
    primitive = dict(attributes=attrs, material=0)
    result = _lift_wrap(source, primitive)
    assert np.array_equal(result[:, 1], xyz[:, 1])
    np.testing.assert_allclose(np.linalg.norm(result[:, [0, 2]], axis=1), 0.03445, atol=1e-7)
    assert views[0] == xyz.tobytes()
    mat["alphaMode"] = "BLEND"
    assert _lift_wrap(source, primitive) is None
    mat.pop("alphaMode")
    views[1] = (-normal).tobytes()
    assert _lift_wrap(source, primitive) is None
    views[1] = normal.tobytes()
    xyz[2, 1] = 0.03
    views[0] = xyz.tobytes()
    assert _lift_wrap(source, primitive) is None


def test_diffuse_finishes_survive_reuse_and_follow_texture_edits(tmp_path, monkeypatch):
    from robocare.render import standard, surface_detail

    def materials(doc):
        for mat in doc["materials"]:
            mat["pbrMetallicRoughness"].update(metallicFactor=0, roughnessFactor=0.5)
        doc["materials"][1]["emissiveTexture"] = {"index": 0}

    src = Chunk(_part(tmp_path / "source.glb", edit=materials))
    monkeypatch.setattr(surface_detail, "_PAIRS", {src.image_digests[0]: "walnut_oiled"})
    recipe = dict(
        bindings={},
        opening={},
        meta={},
        aux={},
        scene=dict(chunks=["pack.glb"], instances={"copy": "actor"}),
        groups=[[["source.glb", "base", "actor", ["UnrelatedName", "Screen"]]]],
    )

    def export():
        standard._assemble(tmp_path, recipe, tmp_path, standard._loader(tmp_path), reuse=lambda *_: None)
        return json.loads((tmp_path / "lumen-meta.json").read_bytes())["diffuse_finishes"]

    assert export() == {"UnrelatedName": "walnut_oiled"}
    # An unrelated texture with the same slot and file names keeps its own finish.
    monkeypatch.setattr(surface_detail, "_PAIRS", {})
    assert export() == {}


def test_diffuse_finish_respects_custom_materials_and_conflicting_slots(tmp_path, monkeypatch):
    from robocare.render import standard, surface_detail

    src = Chunk(_part(tmp_path / "source.glb"))
    monkeypatch.setattr(surface_detail, "_PAIRS", {src.image_digests[0]: "oak_matte"})
    mat = src.doc["materials"][0]
    mat["pbrMetallicRoughness"].update(metallicFactor=0, roughnessFactor=0.5)
    assert surface_detail.diffuse_finish(src, 0) == "oak_matte"
    lookup = {"a": ("part", "base", "a", ["same", "same"])}
    assert not standard._diffuse_finishes(lookup, lambda *_: (src, src.doc["meshes"][0]))
    for field, override in (
        (mat, dict(alphaMode="BLEND")),
        (mat, dict(emissiveFactor=[0, 0, 0.1])),
        (mat, dict(normalTexture={"index": 0})),
        (mat["pbrMetallicRoughness"], dict(baseColorFactor=[0.5, 0.5, 0.5, 1])),
        (mat["pbrMetallicRoughness"], dict(metallicFactor=0.2)),
    ):
        with monkeypatch.context() as ctx:
            for key, value in override.items():
                ctx.setitem(field, key, value)
            assert surface_detail.diffuse_finish(src, 0) is None
