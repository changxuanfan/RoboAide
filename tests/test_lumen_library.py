"""Incremental UE inputs and runtime validation without a local editor."""
import hashlib
import json
import shutil
import struct

import pytest

from roboaide.render import lumen_bundle as bundle
from tools import lumen_library as library


def _glb(delta=0, color=1, slot=0, texture=b"rgb"):
    data = bytearray()
    views, accessors = [], []

    def view(value):
        views.append(dict(buffer=0, byteOffset=len(data), byteLength=len(value)))
        data.extend(value)
        data.extend(b"\0" * (-len(data) % 4))
        return len(views) - 1

    def floats(x, y, z):
        accessors.append(dict(bufferView=view(struct.pack("<3f", x, y, z)), type="VEC3", count=1, componentType=5126))
        return len(accessors) - 1

    images = [dict(bufferView=view(texture), mimeType="image/jpeg")]
    accessors.append(dict(bufferView=view(struct.pack("<3I", 0, 0, 0)), type="SCALAR", count=3, componentType=5125))
    materials, meshes = [], []
    for i in range(3):
        pbr = dict(baseColorFactor=[color if i == 1 else 1, 1, 1, 1], baseColorTexture={"index": 0})
        materials.append(dict(name=f"Surface{slot+i:05}", pbrMetallicRoughness=pbr))
        attrs = dict(POSITION=floats(1 + (delta if i == 1 else 0), 0, 0), NORMAL=floats(0, 0, 1))
        meshes.append(dict(name=f"Part{i}", primitives=[dict(material=i, attributes=attrs, indices=0)]))
    doc = dict(asset={"version": "2.0"}, bufferViews=views, accessors=accessors, materials=materials,
               textures=[dict(source=0)], images=images, meshes=meshes)
    head = json.dumps(doc).encode()
    head += b" " * (-len(head) % 4)
    return struct.pack("<4sIII4s", b"glTF", 2, 28 + len(head) + len(data), len(head), b"JSON") + head + struct.pack("<I4s", len(data), b"BIN\0") + data


def _export(tmp_path, key, **options):
    pack = tmp_path / "pack"
    pack.mkdir(exist_ok=True)
    (pack / "lumen000.glb").write_bytes(_glb(**options))
    (pack / "lumen.json").write_text(json.dumps(dict(chunks=["lumen000.glb"], objects={"Part0": [key[0]]})))
    (pack / "lumen-meta.json").write_text("{}")
    (pack / "bindings.json").write_text("{}")
    (pack / "heads.npz").write_bytes(b"eyes")
    bundle.publish(pack, tmp_path / "source", key * 64)


@pytest.fixture
def builds(monkeypatch):
    calls = []

    def compile_groups(work, jobs):
        for job in jobs:
            meshes = library.Chunk(job).doc["meshes"]
            calls.append([m["name"] for m in meshes])
            folder = work / "RaFrame/Content/Online" / job.stem / "StaticMeshes"
            folder.mkdir(parents=True)
            registry = {}
            for row in meshes:
                name = job.stem if len(meshes) == 1 else row["name"]
                registry[name] = f"/Game/Online/{job.stem}/StaticMeshes/{name}.{name}"
                (folder / (name + ".uasset")).write_bytes(name.encode())
            (work / (job.name + ".json")).write_text(json.dumps(registry))

    monkeypatch.setattr(bundle, "native_version", lambda: dict(engine="local"))
    monkeypatch.setattr(library, "compile_groups", compile_groups)
    return calls


def test_move_relabel_and_edit_one_object(tmp_path, builds):
    source, dest = tmp_path / "source", tmp_path / "library"
    _export(tmp_path, "a")
    library.build(source, dest)
    first = json.loads((dest / ("a"*64 + ".json")).read_text())
    _export(tmp_path, "b", delta=1e-6, slot=5)
    library.build(source, dest)
    second = json.loads((dest / ("b"*64 + ".json")).read_text())
    assert first["meshes"] == second["meshes"]
    assert first["files"]["lumen.json"] != second["files"]["lumen.json"]
    assert second["aliases"]["Part1"] == {"Surface00001": "Surface00006"}
    _export(tmp_path, "c", delta=.001)
    library.build(source, dest)
    library.build(source, dest)
    third = json.loads((dest / ("c"*64 + ".json")).read_text())
    assert [k for k, v in first["meshes"].items() if third["meshes"][k] != v] == ["Part1"]
    assert builds == [["Part0", "Part1", "Part2"], ["Part1"]]
    assert not list(dest.rglob("*.glb"))
    assert not any(str(tmp_path).encode() in f.read_bytes() for f in dest.rglob("*.json"))


def test_material_and_texture_invalidation(tmp_path, builds):
    for key, opts in [("a", {}), ("b", dict(color=.5)), ("c", dict(texture=b"different"))]:
        _export(tmp_path, key, **opts)
        library.build(tmp_path / "source", tmp_path / "library")
    assert builds == [["Part0", "Part1", "Part2"], ["Part1"], ["Part0", "Part1", "Part2"]]


def test_prefetch_is_only_a_hint_and_unreal_inputs_are_checked(tmp_path, builds, monkeypatch):
    source, dest = tmp_path / "source", tmp_path / "library"
    _export(tmp_path, "a")
    _export(tmp_path, "b", delta=.1)
    library.build(source, dest)
    shutil.rmtree(source)
    (dest / "preload.json").write_text(json.dumps({"home/g1": "a"*64}))
    work = tmp_path / "runtime"
    work.mkdir()
    bundle.preload(dest, work, "home/g1")
    bundle.mount(work, dest, "b"*64)
    assert json.loads((work / "lumen.json").read_text())["objects"]["Part0"] == ["b"]
    other = tmp_path / "other"
    other.mkdir()
    index = json.loads((dest / ("b"*64 + ".json")).read_text())
    group = next(iter(index["groups"]))
    next((dest / "Online" / group).rglob("*.uasset")).write_bytes(b"damaged")
    with pytest.raises(ValueError, match="Damaged native"):
        bundle.mount(other, dest, "b"*64)
    monkeypatch.setattr(bundle, "native_version", lambda: dict(engine="other"))
    with pytest.raises(ValueError, match="matching Unreal"):
        bundle.mount(other, dest, "a"*64)


def test_input_hash_rejected_before_build(tmp_path, builds):
    _export(tmp_path, "a")
    blob = tmp_path / "source/files" / hashlib.sha256(_glb()).hexdigest()
    blob.write_bytes(b"broken")
    with pytest.raises(ValueError, match="Damaged"):
        library.build(tmp_path / "source", tmp_path / "dest")
    assert builds == []
