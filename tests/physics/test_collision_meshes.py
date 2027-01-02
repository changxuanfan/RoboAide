"""Direct MJCF must preserve published geometry and static sorting precision."""

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from xml.etree import ElementTree

import mujoco
import numpy as np
import pytest

from robocare.physics import asset, speed
from robocare.physics import collision_pack as pack


@pytest.fixture
def obj(tmp_path, monkeypatch):
    monkeypatch.setattr(asset.paths, "USER_CACHE", str(tmp_path / "cache"))
    monkeypatch.setattr(asset, "COLLISION_CACHE", str(tmp_path / "session"))
    monkeypatch.setattr(asset, "_inline", {})
    monkeypatch.setattr(asset, "_vertices", {})
    monkeypatch.setattr(asset, "folder", lambda name: str(tmp_path / name))
    source = tmp_path / "lamp"
    source.mkdir()
    (source / "object.json").write_text('{"bodies":{"root":{"collision":["cap","base"]}}}')
    write(source)
    return asset.Asset("lamp")


def write(source, coordinate=0.1234564, decimals=6):
    # Uncompressed NPZ makes a same-length replacement deterministic.
    vertices = np.array([[coordinate, -0.0, 0.0], [2.1, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])
    faces = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [2, 0, 3]]
    pieces = [pack.Piece(n + ".obj", vertices + i, faces, decimals, "# tetra\n") for i, n in enumerate(["base", "cap"])]
    path = source / "collision.npz"
    pack.write(path, pieces)
    with np.load(path) as archive:
        arrays = dict(archive)
    np.savez(path, **arrays)


def test_inlined_meshes_compile_identically_and_retain_centroid(obj):
    xml = obj.asset_xml
    assert not Path(asset.COLLISION_CACHE).exists()
    disk = Path(asset.collision_folder(obj.name))
    old = "".join(
        f'<mesh name="lamp_{piece}" file="{disk}/{piece}.obj" maxhullvert="64"/>' for piece in ("cap", "base")
    )
    body = '<worldbody><geom type="mesh" mesh="lamp_base"/></worldbody>'
    original, compact = [
        mujoco.MjSpec.from_string(f"<mujoco><asset>{meshes}</asset>{body}</mujoco>") for meshes in (old, xml)
    ]
    assert [m.name for m in compact.meshes] == ["lamp_cap", "lamp_base"]
    assert not any(m.file for m in compact.meshes)

    def center(spec):
        return speed._geom_center(spec, spec.worldbody.geoms[0], {m.name: m for m in spec.meshes})

    assert center(original).tobytes() == center(compact).tobytes()
    stored = np.asarray(compact.mesh("lamp_base").uservert, float).reshape(-1, 3)
    assert not np.array_equal(center(original), stored.mean(0))
    edited = stored + 1
    np.testing.assert_array_equal(asset.inline_center("lamp_base", edited), edited.mean(0))
    a, b = original.compile(), compact.compile()
    for key in dir(a):
        if key.startswith(("mesh_", "geom_", "body_", "bvh_")) and key != "mesh_pathadr":
            left, right = getattr(a, key), getattr(b, key)
            assert left.tobytes() == right.tobytes(), key


def test_shared_cache_checks_source_and_contents(obj):
    pytest.importorskip("zstandard")
    expected = obj.asset_xml
    cache = Path(asset.paths.USER_CACHE) / "collision-xml-v1"
    (path,) = cache.iterdir()
    raw = path.read_bytes()
    path.write_bytes(raw[:-1] + bytes([raw[-1] ^ 1]))
    asset._inline.clear()
    assert obj.asset_xml == expected
    assert path.read_bytes() == raw
    archive = Path(obj.dir) / "collision.npz"
    size = archive.stat().st_size
    write(archive.parent, coordinate=0.9876544)
    assert archive.stat().st_size == size
    changed = obj.asset_xml
    assert changed != expected
    (other,) = [p for p in cache.iterdir() if p != path]
    other.write_bytes(raw)
    asset._inline.clear()
    assert obj.asset_xml == changed


def test_concurrent_cold_publication_and_minimal_install(obj, monkeypatch):
    with ThreadPoolExecutor(max_workers=4) as pool:
        snapshots = list(pool.map(lambda _: obj.asset_xml, range(8)))
    assert len(set(snapshots)) == 1
    asset._inline.clear()
    monkeypatch.setitem(sys.modules, "zstandard", None)
    assert obj.asset_xml == snapshots[0]


def test_obj_fallback_recreates_missing_or_changed_files(obj):
    write(Path(obj.dir), decimals=-1)
    meshes = ElementTree.fromstring("<asset>" + obj.asset_xml + "</asset>")
    paths = [Path(m.get("file")) for m in meshes]
    assert all(p.is_absolute() for p in paths)
    expected = [p.read_bytes() for p in paths]
    paths[0].write_bytes(bytes(len(expected[0])))
    paths[1].unlink()
    assert obj.asset_xml
    assert [p.read_bytes() for p in paths] == expected


def test_quads_and_variable_precision_keep_obj_fallback(tmp_path):
    archive = tmp_path / "collision.npz"
    pack.write(archive, [pack.Piece("panel.obj", np.eye(4, 3), [[0, 1, 2, 3]])])
    assert pack.triangle_meshes(archive.read_bytes()) is None


@pytest.mark.parametrize("names", [("../outside.obj",), ("file.obj", "FILE.obj")])
def test_ambiguous_or_nonlocal_obj_paths_fail_before_writes(obj, names):
    archive = Path(obj.dir) / "collision.npz"
    pack.write(archive, [pack.Piece(name, np.eye(4, 3), [[0, 1, 2, 3]]) for name in names])
    with pytest.raises(ValueError, match="collision file names"):
        asset.collision_folder(obj.name)
    assert not Path(asset.COLLISION_CACHE).exists()


def test_unavailable_disk_cache_keeps_in_memory_meshes(obj, monkeypatch):
    expected = obj.asset_xml
    asset._inline.clear()
    monkeypatch.setattr(asset.paths, "USER_CACHE", str(Path(obj.dir) / "object.json"))
    assert obj.asset_xml == expected
